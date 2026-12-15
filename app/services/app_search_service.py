"""Hybrid search for /app/search."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Iterable

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

from app.config import settings
from app.core.providers import get_embedding_client, get_qdrant_client
from app.retrieval.services.action_prompt_service import load_assistant_embedding_prefixes, load_assistant_rag_collection
from app.mcp_server.typology_tools import typology_fields_for_search_result
from app.retrieval.utils.retrievers import hybrid_retrieve
from app.retrieval.models import RetrievedSnippet
from app.services.corpus_search_policy import (
    apply_quote_hit_policy,
    chunk_types_for_title_search,
)

_APP_TYPE_TO_CHUNK_TYPES: dict[str, list[str]] = {
    "text": ["book", "secondary_book"],
    "concept": ["begriff", "typology"],
    "quote": ["quote", "quote_explanation"],
    "chapter_summary": ["chapter_summary"],
    "curated_text": ["curated_text"],
    "harvest": ["harvest"],
    # Only meaningful with collection=rudolf-steiner-ga (augment GA-Angaben fallback).
    "ga": ["ga_text"],
}

ALLOWED_APP_SEARCH_TYPES = frozenset(_APP_TYPE_TO_CHUNK_TYPES.keys())

_NAVIGATION_CHUNK_TYPES = frozenset({
    "book",
    "secondary_book",
    "quote",
    "quote_explanation",
})

_BODY_CHUNK_TYPES = frozenset({"book", "secondary_book"})


def _normalize_catalog_quotes(raw: Any) -> list[dict[str, Any]] | None:
    """Validate metadata.quote_marks list for body hits; None if empty/invalid."""
    if not isinstance(raw, list) or not raw:
        return None
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        qid = item.get("id")
        pid = item.get("paragraph_id")
        span = item.get("span")
        if not isinstance(qid, str) or not qid.strip():
            continue
        if not isinstance(pid, str) or not pid.strip():
            continue
        if not isinstance(span, dict):
            continue
        try:
            start = int(span["start"])
            end = int(span["end"])
        except (KeyError, TypeError, ValueError):
            continue
        author = item.get("author")
        if not isinstance(author, str) or not author.strip():
            continue
        out.append(
            {
                "id": qid.strip(),
                "author": author.strip(),
                "paragraph_id": pid.strip(),
                "span": {"start": start, "end": end},
            }
        )
    return out or None


async def _enrich_catalog_quotes(
    results: list[dict[str, Any]],
    engine: Engine,
) -> None:
    """Attach catalog quote marks from rag_chunks.metadata (SSOT after quotes:mark)."""
    body_ids = [
        str(r.get("chunk_id") or "")
        for r in results
        if str(r.get("chunk_type") or "") in _BODY_CHUNK_TYPES and r.get("chunk_id")
    ]
    body_ids = list(dict.fromkeys(cid for cid in body_ids if cid))
    if not body_ids:
        return

    def _query() -> dict[str, Any]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT chunk_id,
                           CASE
                             WHEN jsonb_typeof(metadata->'quote_marks') = 'array'
                               THEN metadata->'quote_marks'
                             WHEN jsonb_typeof(metadata->'quotes') = 'array'
                               THEN metadata->'quotes'
                             ELSE NULL
                           END AS quote_marks
                    FROM rag_chunks
                    WHERE chunk_id = ANY(:ids)
                      AND deprecated_at IS NULL
                    """
                ),
                {"ids": body_ids},
            ).mappings().all()
        return {str(r["chunk_id"]): r.get("quote_marks") for r in rows}

    by_id = await asyncio.to_thread(_query)
    for r in results:
        if str(r.get("chunk_type") or "") not in _BODY_CHUNK_TYPES:
            continue
        cid = str(r.get("chunk_id") or "")
        normalized = _normalize_catalog_quotes(by_id.get(cid))
        if normalized:
            r["quotes"] = normalized
        else:
            r.pop("quotes", None)


def _resolve_chunk_types(types: Iterable[str] | None) -> list[str]:
    if not types:
        return [
            "book",
            "secondary_book",
            "chapter_summary",
            "quote",
            "quote_explanation",
            "begriff",
            "typology",
            "curated_text",
            "harvest",
        ]
    out: list[str] = []
    for t in types:
        key = (t or "").strip().lower()
        if not key:
            continue
        mapped = _APP_TYPE_TO_CHUNK_TYPES.get(key)
        if mapped:
            out.extend(mapped)
        # Unknown app types are ignored here; MCP validates and errors separately.
    return list(dict.fromkeys(out))


def _meta(snippet: RetrievedSnippet) -> dict[str, Any]:
    payload = snippet.payload
    inner = payload.get("payload") if isinstance(payload.get("payload"), dict) else payload
    return dict(inner) if isinstance(inner, dict) else {}


def _snippet_text(text: str, limit: int = 240) -> str:
    from app.utils.text_utils import strip_soft_hyphens

    t = strip_soft_hyphens(text or "").strip().replace("\n", " ")
    if len(t) <= limit:
        return t
    return t[: limit - 1].rstrip() + "…"


def _chunk_ids_for_paragraph_lookup(results: list[dict[str, Any]]) -> list[str]:
    """All chunk types that navigate to a paragraph via app_paragraph_chunk."""
    return [
        str(r["chunk_id"])
        for r in results
        if r.get("chunk_id")
        and str(r.get("chunk_type") or "") in _NAVIGATION_CHUNK_TYPES
    ]


async def _lookup_paragraph_ids(
    chunk_ids: list[str],
    engine: Engine,
) -> dict[str, str]:
    """Returns {chunk_id: paragraph_id} for the lowest-numbered active paragraph of each chunk."""
    if not chunk_ids:
        return {}

    def _query() -> dict[str, str]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT DISTINCT ON (apc.chunk_id)
                        apc.chunk_id,
                        apc.paragraph_id
                    FROM app_paragraph_chunk apc
                    JOIN rag_paragraphs rp ON rp.id::text = apc.paragraph_id::text
                    WHERE apc.chunk_id = ANY(:ids)
                      AND rp.deprecated_at IS NULL
                    ORDER BY apc.chunk_id, rp.paragraph_number ASC
                    """
                ),
                {"ids": chunk_ids},
            ).mappings().all()
        return {str(r["chunk_id"]): str(r["paragraph_id"]) for r in rows}

    return await asyncio.to_thread(_query)


async def _lookup_source_ids_for_paragraphs(
    paragraph_ids: list[str],
    engine: Engine,
) -> dict[str, str]:
    """Returns {paragraph_id: source_id} from rag_paragraphs for active paragraphs."""
    if not paragraph_ids:
        return {}

    def _query() -> dict[str, str]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT id::text AS paragraph_id, source_id
                    FROM rag_paragraphs
                    WHERE id::text = ANY(:ids)
                      AND deprecated_at IS NULL
                    """
                ),
                {"ids": paragraph_ids},
            ).mappings().all()
        return {str(r["paragraph_id"]): str(r["source_id"]) for r in rows}

    return await asyncio.to_thread(_query)


def _parent_id_from_meta(meta: dict[str, Any]) -> str | None:
    parent_id = meta.get("parent_id")
    if isinstance(parent_id, str) and parent_id.strip():
        return parent_id.strip()
    return None


def _quote_para_from_metadata(meta: dict[str, Any]) -> int | None:
    para = meta.get("paragraph")
    if para is not None:
        return int(para)
    return None


def _apply_quote_nav_fields_from_meta(hit: dict[str, Any], meta: dict[str, Any]) -> None:
    """Copy paragraph navigation fields from chunk metadata onto a search hit."""
    para = _quote_para_from_metadata(meta)
    if para is not None:
        hit["paragraph_number"] = para
    paragraph_id = meta.get("paragraph_id")
    if isinstance(paragraph_id, str) and paragraph_id.strip():
        hit["paragraph_id"] = paragraph_id.strip()
    quote_span = meta.get("quote_span")
    if isinstance(quote_span, dict):
        start = quote_span.get("start")
        end = quote_span.get("end")
        if isinstance(start, int) and isinstance(end, int):
            hit["quote_span"] = {"start": start, "end": end}
    if "quote_verified" in meta:
        hit["quote_verified"] = bool(meta.get("quote_verified"))


def _apply_parent_quote_hit(hit: dict[str, Any], parent: dict[str, Any]) -> None:
    """Replace a quote_explanation search hit with its parent quote chunk."""
    parent_meta = parent.get("metadata")
    if not isinstance(parent_meta, dict):
        parent_meta = {}

    text_val = str(parent.get("text") or "")
    hit["chunk_id"] = str(parent["chunk_id"])
    hit["chunk_type"] = "quote"
    if parent.get("source_id"):
        hit["source_id"] = str(parent["source_id"])

    hit["text"] = text_val
    hit["snippet"] = _snippet_text(text_val)
    hit["quote_text"] = text_val

    for key, target in (
        ("segment_id", "segment_id"),
        ("segment_title", "segment_title"),
        ("author", "quote_author"),
        ("author", "author"),
        ("book_title", "book_title"),
        ("source_title", "title"),
    ):
        val = parent_meta.get(key)
        if val is not None and str(val).strip():
            hit[target] = val

    _apply_quote_nav_fields_from_meta(hit, parent_meta)

    hit.pop("_parent_id", None)
    hit.pop("parent_id", None)


_MAX_SUMMARY_RESULTS = 3
# Title path (plan suche-lesen-web §1b): a title hit is one more RRF list, not a
# block in front of the hybrid hits. Title-only chunks (not in the hybrid pool)
# are capped per chapter, so one matching title cannot fill the whole list.
_TITLE_RRF_K = 60
_MAX_TITLE_ONLY_PER_SEGMENT = 2
# A query that is exactly a work or chapter title asks for that text: its title
# list counts this many times as strong as a partial title match.
_EXACT_TITLE_FACTOR = 3.0


def _cap_summary_results(
    results: list[dict[str, Any]],
    max_summaries: int = _MAX_SUMMARY_RESULTS,
) -> list[dict[str, Any]]:
    """Keep at most *max_summaries* chapter_summary hits, preserving order."""
    out: list[dict[str, Any]] = []
    summary_count = 0
    for r in results:
        if str(r.get("chunk_type") or "") == "chapter_summary":
            summary_count += 1
            if summary_count > max_summaries:
                continue
        out.append(r)
    return out


def _dedupe_results_by_chunk_id(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one hit per chunk_id, preferring the highest score."""
    best: dict[str, dict[str, Any]] = {}
    for r in results:
        cid = str(r.get("chunk_id") or "")
        if not cid:
            continue
        prev = best.get(cid)
        if prev is None or float(r.get("score", 0)) > float(prev.get("score", 0)):
            best[cid] = r

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in results:
        cid = str(r.get("chunk_id") or "")
        if not cid or cid in seen:
            continue
        if best.get(cid) is r:
            out.append(r)
            seen.add(cid)
    return out


async def _resolve_quote_explanations(
    results: list[dict[str, Any]],
    engine: Engine,
) -> None:
    """Swap quote_explanation hits for parent quote text — explanations are retrieval-only."""
    expl_indices = [
        i
        for i, r in enumerate(results)
        if str(r.get("chunk_type") or "") == "quote_explanation"
    ]
    if not expl_indices:
        return

    parent_ids = [
        str(results[i]["_parent_id"])
        for i in expl_indices
        if results[i].get("_parent_id")
    ]
    parents: dict[str, dict[str, Any]] = {}
    if parent_ids:
        unique_ids = list(dict.fromkeys(parent_ids))

        def _query() -> dict[str, dict[str, Any]]:
            with engine.connect() as conn:
                rows = conn.execute(
                    text(
                        """
                        SELECT chunk_id, text, metadata, source_id, chunk_type
                        FROM rag_chunks
                        WHERE chunk_id = ANY(:ids)
                        """
                    ),
                    {"ids": unique_ids},
                ).mappings().all()
            return {str(r["chunk_id"]): dict(r) for r in rows}

        parents = await asyncio.to_thread(_query)

    remove_indices: list[int] = []
    for i in expl_indices:
        hit = results[i]
        parent_id = str(hit.get("_parent_id") or "")
        parent = parents.get(parent_id)
        if parent is None or str(parent.get("chunk_type") or "") != "quote":
            remove_indices.append(i)
            logger.warning(
                "dropping quote_explanation hit %s — parent quote %s not found",
                hit.get("chunk_id"),
                parent_id or "(missing parent_id)",
            )
            continue
        _apply_parent_quote_hit(hit, parent)

    for i in reversed(remove_indices):
        results.pop(i)

    resolved = _dedupe_results_by_chunk_id(results)
    results.clear()
    results.extend(resolved)


def _set_navigation_error(hit: dict[str, Any], message: str) -> None:
    hit["navigation_error"] = message
    hit.pop("paragraph_id", None)


# pg_trgm can use the title GIN indexes only when the pattern yields a trigram.
_MIN_TITLE_TRIGRAM_LEN = 3


async def _title_match_search(
    query: str,
    chunk_types: list[str],
    engine: Engine,
    limit: int = 10,
    source_id: str | None = None,
) -> list[dict[str, Any]]:
    """Find chunks whose segment_title or source_title matches the query (ILIKE).

    Returns result dicts in the same shape as the hybrid search output, with a
    synthetic high score so title matches rank above typical RRF scores.

    Queries shorter than 3 characters skip this scan. A leading-wildcard ILIKE
    that short cannot use the trigram indexes and would read rag_chunks.
    Hybrid retrieval still runs for those queries. Text is loaded only for the
    limited hits (idx_rag_chunks_segment_title_trgm / source_title_trgm).
    """
    exact = query.strip()
    if len(exact) < _MIN_TITLE_TRIGRAM_LEN or not chunk_types:
        return []
    q_like = f"%{exact}%"

    def _query() -> list[dict[str, Any]]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    WITH hits AS MATERIALIZED (
                        SELECT rag_partition, chunk_id, source_id, chunk_type, metadata
                        FROM rag_chunks
                        WHERE deprecated_at IS NULL
                          AND chunk_type = ANY(:types)
                          AND (CAST(:sid AS text) IS NULL OR source_id = CAST(:sid AS text))
                          AND (
                            metadata->>'segment_title' ILIKE :q
                            OR metadata->>'source_title' ILIKE :q
                          )
                        ORDER BY
                          CASE WHEN lower(metadata->>'segment_title') = lower(:exact) THEN 0
                               WHEN lower(metadata->>'source_title') = lower(:exact) THEN 1
                               ELSE 2
                          END,
                          CASE WHEN metadata->>'source_index' ~ '^[0-9]+$' THEN (metadata->>'source_index')::int END NULLS LAST,
                          chunk_id
                        LIMIT :lim
                    )
                    SELECT h.chunk_id, h.source_id, h.chunk_type, c.text, h.metadata
                    FROM hits h
                    JOIN rag_chunks c
                      ON c.rag_partition = h.rag_partition
                     AND c.chunk_id = h.chunk_id
                    ORDER BY
                      CASE WHEN lower(h.metadata->>'segment_title') = lower(:exact) THEN 0
                           WHEN lower(h.metadata->>'source_title') = lower(:exact) THEN 1
                           ELSE 2
                      END,
                      CASE WHEN h.metadata->>'source_index' ~ '^[0-9]+$' THEN (h.metadata->>'source_index')::int END NULLS LAST,
                      h.chunk_id
                    """
                ),
                {"types": chunk_types, "q": q_like, "exact": exact, "lim": limit, "sid": source_id},
            ).mappings().all()
        return [dict(r) for r in rows]

    return await asyncio.to_thread(_query)


def _title_hit_to_result(row: dict[str, Any], query: str) -> dict[str, Any]:
    """Convert a rag_chunks row from _title_match_search to a search result dict."""
    meta = row.get("metadata") or {}
    if isinstance(meta, str):
        import json as _json
        try:
            meta = _json.loads(meta)
        except Exception:
            meta = {}

    chunk_type = str(row.get("chunk_type") or meta.get("chunk_type") or "")
    text_val = str(row.get("text") or "")
    source_title = meta.get("source_title")
    segment_title = meta.get("segment_title")
    book_title = meta.get("book_title")
    if (
        not book_title
        and isinstance(source_title, str) and source_title.strip()
        and isinstance(segment_title, str) and segment_title.strip()
        and source_title.strip() != segment_title.strip()
    ):
        book_title = source_title.strip()

    author = meta.get("author")
    if isinstance(author, str) and author.strip().lower() in (
        "philo-von-freisinn", "philo von freisinn",
    ):
        author = None

    # Exact title match → highest score; partial → still above typical RRF (~0.03).
    seg_lower = (segment_title or "").strip().lower()
    q_lower = query.strip().lower()
    if seg_lower == q_lower:
        score = 1.0
    elif q_lower in seg_lower:
        score = 0.8
    else:
        score = 0.5

    item: dict[str, Any] = {
        "chunk_id": str(row.get("chunk_id") or ""),
        "source_id": str(row.get("source_id") or meta.get("source_id") or ""),
        "segment_id": meta.get("segment_id"),
        "paragraph_id": meta.get("paragraph_id"),
        "title": book_title or source_title,
        "segment_title": segment_title,
        "snippet": _snippet_text(text_val),
        "text": text_val,
        "score": score,
        "chunk_type": chunk_type,
        "source_type": meta.get("source_type"),
        "author": author,
        "book_title": book_title,
        "venue": meta.get("venue"),
        "lecture_date": meta.get("lecture_date"),
        "vortragstitel": meta.get("vortragstitel"),
    }
    if chunk_type == "chapter_summary":
        parent_id = _parent_id_from_meta(meta)
        if parent_id:
            item["parent_id"] = parent_id
        source_index = meta.get("source_index")
        if source_index is None:
            source_index = meta.get("segment_index")
        if isinstance(source_index, (int, float)) and not isinstance(source_index, bool):
            item["source_index"] = int(source_index)
    if chunk_type in ("quote", "quote_explanation"):
        item["quote_text"] = text_val
        item["quote_author"] = meta.get("author")
        _apply_quote_nav_fields_from_meta(item, meta)
    if chunk_type in ("begriff", "typology"):
        refs = meta.get("references")
        if isinstance(refs, list) and refs:
            item["references"] = refs
    item.update(typology_fields_for_search_result(meta))

    return item


def _merge_title_and_hybrid(
    title_results: list[dict[str, Any]],
    hybrid_results: list[dict[str, Any]],
    hybrid_scores: dict[str, float],
    *,
    title_weight: float,
    limit: int,
    query: str = "",
) -> list[dict[str, Any]]:
    """Fuse title hits into the hybrid ranking as a weighted RRF list.

    ``hybrid_scores`` holds the hybrid RRF score of every hybrid candidate,
    including those that are also title hits. Title hits keep their SQL order
    (exact title first, then position in the source); chunks that the hybrid search
    did not return count at most ``_MAX_TITLE_ONLY_PER_SEGMENT`` per chapter.
    """
    scored: dict[str, tuple[float, dict[str, Any]]] = {}
    for item in hybrid_results:
        cid = str(item.get("chunk_id") or "")
        if cid:
            scored[cid] = (float(item.get("score") or 0.0), item)

    q_fold = " ".join(query.lower().split())

    def _exact(item: dict[str, Any]) -> bool:
        if not q_fold:
            return False
        for key in ("segment_title", "title", "book_title"):
            val = item.get(key)
            if not isinstance(val, str):
                continue
            t_fold = " ".join(val.lower().split())
            # Equal, or the query is the title minus an article or a short tail.
            if t_fold == q_fold or (q_fold in t_fold and len(q_fold) >= 0.75 * len(t_fold)):
                return True
        return False

    per_segment: dict[tuple[str, str], int] = {}
    rank = 0
    for item in title_results:
        cid = str(item.get("chunk_id") or "")
        if not cid:
            continue
        in_hybrid = cid in hybrid_scores
        if not in_hybrid:
            seg = (str(item.get("source_id") or ""), str(item.get("segment_title") or ""))
            used = per_segment.get(seg, 0)
            if used >= _MAX_TITLE_ONLY_PER_SEGMENT:
                continue
            per_segment[seg] = used + 1
        rank += 1
        weight = title_weight * (_EXACT_TITLE_FACTOR if _exact(item) else 1.0)
        score = hybrid_scores.get(cid, 0.0) + weight / (_TITLE_RRF_K + rank)
        item["score"] = score
        item["title_match"] = True
        scored[cid] = (score, item)

    ordered = sorted(scored.values(), key=lambda pair: pair[0], reverse=True)
    return [item for _, item in ordered[:limit]]


async def app_search(
    *,
    query: str,
    types: list[str] | None = None,
    limit: int = 20,
    collection: str | None = None,
    engine: Engine | None = None,
    source_id: str | None = None,
) -> list[dict[str, Any]]:
    """Hybrid + title search. ``source_id`` limits both paths to one work."""
    q = query.strip()
    if not q:
        return []
    sid = (source_id or "").strip() or None

    assistant_slug = settings.app_default_assistant_slug
    coll = (collection or "").strip() or load_assistant_rag_collection(assistant_slug)
    chunk_types = _resolve_chunk_types(types)
    k = max(1, min(limit, 50))

    prefix_passage, prefix_query = load_assistant_embedding_prefixes(assistant_slug)
    _ = prefix_passage  # search uses query prefix only

    # Run hybrid vector search and DB title-match search in parallel.
    # Skip title search for very long queries (unlikely to match a title).
    _MAX_TITLE_QUERY_LEN = 120

    hybrid_coro = hybrid_retrieve(
        query=q,
        k_dense=k,
        k_sparse=k,
        k_fused=k,
        worldview=None,
        book_types=chunk_types,
        collection=coll,
        embedding_client=get_embedding_client(),
        qdrant_client=get_qdrant_client(),
        query_prefix=prefix_query or None,
        force_sparse=settings.use_hybrid_retrieval,
        extra_must=[{"key": "source_id", "match": {"value": sid}}] if sid else None,
    )

    title_types = chunk_types_for_title_search(chunk_types)
    run_title_search = (
        engine is not None and len(q) <= _MAX_TITLE_QUERY_LEN and bool(title_types)
    )
    if run_title_search:
        title_coro = _title_match_search(q, title_types, engine, limit=k, source_id=sid)
        hybrid_out, title_out = await asyncio.gather(
            hybrid_coro, title_coro, return_exceptions=True
        )
        if isinstance(hybrid_out, BaseException):
            logger.exception(
                "hybrid_retrieve failed (%s): %s",
                type(hybrid_out).__name__,
                hybrid_out,
            )
            if isinstance(title_out, BaseException):
                raise hybrid_out
            snippets, title_rows = [], title_out
        elif isinstance(title_out, BaseException):
            logger.exception(
                "title search failed (%s): %s",
                type(title_out).__name__,
                title_out,
            )
            snippets, title_rows = hybrid_out, []
        else:
            snippets, title_rows = hybrid_out, title_out
    else:
        snippets = await hybrid_coro
        title_rows = []

    # Build title-match results and collect their chunk_ids for dedup.
    title_results: list[dict[str, Any]] = []
    title_chunk_ids: set[str] = set()
    for row in title_rows:
        item = _title_hit_to_result(row, q)
        cid = item.get("chunk_id")
        if cid:
            title_chunk_ids.add(cid)
            title_results.append(item)

    results: list[dict[str, Any]] = []
    hybrid_scores: dict[str, float] = {}
    for snip in snippets:
        meta = _meta(snip)
        chunk_id = meta.get("chunk_id") or snip.payload.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            continue
        hybrid_scores[chunk_id] = float(snip.score)
        # Title hits carry the same chunk; its hybrid score is added in the merge.
        if chunk_id in title_chunk_ids:
            continue
        source_id = meta.get("source_id")
        text_val = snip.text or ""
        chunk_type = meta.get("chunk_type")
        source_title = meta.get("source_title")
        segment_title = meta.get("segment_title")
        book_title = meta.get("book_title")
        if (
            not book_title
            and isinstance(source_title, str)
            and source_title.strip()
            and isinstance(segment_title, str)
            and segment_title.strip()
            and source_title.strip() != segment_title.strip()
        ):
            book_title = source_title.strip()
        author = meta.get("author")
        if isinstance(author, str) and author.strip().lower() in (
            "philo-von-freisinn",
            "philo von freisinn",
        ):
            author = None
        item: dict[str, Any] = {
            "chunk_id": chunk_id,
            "source_id": str(source_id or ""),
            "segment_id": meta.get("segment_id"),
            "paragraph_id": meta.get("paragraph_id"),
            "title": book_title or source_title,
            "segment_title": segment_title,
            "snippet": _snippet_text(text_val),
            "text": text_val,
            "score": float(snip.score),
            "chunk_type": chunk_type,
            "source_type": meta.get("source_type"),
            "author": author,
            "book_title": book_title,
            "venue": meta.get("venue"),
            "lecture_date": meta.get("lecture_date"),
            "vortragstitel": meta.get("vortragstitel"),
        }
        if chunk_type in ("quote", "quote_explanation"):
            item["quote_text"] = text_val
            item["quote_author"] = meta.get("author")
            _apply_quote_nav_fields_from_meta(item, meta)
        if chunk_type == "quote_explanation":
            parent_id = _parent_id_from_meta(meta)
            if parent_id:
                item["_parent_id"] = parent_id
        if chunk_type == "chapter_summary":
            parent_id = _parent_id_from_meta(meta)
            if parent_id:
                item["parent_id"] = parent_id
            source_index = meta.get("source_index")
            if source_index is None:
                source_index = meta.get("segment_index")
            if isinstance(source_index, (int, float)) and not isinstance(source_index, bool):
                item["source_index"] = int(source_index)
        if chunk_type in ("begriff", "typology"):
            refs = meta.get("references")
            if isinstance(refs, list) and refs:
                item["references"] = refs
        if chunk_type == "ga_text":
            for key in (
                "ga",
                "lecture_id",
                "vortragstitel",
                "page_start",
                "page_end",
                "segment_id",
            ):
                if meta.get(key) is not None and meta.get(key) != "":
                    item[key] = meta[key]
        item.update(typology_fields_for_search_result(meta))
        results.append(item)

    async def _enrich_navigation(rows: list[dict[str, Any]]) -> None:
        if engine is None or not rows:
            return
        await _resolve_quote_explanations(rows, engine)
        await _enrich_catalog_quotes(rows, engine)
        chunk_ids = _chunk_ids_for_paragraph_lookup(rows)
        pid_map = await _lookup_paragraph_ids(chunk_ids, engine)
        for r in rows:
            if not r.get("paragraph_id"):
                r["paragraph_id"] = pid_map.get(str(r.get("chunk_id") or ""))

        nav_paragraph_ids = [
            str(r["paragraph_id"])
            for r in rows
            if r.get("paragraph_id")
            and str(r.get("chunk_type") or "") in _NAVIGATION_CHUNK_TYPES
        ]
        if nav_paragraph_ids:
            para_source_map = await _lookup_source_ids_for_paragraphs(
                nav_paragraph_ids, engine
            )
            for r in rows:
                pid = r.get("paragraph_id")
                if pid and str(r.get("chunk_type") or "") in _NAVIGATION_CHUNK_TYPES:
                    resolved_sid = para_source_map.get(str(pid))
                    if resolved_sid:
                        r["source_id"] = resolved_sid

        for r in rows:
            r.pop("_parent_id", None)
            chunk_type = str(r.get("chunk_type") or "")
            if chunk_type not in _NAVIGATION_CHUNK_TYPES:
                continue
            if not r.get("paragraph_id"):
                _set_navigation_error(
                    r,
                    "Kein Absatz für diesen Treffer verfügbar — bitte Ingest neu ausführen.",
                )

    # Title-match hits were previously skipped — lecture titles then had
    # no paragraph_id / citation (F-5).
    await _enrich_navigation(results)
    await _enrich_navigation(title_results)

    # Title hits are one more weighted RRF list (§1b), not a block in front.
    if title_results:
        merged = _merge_title_and_hybrid(
            title_results,
            results,
            hybrid_scores,
            title_weight=float(getattr(settings, "corpus_title_weight", 1.0)),
            limit=k,
            query=q,
        )
    else:
        merged = results

    merged = _cap_summary_results(merged)
    return apply_quote_hit_policy(merged)


# ---------------------------------------------------------------------------
# Catalog quotes mode (search_corpus quotes=author|quoted)
# ---------------------------------------------------------------------------

_QUOTES_KINDS = frozenset({"author", "quoted"})

_QUOTE_LIST_FILLERS = frozenset(
    {
        "zitat",
        "zitate",
        "quote",
        "quotes",
        "zitat aus",
        "zitate aus",
        "quote from",
        "quotes from",
    }
)


def _normalize_author_key(name: str) -> str:
    return " ".join((name or "").split()).strip().lower()


def _authors_match(a: str, b: str) -> bool:
    ka = _normalize_author_key(a)
    kb = _normalize_author_key(b)
    return bool(ka) and bool(kb) and ka == kb


def _mark_matches_quotes_kind(
    mark_author: str,
    book_author: str | None,
    quotes_kind: str,
) -> bool:
    book = (book_author or "").strip()
    if quotes_kind == "author":
        return bool(book) and _authors_match(mark_author, book)
    # quoted: mark author differs from book author (or book author missing)
    if not book:
        return True
    return not _authors_match(mark_author, book)


def _extract_span_text(text_raw: str, span: dict[str, Any]) -> str:
    from app.utils.text_utils import strip_soft_hyphens

    try:
        start = int(span["start"])
        end = int(span["end"])
    except (KeyError, TypeError, ValueError):
        return ""
    if start < 0 or end <= start or end > len(text_raw):
        return ""
    return strip_soft_hyphens(text_raw[start:end].strip())


def _evenly_sample(items: list[Any], k: int) -> list[Any]:
    """Pick ``k`` distinct items spaced evenly through reading order."""
    n = len(items)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(items)
    return [items[(i * n) // k] for i in range(k)]


def _query_is_theme_free(query: str, book_title: str) -> bool:
    """True when the query is empty, a list filler, or only restates the book title."""
    q = _normalize_author_key(query)
    if not q:
        return True
    if q in _QUOTE_LIST_FILLERS:
        return True
    title = _normalize_author_key(book_title)
    if not title:
        return False
    if q == title or q in title or title in q:
        return True
    # "zitate philosophie der freiheit" / "quotes from die philosophie…"
    for prefix in (
        "zitate aus ",
        "zitat aus ",
        "zitate ",
        "zitat ",
        "quotes from ",
        "quote from ",
        "quotes ",
        "quote ",
    ):
        if q.startswith(prefix):
            rest = q[len(prefix) :].strip()
            if rest and (rest == title or rest in title or title in rest):
                return True
    return False


def _slim_quote_hits(hits: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    return [
        {
            "author": h["author"],
            "text": h["text"],
            "return_url": h["return_url"],
        }
        for h in hits[:k]
    ]


async def _load_quote_marks_and_book_authors(
    chunk_ids: list[str],
    engine: Engine,
) -> dict[str, dict[str, Any]]:
    """chunk_id → {book_author, quote_marks}."""

    def _query() -> dict[str, dict[str, Any]]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT chunk_id::text AS chunk_id,
                           COALESCE(metadata->>'author', '') AS book_author,
                           CASE
                             WHEN jsonb_typeof(metadata->'quote_marks') = 'array'
                               THEN metadata->'quote_marks'
                             WHEN jsonb_typeof(metadata->'quotes') = 'array'
                               THEN metadata->'quotes'
                             ELSE '[]'::jsonb
                           END AS quote_marks
                    FROM rag_chunks
                    WHERE chunk_id = ANY(:ids)
                      AND deprecated_at IS NULL
                      AND chunk_type = ANY(:types)
                    """
                ),
                {"ids": chunk_ids, "types": list(_BODY_CHUNK_TYPES)},
            ).mappings().all()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            cid = str(r["chunk_id"] or "")
            if not cid:
                continue
            out[cid] = {
                "book_author": str(r.get("book_author") or "").strip(),
                "quote_marks": _normalize_catalog_quotes(r.get("quote_marks")) or [],
            }
        return out

    return await asyncio.to_thread(_query)


async def _load_paragraph_texts(
    paragraph_ids: list[str],
    engine: Engine,
) -> dict[str, str]:
    ids = list(dict.fromkeys(p for p in paragraph_ids if p))
    if not ids:
        return {}

    def _query() -> dict[str, str]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT id::text AS id, text_raw
                    FROM rag_paragraphs
                    WHERE id = ANY(:ids)
                      AND deprecated_at IS NULL
                    """
                ),
                {"ids": ids},
            ).mappings().all()
        return {
            str(r["id"]): str(r.get("text_raw") or "")
            for r in rows
            if r.get("id")
        }

    return await asyncio.to_thread(_query)


async def resolve_catalog_quote_books(
    *,
    book: str,
    quotes_kind: str,
    engine: Engine,
) -> list[dict[str, str]]:
    """Match body chunks with quote marks by source_title ILIKE.

    Returns ``[{title, source_id}, …]``. Prefer a single case-insensitive exact
    title when several ILIKE hits exist.
    """
    kind = (quotes_kind or "").strip().lower()
    needle = (book or "").strip()
    if kind not in _QUOTES_KINDS or not needle or len(needle) < _MIN_TITLE_TRIGRAM_LEN:
        return []

    def _query() -> list[dict[str, str]]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT DISTINCT
                           trim(c.metadata->>'source_title') AS title,
                           c.source_id::text AS source_id
                    FROM rag_chunks c
                    WHERE c.deprecated_at IS NULL
                      AND c.chunk_type = ANY(:types)
                      AND c.metadata->>'quotes' = :kind
                      AND jsonb_typeof(c.metadata->'quote_marks') = 'array'
                      AND jsonb_array_length(c.metadata->'quote_marks') > 0
                      AND c.metadata->>'source_title' ILIKE :q
                    ORDER BY 1, 2
                    """
                ),
                {
                    "types": list(_BODY_CHUNK_TYPES),
                    "kind": kind,
                    "q": f"%{needle}%",
                },
            ).mappings().all()
        return [
            {
                "title": str(r["title"]).strip(),
                "source_id": str(r["source_id"]).strip(),
            }
            for r in rows
            if r.get("title") and r.get("source_id")
        ]

    candidates = await asyncio.to_thread(_query)
    if len(candidates) <= 1:
        return candidates
    exact_key = _normalize_author_key(needle)
    exact = [
        c
        for c in candidates
        if _normalize_author_key(c["title"]) == exact_key
    ]
    if len(exact) == 1:
        return exact
    # Same title, one source_id preferred; multiple source_ids stay ambiguous.
    by_title: dict[str, list[dict[str, str]]] = {}
    for c in candidates:
        by_title.setdefault(_normalize_author_key(c["title"]), []).append(c)
    if len(by_title) == 1:
        group = next(iter(by_title.values()))
        if len(group) == 1:
            return group
    return candidates


async def _load_ordered_marks_for_book(
    *,
    source_id: str,
    quotes_kind: str,
    engine: Engine,
) -> list[tuple[dict[str, Any], str]]:
    """Reading-order marks for one work: ``[(mark, mark_author), …]``, deduped by id."""

    kind = (quotes_kind or "").strip().lower()
    sid = (source_id or "").strip()
    if kind not in _QUOTES_KINDS or not sid:
        return []

    def _query() -> list[dict[str, Any]]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT chunk_id::text AS chunk_id,
                           COALESCE(metadata->>'author', '') AS book_author,
                           COALESCE((metadata->>'segment_index')::int, 0) AS segment_index,
                           COALESCE((metadata->>'paragraph')::int, 0) AS paragraph,
                           CASE
                             WHEN jsonb_typeof(metadata->'quote_marks') = 'array'
                               THEN metadata->'quote_marks'
                             ELSE '[]'::jsonb
                           END AS quote_marks
                    FROM rag_chunks
                    WHERE source_id = :sid
                      AND deprecated_at IS NULL
                      AND chunk_type = ANY(:types)
                      AND metadata->>'quotes' = :kind
                      AND jsonb_typeof(metadata->'quote_marks') = 'array'
                      AND jsonb_array_length(metadata->'quote_marks') > 0
                    ORDER BY
                      COALESCE((metadata->>'segment_index')::int, 0),
                      COALESCE((metadata->>'paragraph')::int, 0),
                      chunk_id
                    """
                ),
                {
                    "sid": sid,
                    "types": list(_BODY_CHUNK_TYPES),
                    "kind": kind,
                },
            ).mappings().all()
        return [dict(r) for r in rows]

    rows = await asyncio.to_thread(_query)
    pending: list[tuple[int, int, int, dict[str, Any], str]] = []
    for row in rows:
        book_author = str(row.get("book_author") or "").strip()
        seg = int(row.get("segment_index") or 0)
        para = int(row.get("paragraph") or 0)
        marks = _normalize_catalog_quotes(row.get("quote_marks")) or []
        for mark in marks:
            mark_author = str(mark.get("author") or "").strip()
            if not mark_author:
                continue
            if not _mark_matches_quotes_kind(mark_author, book_author, kind):
                continue
            span = mark.get("span")
            if not isinstance(span, dict):
                continue
            try:
                start = int(span["start"])
            except (KeyError, TypeError, ValueError):
                continue
            pending.append((seg, para, start, mark, mark_author))

    pending.sort(key=lambda t: (t[0], t[1], t[2], str(t[3].get("id") or "")))
    out: list[tuple[dict[str, Any], str]] = []
    seen_ids: set[str] = set()
    for _seg, _para, _start, mark, mark_author in pending:
        mid = str(mark.get("id") or "").strip()
        if mid and mid in seen_ids:
            continue
        if mid:
            seen_ids.add(mid)
        out.append((mark, mark_author))
    return out


async def list_catalog_quote_authors(
    *,
    quotes_kind: str,
    engine: Engine,
) -> list[str]:
    """Distinct mark authors for active body chunks with metadata.quotes = kind."""
    kind = (quotes_kind or "").strip().lower()
    if kind not in _QUOTES_KINDS:
        return []

    def _query() -> list[str]:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT DISTINCT trim(mark->>'author') AS author
                    FROM rag_chunks c,
                         jsonb_array_elements(
                           CASE
                             WHEN jsonb_typeof(c.metadata->'quote_marks') = 'array'
                               THEN c.metadata->'quote_marks'
                             ELSE '[]'::jsonb
                           END
                         ) AS mark
                    WHERE c.deprecated_at IS NULL
                      AND c.chunk_type = ANY(:types)
                      AND c.metadata->>'quotes' = :kind
                      AND coalesce(trim(mark->>'author'), '') <> ''
                    ORDER BY 1
                    """
                ),
                {"types": list(_BODY_CHUNK_TYPES), "kind": kind},
            ).mappings().all()
        authors = [str(r["author"]).strip() for r in rows if r.get("author")]
        if kind == "author":
            return authors
        # quoted: keep authors that differ from typical band authors is already
        # encoded by metadata.quotes='quoted' on the chunk.
        return authors

    return await asyncio.to_thread(_query)


async def _hits_from_marks(
    pending: list[tuple[dict[str, Any], str]],
    *,
    engine: Engine,
    author_filter: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    from app.mcp_server.citation import passage_return_url

    filtered: list[tuple[dict[str, Any], str]] = []
    for mark, mark_author in pending:
        if author_filter and not _authors_match(mark_author, author_filter):
            continue
        pid = str(mark.get("paragraph_id") or "").strip()
        span = mark.get("span")
        if not pid or not isinstance(span, dict):
            continue
        filtered.append((mark, mark_author))

    texts = await _load_paragraph_texts(
        [str(m.get("paragraph_id") or "") for m, _ in filtered],
        engine,
    )
    hits: list[dict[str, Any]] = []
    for mark, mark_author in filtered:
        pid = str(mark.get("paragraph_id") or "").strip()
        span = mark.get("span")
        if not isinstance(span, dict):
            continue
        quote_text = _extract_span_text(texts.get(pid) or "", span)
        if not quote_text:
            continue
        return_url = passage_return_url(pid)
        if not return_url:
            continue
        hits.append(
            {
                "author": mark_author,
                "text": quote_text,
                "return_url": return_url,
            }
        )
        if len(hits) >= limit:
            break
    return hits


async def app_search_catalog_quotes(
    *,
    query: str,
    quotes_kind: str,
    author: str | None = None,
    book: str | None = None,
    limit: int = 10,
    collection: str | None = None,
    engine: Engine | None = None,
) -> dict[str, Any]:
    """Search body chunks that carry catalog quote marks.

    Returns ``{hits: [{author, text, return_url}], authors: list|null}``.
    With ``book=``, may return ``books`` when the title is missing or ambiguous.
    When hits is empty (and no book filter), ``authors`` lists mark authors.
    """
    kind = (quotes_kind or "").strip().lower()
    if kind not in _QUOTES_KINDS:
        return {
            "error": "quotes must be 'author' or 'quoted'",
            "code": "invalid_quotes",
        }

    book_filter = (book or "").strip() or None
    q = (query or "").strip()
    if not q and not book_filter:
        return {"error": "query is required", "code": "empty_query"}

    if engine is None:
        return {"error": "database engine required", "code": "no_engine"}

    author_filter = (author or "").strip() or None
    k = max(1, min(int(limit), 20))

    resolved_source_id: str | None = None
    resolved_title: str | None = None
    if book_filter:
        books = await resolve_catalog_quote_books(
            book=book_filter,
            quotes_kind=kind,
            engine=engine,
        )
        if len(books) != 1:
            return {
                "hits": [],
                "authors": None,
                "books": [b["title"] for b in books],
            }
        resolved_source_id = books[0]["source_id"]
        resolved_title = books[0]["title"]

        if _query_is_theme_free(q, resolved_title):
            ordered = await _load_ordered_marks_for_book(
                source_id=resolved_source_id,
                quotes_kind=kind,
                engine=engine,
            )
            if author_filter:
                ordered = [
                    (m, a)
                    for m, a in ordered
                    if _authors_match(a, author_filter)
                ]
            sampled = _evenly_sample(ordered, k)
            hits = await _hits_from_marks(
                sampled,
                engine=engine,
                author_filter=None,
                limit=k,
            )
            if hits:
                return {"hits": _slim_quote_hits(hits, k), "authors": None, "books": None}
            return {"hits": [], "authors": None, "books": [resolved_title]}

    fetch_k = min(50, max(k * 3, k + 10))
    assistant_slug = settings.app_default_assistant_slug
    coll = (collection or "").strip() or load_assistant_rag_collection(assistant_slug)
    _prefix_passage, prefix_query = load_assistant_embedding_prefixes(assistant_slug)

    extra_must: list[dict[str, object]] = [
        {"key": "quotes", "match": {"value": kind}},
    ]
    if resolved_source_id:
        extra_must.append(
            {"key": "source_id", "match": {"value": resolved_source_id}}
        )

    # Thematic path needs a non-empty query (guaranteed when theme-free was false,
    # or when no book filter and empty query was already rejected).
    search_q = q or (resolved_title or "")
    if not search_q:
        return {"error": "query is required", "code": "empty_query"}

    snippets = await hybrid_retrieve(
        query=search_q,
        k_dense=fetch_k,
        k_sparse=fetch_k,
        k_fused=fetch_k,
        worldview=None,
        book_types=["book", "secondary_book"],
        collection=coll,
        embedding_client=get_embedding_client(),
        qdrant_client=get_qdrant_client(),
        query_prefix=prefix_query or None,
        force_sparse=settings.use_hybrid_retrieval,
        extra_must=extra_must,
    )

    chunk_scores: list[tuple[str, float]] = []
    seen_cids: set[str] = set()
    for snip in snippets:
        meta = _meta(snip)
        cid = str(meta.get("chunk_id") or snip.payload.get("chunk_id") or "").strip()
        if not cid or cid in seen_cids:
            continue
        seen_cids.add(cid)
        chunk_scores.append((cid, float(snip.score)))

    hits: list[dict[str, Any]] = []
    if chunk_scores:
        by_chunk = await _load_quote_marks_and_book_authors(
            [c for c, _ in chunk_scores],
            engine,
        )
        pending: list[tuple[dict[str, Any], str]] = []
        for cid, _score in chunk_scores:
            info = by_chunk.get(cid) or {}
            book_author = str(info.get("book_author") or "")
            marks = info.get("quote_marks") or []
            if not isinstance(marks, list):
                continue
            for mark in marks:
                if not isinstance(mark, dict):
                    continue
                mark_author = str(mark.get("author") or "").strip()
                if not mark_author:
                    continue
                if not _mark_matches_quotes_kind(mark_author, book_author, kind):
                    continue
                if author_filter and not _authors_match(mark_author, author_filter):
                    continue
                pid = str(mark.get("paragraph_id") or "").strip()
                span = mark.get("span")
                if not pid or not isinstance(span, dict):
                    continue
                pending.append((mark, mark_author))

        hits = await _hits_from_marks(
            pending,
            engine=engine,
            author_filter=None,
            limit=k,
        )

    if hits:
        out: dict[str, Any] = {
            "hits": _slim_quote_hits(hits, k),
            "authors": None,
        }
        if book_filter:
            out["books"] = None
        return out

    if book_filter:
        return {
            "hits": [],
            "authors": None,
            "books": [resolved_title] if resolved_title else [],
        }

    authors = await list_catalog_quote_authors(quotes_kind=kind, engine=engine)
    return {"hits": [], "authors": authors}
