"""Shared dense/hybrid retrieval helpers for retrieval graphs."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Iterable, List, Mapping, Sequence, Tuple, cast

from app.config import settings
from app.infra.bm25_native import BM25_VECTOR
from app.infra.embedding_client import EmbeddingClient
from app.infra.qdrant_client import QdrantClient
from app.infra.sparse_embedder import SparseEmbedder
from app.retrieval.models import RetrievedSnippet
from app.retrieval.utils.query_spelling import with_modern_spelling
from app.retrieval.utils.word_variants import with_word_variants

logger = logging.getLogger(__name__)


def redact_lexical_phrases(text: str, phrases: Sequence[str]) -> str:
    """Remove configured phrases from *text* for sparse/hybrid lexical query only.

    Phrases are applied in descending length order so longer matches win first.
    Single-token phrases use word boundaries; multi-token phrases are matched as
    substrings with case-insensitive ``re.IGNORECASE``. If nothing meaningful remains,
    returns *text* unchanged.
    """
    if not (text and phrases):
        return text
    ordered: list[str] = []
    seen_lower: set[str] = set()
    for raw in phrases:
        if not isinstance(raw, str):
            continue
        p = raw.strip()
        if not p or p.lower() in seen_lower:
            continue
        seen_lower.add(p.lower())
        ordered.append(p)
    if not ordered:
        return text
    ordered.sort(key=len, reverse=True)
    out = text
    for p in ordered:
        escaped = re.escape(p)
        if re.search(r"\s", p):
            pat = re.compile(escaped, re.IGNORECASE)
        else:
            pat = re.compile(rf"\b{escaped}\b", re.IGNORECASE)
        out = pat.sub(" ", out)
    collapsed = re.sub(r"\s+", " ", out).strip()
    if not collapsed:
        return text
    return collapsed


def _filter_and_cap_hits(raw_items: list, k: int, *, score_key: str = "score") -> list[RetrievedSnippet]:
    """Over-fetch and filter: keep only chunks with text >= min_chunk_chars, return up to k."""
    out: list[RetrievedSnippet] = []
    min_chars = getattr(settings, "min_chunk_chars", 80)
    for item in raw_items:
        if len(out) >= k:
            break
        payload = item.get("payload", {}) if isinstance(item, Mapping) else {}
        text = payload.get("text") or ""
        if not isinstance(text, str):
            continue
        t = text.strip()
        if not t or len(t) < min_chars:
            continue
        score = float(item.get(score_key, 0.0) or 0.0)
        out.append(RetrievedSnippet(text=text, score=score, payload=item))
    return out


def _extract_chunk_id(payload: Mapping[str, object]) -> str | None:
    inner = payload.get("payload")
    if isinstance(inner, Mapping):
        payload = inner
    cid = payload.get("chunk_id")
    return cid if isinstance(cid, str) else None


async def embed_text(
    text: str,
    embedding_client: EmbeddingClient,
    *,
    query_prefix: str | None = None,
) -> Sequence[float]:
    if query_prefix is None:
        query_prefix = getattr(settings, "embedding_prefix_query", "") or ""
    result = await embedding_client.embed_texts([query_prefix + text])
    return result.embeddings[0]


def payload_filter(
    worldview: str | None,
    book_types: Iterable[str],
    author: str | None = None,
    extra_must: Sequence[Mapping[str, object]] | None = None,
) -> Mapping[str, object]:
    """
    Build a Qdrant payload filter for worldview-, book-type- and author-scoped retrieval.

    - If worldview is set: only chunks where worldviews contains that value.
    - If worldview is None: no filter on worldviews (chunks may be untagged or tagged,
      e.g. Individualismus after text annotation — all are eligible for retrieval).
    - If author is set: only chunks where author matches (e.g. "Rudolf Steiner").
    - ``extra_must`` appends arbitrary Qdrant must clauses (e.g. ga / lecture_id).

    Note: older ingestions stored the type under `chunk_type` (book/secondary_book)
    rather than `book_type`. We prefer `chunk_type` to avoid empty results.
    """

    must: list[Mapping[str, object]] = []

    if worldview:
        must.append({"key": "worldviews", "match": {"value": worldview}})

    if author:
        must.append({"key": "author", "match": {"value": author}})

    # Map logical book_types to the stored chunk_type values.
    chunk_types: list[str] = []
    for bt in book_types:
        if not bt:
            continue
        if bt == "primary":
            chunk_types.append("book")
        elif bt == "secondary":
            chunk_types.append("secondary_book")
        else:
            # Allow direct chunk_type passthrough (e.g., already "book")
            chunk_types.append(bt)

    if chunk_types:
        if len(chunk_types) == 1:
            must.append({"key": "chunk_type", "match": {"value": chunk_types[0]}})
        else:
            must.append({"key": "chunk_type", "match": {"any": chunk_types}})

    if extra_must:
        must.extend(list(extra_must))

    return {"must": must} if must else {}


async def dense_retrieve(
    *,
    query: str,
    k: int,
    worldview: str | None,
    book_types: Iterable[str],
    collection: str,
    embedding_client: EmbeddingClient,
    qdrant_client: QdrantClient,
    author: str | None = None,
    query_prefix: str | None = None,
    extra_must: Sequence[Mapping[str, object]] | None = None,
    query_vector: Sequence[float] | None = None,
) -> list[RetrievedSnippet]:
    mult = getattr(settings, "retrieval_overfetch_multiplier", 2)
    limit = max(k * mult, k + 30)
    if query_vector is None:
        vector = await embed_text(query, embedding_client, query_prefix=query_prefix)
    else:
        vector = query_vector
    pf = payload_filter(worldview, book_types, author=author, extra_must=extra_must)
    hits = await qdrant_client.search_points(
        collection,
        vector=vector,
        limit=limit,
        filter_=pf,
        with_payload=True,
    )
    items = list(hits) if hits else []
    capped = _filter_and_cap_hits(items, k)
    return capped


# Collections known to have the native slot. It cannot be added later, but a
# collection can be rebuilt with it, so a missing slot is looked up again.
_native_bm25_collections: set[str] = set()


async def _has_native_bm25(qdrant_client: QdrantClient, collection: str) -> bool:
    if collection in _native_bm25_collections:
        return True
    if BM25_VECTOR not in await qdrant_client.sparse_vector_names(collection):
        return False
    _native_bm25_collections.add(collection)
    return True


async def _sparse_points(
    *,
    lex: str,
    limit: int,
    collection: str,
    qdrant_client: QdrantClient,
    sparse_embedder: SparseEmbedder | None,
    filter_: Mapping[str, object] | None,
) -> list[Mapping[str, object]]:
    """Run the BM25 branch: Qdrant-native German BM25 or fastembed vectors.

    Collections built before the native slot existed keep using their fastembed
    vectors. The query is searched as typed, in modern spelling and
    with the word variants listed in ragkeep.
    """

    lex = with_word_variants(with_modern_spelling(lex))
    coll = collection + (getattr(settings, "bm25_collection_suffix", "") or "")
    if getattr(settings, "bm25_native", False) and await _has_native_bm25(qdrant_client, coll):
        return list(
            await qdrant_client.search_bm25_points(coll, lex, limit=limit, filter_=filter_)
            or []
        )
    if sparse_embedder is None:
        from app.core.providers import get_sparse_embedder
        sparse_embedder = get_sparse_embedder()
    sv = sparse_embedder.embed_query(lex)
    return list(
        await qdrant_client.search_sparse_points(
            collection=collection,
            indices=sv["indices"],
            values=sv["values"],
            limit=limit,
            filter_=filter_,
        )
        or []
    )


async def sparse_retrieve(
    *,
    query: str,
    k: int,
    worldview: str | None,
    book_types: Iterable[str],
    collection: str,
    qdrant_client: QdrantClient,
    sparse_embedder: SparseEmbedder | None = None,
    author: str | None = None,
    sparse_query: str | None = None,
    extra_must: Sequence[Mapping[str, object]] | None = None,
) -> list[RetrievedSnippet]:
    """Sparse-only BM25 retrieval (fastembed vectors or Qdrant-native BM25)."""

    mult = getattr(settings, "retrieval_overfetch_multiplier", 2)
    limit = max(k * mult, k + 30)
    lex = sparse_query if sparse_query is not None else query
    try:
        sparse_raw = await _sparse_points(
            lex=lex,
            limit=limit,
            collection=collection,
            qdrant_client=qdrant_client,
            sparse_embedder=sparse_embedder,
            filter_=payload_filter(
                worldview, book_types, author=author, extra_must=extra_must
            ),
        )
    except Exception:
        logger.exception("Sparse retrieval failed")
        raise

    items = list(sparse_raw or [])
    return _filter_and_cap_hits(items, k)


async def hybrid_retrieve(
    *,
    query: str,
    k_dense: int,
    k_sparse: int,
    k_fused: int,
    worldview: str | None,
    book_types: Iterable[str],
    collection: str,
    embedding_client: EmbeddingClient,
    qdrant_client: QdrantClient,
    sparse_embedder: SparseEmbedder | None = None,
    force_sparse: bool = False,
    author: str | None = None,
    sparse_query: str | None = None,
    query_prefix: str | None = None,
    extra_must: Sequence[Mapping[str, object]] | None = None,
) -> list[RetrievedSnippet]:
    """Hybrid dense+BM25 with RRF; falls back to dense-only if sparse unavailable."""

    dense_hits = await dense_retrieve(
        query=query,
        k=k_dense,
        worldview=worldview,
        book_types=book_types,
        collection=collection,
        embedding_client=embedding_client,
        extra_must=extra_must,
        qdrant_client=qdrant_client,
        author=author,
        query_prefix=query_prefix,
    )

    if (not settings.use_hybrid_retrieval and not force_sparse) or k_sparse <= 0:
        return dense_hits

    if sparse_embedder is None and not getattr(settings, "bm25_native", False):
        # Lazy-load the singleton so callers don't need to thread it through
        try:
            from app.core.providers import get_sparse_embedder
            sparse_embedder = get_sparse_embedder()
        except Exception:
            logger.info("Hybrid enabled but sparse_embedder unavailable; using dense-only")
            return dense_hits

    sparse_hits: list[RetrievedSnippet] = []
    try:
        lex = sparse_query if sparse_query is not None else query
        mult = getattr(settings, "retrieval_overfetch_multiplier", 2)
        limit_sparse = max(k_sparse * mult, k_sparse + 30)
        sparse = await _sparse_points(
            lex=lex,
            limit=limit_sparse,
            collection=collection,
            qdrant_client=qdrant_client,
            sparse_embedder=sparse_embedder,
            filter_=payload_filter(
                worldview, book_types, author=author, extra_must=extra_must
            ),
        )
        sparse_hits = _filter_and_cap_hits(list(sparse or []), k_sparse)
    except Exception:
        logger.warning("Hybrid enabled but sparse search failed; falling back to dense-only", exc_info=True)
        return dense_hits

    fused = _rrf_fuse(dense_hits, sparse_hits, k_fused=k_fused)
    return fused


async def hybrid_retrieve_quote_parallel(
    *,
    query: str,
    k_per_branch: int,
    k_fused: int,
    collection: str,
    embedding_client: EmbeddingClient,
    qdrant_client: QdrantClient,
    sparse_query: str | None = None,
    query_prefix: str | None = None,
) -> list[RetrievedSnippet]:
    """Zwei parallele Suchen: quote + book/secondary_book (author=Rudolf Steiner)."""

    async def search_quote() -> list[RetrievedSnippet]:
        return await hybrid_retrieve(
            query=query,
            k_dense=k_per_branch,
            k_sparse=k_per_branch,
            k_fused=k_per_branch,
            worldview=None,
            book_types=["quote", "quote_explanation"],
            collection=collection,
            embedding_client=embedding_client,
            qdrant_client=qdrant_client,
            sparse_query=sparse_query,
            query_prefix=query_prefix,
        )

    async def search_steiner_books() -> list[RetrievedSnippet]:
        return await hybrid_retrieve(
            query=query,
            k_dense=k_per_branch,
            k_sparse=k_per_branch,
            k_fused=k_per_branch,
            worldview=None,
            book_types=["book", "secondary_book"],
            author="Rudolf Steiner",
            collection=collection,
            embedding_client=embedding_client,
            qdrant_client=qdrant_client,
            sparse_query=sparse_query,
            query_prefix=query_prefix,
        )

    quote_hits, book_hits = await asyncio.gather(search_quote(), search_steiner_books())
    return _rrf_fuse(quote_hits, book_hits, k_fused=k_fused)


def _rrf_fuse(
    dense_hits: list[RetrievedSnippet],
    sparse_hits: list[RetrievedSnippet],
    *,
    k_rrf: int = 60,
    k_fused: int = 30,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[RetrievedSnippet]:
    scores: dict[str, float] = {}
    seen: dict[str, RetrievedSnippet] = {}

    def _bump(items: list[RetrievedSnippet], weight: float = 1.0) -> None:
        for rank, item in enumerate(items, start=1):
            payload = item.payload if isinstance(item.payload, Mapping) else {}
            chunk_id = _extract_chunk_id(payload) or f"idx-{id(item)}-{rank}"
            if chunk_id not in seen:
                seen[chunk_id] = item
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight * (1.0 / (k_rrf + rank))

    _bump(dense_hits, dense_weight)
    _bump(sparse_hits, sparse_weight)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    fused: list[RetrievedSnippet] = []
    for chunk_id, fused_score in ordered[:k_fused]:
        base = seen[chunk_id]
        fused.append(
            RetrievedSnippet(
                text=base.text,
                score=float(fused_score),
                payload=base.payload,
            )
        )
    return fused


async def rerank_by_embedding(
    *,
    query: str,
    snippets: list[RetrievedSnippet],
    embedding_client: EmbeddingClient,
    k_final: int,
    query_prefix: str | None = None,
    passage_prefix: str | None = None,
) -> list[RetrievedSnippet]:
    """Simple embedding-based reranker."""

    if not snippets:
        return []

    if passage_prefix is None:
        passage_prefix = getattr(settings, "embedding_prefix_passage", "") or ""
    query_vec = await embed_text(query, embedding_client, query_prefix=query_prefix)
    texts = [(passage_prefix + s.text) for s in snippets]
    embeddings = await embedding_client.embed_texts(texts)
    scored: list[Tuple[float, RetrievedSnippet]] = []
    for emb, snippet in zip(embeddings.embeddings, snippets):
        score = _dot(query_vec, emb)
        scored.append((score, snippet))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [s for _, s in scored[:k_final]]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def _snippet_flat_payload(payload: Mapping[str, object]) -> Mapping[str, object]:
    inner = payload.get("payload")
    return cast(Mapping[str, object], inner) if isinstance(inner, Mapping) else payload


def snippet_source_title(payload: Mapping[str, object]) -> str:
    """Resolve `source_title` from a Qdrant hit payload (flat or nested metadata)."""

    p = _snippet_flat_payload(payload)
    md = p.get("metadata")
    if isinstance(md, Mapping):
        st = md.get("source_title")
        if isinstance(st, str):
            return st
    st = p.get("source_title")
    return st if isinstance(st, str) else ""


def snippet_author(payload: Mapping[str, object]) -> str | None:
    p = _snippet_flat_payload(payload)
    md = p.get("metadata")
    if isinstance(md, Mapping):
        a = md.get("author")
        if isinstance(a, str) and a.strip():
            return a.strip()
    a = p.get("author")
    return a.strip() if isinstance(a, str) and a.strip() else None


def snippet_chunk_type_value(payload: Mapping[str, object]) -> str | None:
    p = _snippet_flat_payload(payload)
    md = p.get("metadata")
    if isinstance(md, Mapping):
        ct = md.get("chunk_type")
        if isinstance(ct, str) and ct.strip():
            return ct.strip()
    ct = p.get("chunk_type")
    return ct.strip() if isinstance(ct, str) and ct.strip() else None


def snippet_source_id(payload: Mapping[str, object]) -> str:
    """Resolve `source_id` from a Qdrant hit payload (aligned with vector_chunks.source_id)."""

    p = _snippet_flat_payload(payload)
    md = p.get("metadata")
    if isinstance(md, Mapping):
        sid = md.get("source_id")
        if isinstance(sid, str) and sid.strip():
            return sid.strip()
    sid = p.get("source_id")
    return sid.strip() if isinstance(sid, str) and sid.strip() else ""


def _normalize_person_name(name: str) -> str:
    return " ".join(name.lower().replace("_", " ").split())


def _source_title_matches_book_prefix(title: str, book_prefix: str) -> bool:
    t = title.strip()
    b = book_prefix.strip()
    if not b:
        return True
    # Direct match
    if t.startswith(b) or t == b:
        return True
    # Book-id format: "Author#Titel#GA" → extract title part (underscores → spaces)
    parts = b.split("#")
    if len(parts) >= 2:
        title_part = parts[1].replace("_", " ")
        if title_part and (t == title_part or t.startswith(title_part)):
            return True
    return False


def filter_snippets_by_typology_source(
    snippets: List[RetrievedSnippet],
    *,
    chunk_types: List[str] | None,
    source_ids: List[str],
) -> List[RetrievedSnippet]:
    """
    Post-filter retrieval hits by source_id (exact UUID match) and optional chunk_type allow-list.
    """

    id_set = {s.strip() for s in source_ids if isinstance(s, str) and s.strip()}
    ct_allow = (
        {c.strip() for c in chunk_types if isinstance(c, str) and c.strip()}
        if chunk_types
        else None
    )

    out: List[RetrievedSnippet] = []
    for snip in snippets:
        payload = snip.payload if isinstance(snip.payload, Mapping) else {}
        if ct_allow:
            ct = snippet_chunk_type_value(payload)
            if not ct or ct not in ct_allow:
                continue
        if id_set:
            sid = snippet_source_id(payload)
            if sid not in id_set:
                continue
        out.append(snip)
    return out


def _diagnose_typology_post_filter(
    snippets: List[RetrievedSnippet],
    *,
    book_prefixes: List[str],
    authors: List[str] | None,
    chunk_types: List[str] | None,
    source_ids: List[str] | None,
) -> dict[str, object]:
    """Count first-failure drops vs filter_snippets_by_typology_source (debug)."""

    id_set = (
        {s.strip() for s in source_ids if isinstance(s, str) and s.strip()}
        if source_ids
        else set()
    )
    prefixes = [p.strip() for p in book_prefixes if p and p.strip()]
    author_allow = (
        {_normalize_person_name(a) for a in authors if isinstance(a, str) and a.strip()}
        if authors
        else None
    )
    ct_allow = (
        {c.strip() for c in chunk_types if isinstance(c, str) and c.strip()}
        if chunk_types
        else None
    )
    drop_ct = 0
    drop_au = 0
    drop_sid = 0
    drop_prefix = 0
    kept = 0
    sample_sid: list[str] = []
    sample_ct: list[str | None] = []
    sample_wv: list[object] = []
    for snip in snippets:
        payload = snip.payload if isinstance(snip.payload, Mapping) else {}
        pflat = _snippet_flat_payload(payload)
        if len(sample_wv) < 5:
            md = pflat.get("metadata") if isinstance(pflat.get("metadata"), Mapping) else None
            wv = md.get("worldviews") if isinstance(md, Mapping) else pflat.get("worldviews")
            sample_wv.append(wv)
        sid = snippet_source_id(payload)
        if len(sample_sid) < 10:
            sample_sid.append(sid)
        ct = snippet_chunk_type_value(payload)
        if len(sample_ct) < 10:
            sample_ct.append(ct)
        if ct_allow:
            if not ct or ct not in ct_allow:
                drop_ct += 1
                continue
        if author_allow:
            au = snippet_author(payload)
            if au and _normalize_person_name(au) not in author_allow:
                drop_au += 1
                continue
        if id_set:
            if sid not in id_set:
                drop_sid += 1
                continue
        else:
            st = snippet_source_title(payload)
            if prefixes:
                if not any(_source_title_matches_book_prefix(st, pref) for pref in prefixes):
                    drop_prefix += 1
                    continue
        kept += 1
    return {
        "n_snippets": len(snippets),
        "drop_chunk_type": drop_ct,
        "drop_author": drop_au,
        "drop_source_id": drop_sid,
        "drop_prefix": drop_prefix,
        "kept": kept,
        "sample_source_ids": sample_sid,
        "sample_chunk_types": sample_ct,
        "sample_worldviews": sample_wv,
        "id_set_size": len(id_set),
    }


async def typology_dense_retrieve(
    *,
    query: str,
    k: int,
    worldview: str | None,
    book_types: Iterable[str],
    collection: str,
    embedding_client: EmbeddingClient,
    qdrant_client: QdrantClient,
    source_ids: List[str],
    chunk_types: List[str] | None = None,
    query_prefix: str | None = None,
) -> List[RetrievedSnippet]:
    """
    Dense search with over-fetch, then post-filter by source_id UUID and chunk_type.
    """

    if k <= 0:
        return []

    multipliers = (3, 6, 12, 24)
    last_filtered: List[RetrievedSnippet] = []

    for mult in multipliers:
        fetch_k = min(max(k * mult, k + 20), 400)
        raw = await dense_retrieve(
            query=query,
            k=fetch_k,
            worldview=worldview,
            book_types=book_types,
            collection=collection,
            embedding_client=embedding_client,
            qdrant_client=qdrant_client,
            query_prefix=query_prefix,
        )
        filtered = filter_snippets_by_typology_source(
            raw,
            chunk_types=chunk_types,
            source_ids=source_ids,
        )
        last_filtered = filtered
        if len(filtered) >= min(k, 6) or mult == multipliers[-1]:
            break

    return last_filtered[:k]


def build_context(snippets: Iterable[RetrievedSnippet], max_chars: int = 12000) -> Tuple[str, List[str]]:
    """Render a joined context string and collect chunk_ids for telemetry."""
    parts: list[str] = []
    refs: list[str] = []
    total = 0
    for snip in snippets:
        text = snip.text.strip()
        if not text:
            continue
        cid = _extract_chunk_id(snip.payload) or ""
        if cid:
            refs.append(cid)
        snippet = text
        if total + len(snippet) > max_chars:
            break
        parts.append(snippet)
        total += len(snippet)
    return "\n\n".join(parts), refs


def build_context_numbered(
    snippets: Iterable[RetrievedSnippet],
    start_index: int = 1,
    max_chars: int = 12000,
    include_score: bool = False,
) -> Tuple[str, List[str], List[Tuple[int, str, str, Mapping[str, object], float]]]:
    """Like build_context but prefixes each chunk with [N]. Returns (context, refs, index_map).
    index_map: list of (index, chunk_id, text, payload_meta, retrieval_score) for citation linking.
    If include_score, each chunk is prefixed with (r: X.X) for retrieval relevance.

    Raw scores may mix dense (often 0–1) with sparse/BM25 (unbounded). For display and index_map
    we map the *shown* batch to 0..1 when max(raw) > 1 so (r:) stays comparable."""
    material = list(snippets)
    rows: list[Tuple[RetrievedSnippet, int, str, str, Mapping[str, object]]] = []
    total = 0
    for snip in material:
        text = snip.text.strip()
        if not text:
            continue
        num = start_index + len(rows)
        payload = snip.payload if isinstance(snip.payload, Mapping) else {}
        meta = payload.get("payload", payload) if isinstance(payload.get("payload"), Mapping) else payload
        if not isinstance(meta, dict):
            meta = {}
        cid = _extract_chunk_id(snip.payload) or ""
        if include_score:
            chunk_type = snippet_chunk_type_value(payload) or ""
            ct_str = f", {chunk_type}" if chunk_type else ""
            # Width budget: keep score formatting consistent with the final render.
            score_str = f" (r: {float(snip.score):.4f}{ct_str})"
        else:
            score_str = ""
        prefixed = f"[{num}]{score_str} {text}"
        if total + len(prefixed) > max_chars:
            break
        rows.append((snip, num, cid, text, meta))
        total += len(prefixed)

    # Show *raw* retrieval scores (now that Hybrid stores the fused RRF score
    # directly on `RetrievedSnippet.score`). No min-max normalization.
    raw_scores = [float(s.score) for s, *_ in rows]
    disp_scores = raw_scores

    # #region agent log
    if include_score and raw_scores:
        try:
            _p = "/Users/michael/Reniets/Ai/ragkeep/.cursor/debug-b2cd2e.log"
            with open(_p, "a", encoding="utf-8") as _f:
                _f.write(
                    json.dumps(
                        {
                            "sessionId": "b2cd2e",
                            "hypothesisId": "H1",
                            "location": "retrievers.py:build_context_numbered",
                            "message": "retrieval_score_display",
                            "data": {
                                "raw_scores": raw_scores[:12],
                                "disp_scores": disp_scores[:12],
                            },
                            "timestamp": int(time.time() * 1000),
                        }
                    )
                    + "\n"
                )
        except Exception:
            pass
    # #endregion

    parts: list[str] = []
    refs: list[str] = []
    index_map: list[Tuple[int, str, str, Mapping[str, object], float]] = []
    for (snip, num, cid, text, meta), dscore in zip(rows, disp_scores):
        if cid:
            refs.append(cid)
        index_map.append((num, cid, text, meta, dscore))
        if include_score:
            payload = snip.payload if isinstance(snip.payload, Mapping) else {}
            chunk_type = snippet_chunk_type_value(payload) or ""
            ct_str = f", {chunk_type}" if chunk_type else ""
            score_str = f" (r: {dscore:.4f}{ct_str})"
        else:
            score_str = ""
        parts.append(f"[{num}]{score_str} {text}")
    return "\n\n".join(parts), refs, index_map
