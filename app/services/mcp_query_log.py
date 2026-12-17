"""Log search_corpus calls and their returned hits (plan suche-lesen-web §9).

Writing never blocks or breaks the MCP answer: rows are built from the tool
result, inserted in a background thread, and every error is only logged.
search_ga is not logged. The user is stored as sha256(salt + user_id).
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections.abc import Mapping
from typing import Any

from sqlalchemy import insert

from app.config import settings
from app.db.session import get_engine
from app.db.tables import mcp_queries_table, mcp_query_hits_table

logger = logging.getLogger(__name__)

TOOL_SEARCH_CORPUS = "search_corpus"
QUERY_TEXT_MAX = 2000
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

# Background tasks must be referenced until done, or asyncio may drop them.
_pending: set[asyncio.Task[Any]] = set()


def hash_user(user_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}{user_id}".encode("utf-8")).hexdigest()


def _text(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _int(value: Any) -> int | None:
    try:
        return int(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> float | None:
    try:
        return float(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _uuid(value: Any) -> str | None:
    s = _text(value)
    return s if s and _UUID_RE.match(s) else None


def _hit_row(rank: int, hit: Mapping[str, Any]) -> dict[str, Any]:
    citation = hit.get("citation") if isinstance(hit.get("citation"), Mapping) else {}
    return {
        "rank": rank,
        "hit_kind": "hit",
        "chunk_type": _text(hit.get("chunk_type")),
        "chunk_id": _text(hit.get("chunk_id")),
        "source_id": _text(hit.get("source_id")),
        "series": _text(citation.get("reihe")),
        "paragraph_id": _uuid(hit.get("paragraph_id") or citation.get("paragraph_id")),
        "paragraph_number": _int(citation.get("paragraph_number")),
        "score": _float(hit.get("score")),
        "source_title": _text(hit.get("title") or citation.get("band")),
        "segment_title": _text(hit.get("segment_title") or citation.get("segment_title")),
        "zitierform": _text(citation.get("zitierform") or hit.get("zitierform")),
        "return_url": _text(citation.get("return_url") or hit.get("return_url")),
        "selected": True,
    }


def _wegweiser_row(rank: int, entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "rank": rank,
        "hit_kind": "wegweiser",
        "chunk_type": _text(entry.get("kind")),
        "chunk_id": _text(entry.get("ref")),
        "source_id": None,
        "series": None,
        "paragraph_id": None,
        "paragraph_number": None,
        "score": _float(entry.get("score")),
        "source_title": _text(entry.get("titel")),
        "segment_title": None,
        "zitierform": None,
        "return_url": None,
        "selected": True,
    }


def build_rows(
    *,
    args: Mapping[str, Any],
    result: Mapping[str, Any],
    user_id: str,
    salt: str,
    client: str | None,
    latency_ms: int | None,
    assistant: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Turn one search_corpus call into a query row and hit rows.

    Returns None for results that are not worth logging (errors).
    """
    if not isinstance(result, Mapping) or result.get("error"):
        return None
    query_text = _text(args.get("query"))
    if query_text and len(query_text) > QUERY_TEXT_MAX:
        query_text = query_text[:QUERY_TEXT_MAX]
    other_args = {
        k: v for k, v in args.items() if k != "query" and v is not None and v != "" and v != []
    }
    query_row = {
        "user_hash": hash_user(user_id, salt),
        "assistant": assistant,
        "tool_name": TOOL_SEARCH_CORPUS,
        "args": other_args,
        "query_text": query_text,
        "model": None,  # MCP does not carry the calling model (plan §9, Befunde)
        "client": _text(client),
        "collection": assistant,
        "k": _int(args.get("limit")),
        "latency_ms": latency_ms,
    }
    hits = result.get("hits") if isinstance(result.get("hits"), list) else []
    weg = result.get("wegweiser") if isinstance(result.get("wegweiser"), list) else []
    rows = [_hit_row(i, h) for i, h in enumerate(hits, start=1) if isinstance(h, Mapping)]
    rows += [_wegweiser_row(i, w) for i, w in enumerate(weg, start=1) if isinstance(w, Mapping)]
    return query_row, rows


def write_rows(query_row: dict[str, Any], hit_rows: list[dict[str, Any]]) -> None:
    """Insert one query and its hits in one transaction."""
    with get_engine().begin() as conn:
        query_id = conn.execute(
            insert(mcp_queries_table).values(**query_row).returning(mcp_queries_table.c.query_id)
        ).scalar_one()
        if hit_rows:
            conn.execute(
                insert(mcp_query_hits_table),
                [{**r, "query_id": str(query_id)} for r in hit_rows],
            )


def _write_safely(query_row: dict[str, Any], hit_rows: list[dict[str, Any]]) -> None:
    try:
        write_rows(query_row, hit_rows)
    except Exception:  # never let the log break anything
        logger.exception("MCP query log: insert failed")


def schedule_corpus_query_log(
    *,
    args: Mapping[str, Any],
    result: Any,
    user_id: str | None,
    client: str | None,
    latency_ms: int | None,
) -> None:
    """Fire-and-forget logging of one search_corpus call. Never raises."""
    try:
        if not settings.query_log:
            return
        salt = (settings.query_log_salt or "").strip()
        if not salt:
            logger.warning("MCP query log is on but RAGRUN_QUERY_LOG_SALT is empty; not logging")
            return
        if not user_id:
            return
        built = build_rows(
            args=args,
            result=result,
            user_id=user_id,
            salt=salt,
            client=client,
            latency_ms=latency_ms,
            assistant=settings.app_default_assistant_slug,
        )
        if built is None:
            return
        task = asyncio.get_running_loop().create_task(asyncio.to_thread(_write_safely, *built))
        _pending.add(task)
        task.add_done_callback(_pending.discard)
    except Exception:
        logger.exception("MCP query log: scheduling failed")
