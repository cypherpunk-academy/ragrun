"""Philo reader as an MCP App (extension io.modelcontextprotocol/ui).

``open_reader`` names the ``ui://`` resource below; hosts that render MCP Apps
show the reader, other clients use the text result. The reader loads whole
chapters through ``get_chapter`` (visible to the app only) and never holds a
token: every call goes through the host bridge with the connector's token.
"""
from __future__ import annotations

import asyncio
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import logging

from mcp_types import CallToolResult, TextContent

from app.config import settings
from app.mcp_server.aliases import mcp_resource_url, request_mcp_base

logger = logging.getLogger(__name__)

def _html_version() -> str:
    """Short content hash of the built reader: part of the URI, so hosts that cache
    the view by URI (claude.ai does) load each new build."""
    try:
        return hashlib.sha256((Path(__file__).parent / "ui" / "reader.html").read_bytes()).hexdigest()[:10]
    except OSError:
        return "dev"


READER_URI = f"ui://philo/reader/{_html_version()}"
MIME_TYPE = "text/html;profile=mcp-app"
_HTML_PATH = Path(__file__).parent / "ui" / "reader.html"

_PLACEHOLDER = (
    "<!DOCTYPE html><html lang=\"de\"><meta charset=\"utf-8\">"
    "<body><p>Der Leser ist nicht gebaut (npm run build:mcp-app).</p></body></html>"
)


@lru_cache(maxsize=1)
def reader_html() -> str:
    try:
        return _HTML_PATH.read_text(encoding="utf-8")
    except OSError:
        return _PLACEHOLDER


def claude_domain(connector_url: str) -> str:
    """Claude's sandbox origin: first 32 hex of sha256(connector URL)."""
    digest = hashlib.sha256(connector_url.encode("utf-8")).hexdigest()[:32]
    return f"{digest}.claudemcpcontent.com"


def resource_ui_meta(base: str | None = None, preferred: str = "fullscreen") -> dict[str, Any]:
    """``_meta.ui`` for a reader resource; ``domain`` follows the request host."""
    ui: dict[str, Any] = {
        "availableDisplayModes": ["inline", "fullscreen"],
        "preferredDisplayMode": preferred,
        "prefersBorder": True,
        # Data arrives over the host bridge; only the reader's web fonts load.
        "csp": {
            "connectDomains": [],
            "resourceDomains": ["https://fonts.googleapis.com", "https://fonts.gstatic.com"],
        },
    }
    base = (base if base is not None else request_mcp_base()).strip().rstrip("/")
    if base:
        ui["domain"] = claude_domain(mcp_resource_url(base))
    return {"ui": ui}


OPEN_READER_META = {"ui": {"resourceUri": READER_URI}, "ui/resourceUri": READER_URI}
VIEW_PREFERENCE = {READER_URI: "fullscreen"}
APP_ONLY_META = {"ui": {"visibility": ["app"]}}


def web_path(source_id: str, segment_index: int | None, paragraph_id: str | None = None) -> str:
    """Path in the web reader, as ``readHref`` in web/src/lib/format.ts."""
    path = f"/lesen/{source_id}"
    if segment_index is not None:
        path += f"/{segment_index}"
    if paragraph_id:
        path += f"#{paragraph_id}"
    return path


def _web_base() -> str:
    return (settings.web_app_base_url or "").strip().rstrip("/")


async def _first_paragraph_id(source_id: str) -> str | None:
    from app.db.session import get_engine
    from app.services.web_reader_service import load_chapter

    chapter = await asyncio.to_thread(load_chapter, get_engine(), source_id=source_id)
    paras = (chapter or {}).get("paragraphs") or []
    return str(paras[0]["id"]) if paras else None


MAX_REFS = 12


async def _ref_entries(ids: list[str]) -> list[dict[str, Any]]:
    """[1], [2], … of an answer: zitierform and place of each paragraph, in order."""
    from .tools import get_passage

    passages = await asyncio.gather(*(get_passage(paragraph_id=i) for i in ids), return_exceptions=True)
    out: list[dict[str, Any]] = []
    for n, (pid, passage) in enumerate(zip(ids, passages), start=1):
        if not isinstance(passage, dict) or passage.get("error") or not passage.get("paragraph_id"):
            continue
        citation = passage.get("citation") or {}
        out.append({
            "n": n,
            "paragraph_id": pid,
            "source_id": str(passage["source_id"]),
            "segment_index": passage.get("segment_index"),
            "paragraph_number": passage.get("paragraph_number"),
            "zitierform": str(citation.get("zitierform") or passage.get("segment_title") or ""),
            "return_url": str(citation.get("return_url") or ""),
        })
    return out


READER_QUESTION_MANY = "🧐 Soll ich alle Quellen oder eine davon im Leser öffnen?"
READER_QUESTION_ONE = "🧐 Soll ich die Quelle im Leser öffnen?"


def _strip_return_urls(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_return_urls(v) for k, v in obj.items() if k != "return_url"}
    if isinstance(obj, list):
        return [_strip_return_urls(v) for v in obj]
    return obj


def _corpus_paragraph_ids(result: dict[str, Any]) -> list[str]:
    """Paragraph ids of hits/paragraphs the reader can open (not GA, curated_text, harvest)."""
    ids: list[str] = []
    for key in ("hits", "paragraphs"):
        for item in result.get(key) or []:
            if isinstance(item, dict) and item.get("paragraph_id") and item.get("chunk_type") not in ("curated_text", "harvest"):
                ids.append(str(item["paragraph_id"]))
    if result.get("paragraph_id"):
        ids.append(str(result["paragraph_id"]))
    return list(dict.fromkeys(ids))


def reader_citations(result: Any, *, reader: bool) -> Any:
    """For clients that show the reader: no web links, and the closing question instead.

    The source list then has zitierform only (rule: no return_url, no link); "alle"
    opens the reader with open_reader(refs=…), one number with open_reader(paragraph_id=…).
    """
    if not reader or not isinstance(result, dict) or result.get("error"):
        return result
    out = _strip_return_urls(result)
    ids = _corpus_paragraph_ids(result)
    if ids:
        question = READER_QUESTION_ONE if len(ids) == 1 else READER_QUESTION_MANY
        out = {
            "leser": (
                "Quellenliste ohne Links (nur zitierform). Am Ende der Antwort als eigene Zeile genau: "
                f"{question} — \"alle\": open_reader(refs=[paragraph_id von [1], [2], …]); "
                "eine Nummer: open_reader(paragraph_id=…)."
            ),
            **out,
        }
    return out


async def open_reader(
    paragraph_id: str | None = None,
    source_id: str | None = None,
    refs: list[str] | None = None,
) -> CallToolResult:
    from .tools import get_passage

    ref_ids = [r.strip() for r in (refs or []) if isinstance(r, str) and r.strip()][:MAX_REFS]
    entries = await _ref_entries(ref_ids) if ref_ids else []
    if ref_ids:
        # Counts only: whether the model passed paragraph ids the corpus knows.
        logger.info("open_reader refs=%d found=%d", len(ref_ids), len(entries))
    pid = (paragraph_id or "").strip() or (entries[0]["paragraph_id"] if entries else "")
    sid = (source_id or "").strip()
    if not pid and sid:
        pid = await _first_paragraph_id(sid) or ""
        if not pid:
            return CallToolResult(
                content=[TextContent(type="text", text=f"Kein Text im Korpus fuer source_id {sid}.")],
                is_error=True,
            )
    if not pid:
        msg = ("Keine der Quellen im Korpus gefunden (paragraph_id aus search_corpus angeben)."
               if ref_ids else "paragraph_id oder source_id angeben.")
        return CallToolResult(
            content=[TextContent(type="text", text=msg)],
            is_error=True,
        )
    passage = await get_passage(paragraph_id=pid)
    if not isinstance(passage, dict) or passage.get("error") or not passage.get("paragraph_id"):
        err = (passage or {}).get("error") if isinstance(passage, dict) else None
        return CallToolResult(
            content=[TextContent(type="text", text=f"Absatz nicht gefunden: {err or pid}")],
            is_error=True,
        )

    citation = passage.get("citation") or {}
    zitierform = str(citation.get("zitierform") or passage.get("segment_title") or "")
    return_url = str(citation.get("return_url") or "")
    source_id = str(passage["source_id"])
    segment_index = passage.get("segment_index")
    path = web_path(source_id, segment_index, pid)
    base = _web_base()

    if entries:
        lines = [f"Leser geöffnet mit {len(entries)} Quellen, bei [1]:"]
        lines += [f"[{r['n']}] {r['zitierform']}" for r in entries]
    else:
        lines = [f"Leser geöffnet: {zitierform}", "", str(passage.get("text") or "").strip()]
        if return_url:
            lines += ["", f"return_url: {return_url}"]
    structured = {
        "paragraph_id": pid,
        "source_id": source_id,
        "segment_index": segment_index,
        "paragraph_number": passage.get("paragraph_number"),
        "zitierform": zitierform,
        "return_url": return_url,
        "web_path": path,
        "web_url": f"{base}{path}" if base else "",
        "text": str(passage.get("text") or ""),
    }
    if entries:
        structured["refs"] = entries
    return CallToolResult(
        content=[TextContent(type="text", text="\n".join(lines))],
        structured_content=structured,
    )


async def get_chapter(
    source_id: str | None = None,
    segment: str | None = None,
    paragraph_id: str | None = None,
) -> dict[str, Any]:
    from app.db.session import get_engine
    from app.services.web_reader_service import load_chapter

    if not (source_id or paragraph_id):
        return {"error": "source_id or paragraph_id required"}
    chapter = await asyncio.to_thread(
        load_chapter, get_engine(), source_id=source_id, segment=segment, paragraph_id=paragraph_id
    )
    if chapter is None:
        return {"error": "chapter not found", "code": "not_found"}
    base = _web_base()
    chapter["web_url"] = f"{base}{web_path(chapter['source_id'], chapter['segment_index'])}" if base else ""
    return chapter


# ---------------------------------------------------------------------------
# Comments and protocol for the reader view (app only).
# Same shapes as the web API (app/api/web_api.py), same repository, and the
# user is the connector's token subject: the view never holds a token.
# ---------------------------------------------------------------------------


def _user() -> str | None:
    from .tools import _get_user_id

    return _get_user_id()


def _err(err: Any) -> dict[str, Any]:
    from app.services import comments_repository as repo

    if isinstance(err, repo.CommentError):
        return {"error": err.message, "code": err.code}
    if isinstance(err, dict):
        return {"error": str(err.get("error") or "error"), "code": str(err.get("code") or "error")}
    return {"error": str(err), "code": "error"}


_NOT_SIGNED_IN = {"error": "not authenticated", "code": "not_authenticated"}


def _segment(source_id: str, segment: str | int) -> int:
    from app.db.session import get_engine
    from app.services import comments_repository as repo

    with get_engine().connect() as conn:
        found = repo.resolve_segment(conn, source_id, str(segment))
    if found is None:
        raise repo.CommentError("segment_not_found", "chapter or lecture not found")
    return found[0]


async def list_comments(source_id: str, segment: str) -> dict[str, Any]:
    from app.db.session import get_engine
    from app.services import comments_repository as repo

    uid = _user()
    if not uid:
        return _NOT_SIGNED_IN
    try:
        seg = await asyncio.to_thread(_segment, source_id, segment)
    except repo.CommentError as err:
        return _err(err)
    items = await asyncio.to_thread(
        repo.list_comments, get_engine(), uid, kind="comment", source_id=source_id, segment_index=seg, limit=200,
    )
    return {"comments": items}


async def save_comment(
    comment_id: str | None = None,
    expected_version: int | None = None,
    title: str | None = None,
    content: str | None = None,
    from_paragraph_id: str | None = None,
    to_paragraph_id: str | None = None,
    remove_paragraphs: bool = False,
    source_id: str | None = None,
    segment_index: int | None = None,
    quote: str | None = None,
    fields: list[str] | None = None,
) -> dict[str, Any]:
    """Create (no comment_id) or update a comment; returns the stored comment.

    On update only the names in ``fields`` change (title, content, paragraphs),
    as the web API's PATCH changes only the fields sent.
    """
    from app.db.session import get_engine
    from app.services import comments_repository as repo

    uid = _user()
    if not uid:
        return _NOT_SIGNED_IN
    engine = get_engine()
    try:
        if not comment_id:
            created = await asyncio.to_thread(
                repo.create_comment, engine, uid,
                content=content or "", title=title, kind="comment",
                from_paragraph_id=from_paragraph_id, to_paragraph_id=to_paragraph_id,
                source_id=source_id, segment_index=segment_index, quote=quote, created_by="user",
            )
            cid = created["id"]
        else:
            if expected_version is None:
                return {"error": "expected_version required", "code": "invalid"}
            sent = set(fields or [])
            kwargs: dict[str, Any] = {}
            if "title" in sent:
                kwargs["title"] = title
            if "content" in sent:
                kwargs["content"] = content
            if remove_paragraphs:
                kwargs["paragraphs"] = None
            elif "paragraphs" in sent:
                start = from_paragraph_id or to_paragraph_id
                kwargs["paragraphs"] = (start, to_paragraph_id or start)
            result = await asyncio.to_thread(
                repo.update_comment, engine, uid, comment_id,
                expected_version=expected_version, changed_by="user", **kwargs,
            )
            if not result.get("ok"):
                return _err(result)
            cid = comment_id
    except repo.CommentError as err:
        return _err(err)
    comment = await asyncio.to_thread(repo.get_comment, engine, uid, cid)
    return comment or {"error": "comment not found", "code": "not_found"}


async def delete_comment(comment_id: str) -> dict[str, Any]:
    from app.db.session import get_engine
    from app.services import comments_repository as repo

    uid = _user()
    if not uid:
        return _NOT_SIGNED_IN
    result = await asyncio.to_thread(repo.delete_comment, get_engine(), uid, comment_id)
    return {"ok": True} if result.get("ok") else _err(result)


async def protocol(
    source_id: str,
    segment: str,
    append: str | None = None,
    from_paragraph_id: str | None = None,
) -> dict[str, Any]:
    """Read the protocol of a chapter; with ``append`` add a note first."""
    from app.db.session import get_engine
    from app.services import comments_repository as repo

    uid = _user()
    if not uid:
        return _NOT_SIGNED_IN
    engine = get_engine()
    try:
        seg = await asyncio.to_thread(_segment, source_id, segment)
        if append and append.strip():
            await asyncio.to_thread(
                repo.append_protocol, engine, uid,
                source_id=source_id, segment_index=seg, entry_type="note", content=append.strip(),
                from_paragraph_id=from_paragraph_id, to_paragraph_id=from_paragraph_id,
            )
    except repo.CommentError as err:
        return _err(err)
    entries = await asyncio.to_thread(repo.list_protocol, engine, uid, source_id, seg)
    return {"source_id": source_id, "segment_index": seg, "entries": entries}


# ---------------------------------------------------------------------------
# Author and series pages inside the reader (app only, public data as the web API).
# ---------------------------------------------------------------------------


async def get_author(slug: str) -> dict[str, Any]:
    from app.db.session import get_engine
    from app.services.web_reader_service import load_author

    author = await asyncio.to_thread(load_author, get_engine(), (slug or "").strip())
    return author if author is not None else {"error": "author not found", "code": "not_found"}


async def get_series(series_id: str) -> dict[str, Any]:
    from app.db.session import get_engine
    from app.services.web_reader_service import load_series

    series = await asyncio.to_thread(load_series, get_engine(), (series_id or "").strip())
    return series if series is not None else {"error": "series not found", "code": "not_found"}
