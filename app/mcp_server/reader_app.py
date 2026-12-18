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

from mcp_types import CallToolResult, TextContent

from app.config import settings
from app.mcp_server.aliases import mcp_resource_url, request_mcp_base

READER_URI = "ui://philo/reader"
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


def resource_ui_meta(base: str | None = None) -> dict[str, Any]:
    """``_meta.ui`` for the reader resource; ``domain`` follows the request host."""
    ui: dict[str, Any] = {
        "availableDisplayModes": ["inline", "fullscreen"],
        "preferredDisplayMode": "fullscreen",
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


async def open_reader(paragraph_id: str | None = None, source_id: str | None = None) -> CallToolResult:
    from .tools import get_passage

    pid = (paragraph_id or "").strip()
    sid = (source_id or "").strip()
    if not pid and sid:
        pid = await _first_paragraph_id(sid) or ""
        if not pid:
            return CallToolResult(
                content=[TextContent(type="text", text=f"Kein Text im Korpus fuer source_id {sid}.")],
                is_error=True,
            )
    if not pid:
        return CallToolResult(
            content=[TextContent(type="text", text="paragraph_id oder source_id angeben.")],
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
