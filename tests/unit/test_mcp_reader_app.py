"""Philo reader as MCP App: tool and resource metadata, open_reader, get_chapter."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.config import settings
from app.mcp_server import reader_app
from app.mcp_server.aliases import McpAliasResourceMiddleware, request_mcp_base
from app.mcp_server.reader_app import READER_URI, claude_domain


@pytest.fixture
def hosts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "mcp_base_url", "https://api.ragxxx.com")
    monkeypatch.setattr(settings, "mcp_alias_base_urls", "https://philo.ragxxx.com")
    monkeypatch.setattr(settings, "web_app_base_url", "https://lesen.ragxxx.com")


def _server():
    from app.mcp_server.server import _build_mcp_server

    return _build_mcp_server()


def test_claude_domain_matches_docs_example() -> None:
    assert claude_domain("https://example.com/mcp") == "c3d80a4ed901ee05b21755a88273b4a4.claudemcpcontent.com"
    assert claude_domain("https://example.com/mcp/") != claude_domain("https://example.com/mcp")


def test_tool_meta(hosts) -> None:
    tools = {t.name: t.model_dump(by_alias=True, exclude_none=True) for t in asyncio.run(_server().list_tools())}
    assert tools["open_reader"]["_meta"]["ui"]["resourceUri"] == READER_URI
    assert set(tools["open_reader"]["inputSchema"]["properties"]) == {"paragraph_id", "source_id"}
    # Whole chapters stay out of the model's tool list.
    assert tools["get_chapter"]["_meta"]["ui"]["visibility"] == ["app"]
    assert "visibility" not in tools["web_login"].get("_meta", {}).get("ui", {})


def test_resource_listed_with_mcp_app_mime(hosts) -> None:
    res = [r for r in asyncio.run(_server().list_resources()) if str(r.uri) == READER_URI]
    assert len(res) == 1 and res[0].mime_type == "text/html;profile=mcp-app"


def test_resource_domain_follows_request_host(hosts) -> None:
    server = _server()

    async def read_on(host: str) -> dict[str, Any]:
        seen: dict[str, Any] = {}

        async def inner(scope, receive, send):
            seen["base"] = request_mcp_base()
            contents = await server.read_resource(READER_URI)
            seen["item"] = contents[0]

        await McpAliasResourceMiddleware(inner)(
            {"type": "http", "headers": [(b"host", host.encode())]}, None, None
        )
        return seen

    canonical = asyncio.run(read_on("api.ragxxx.com"))
    alias = asyncio.run(read_on("philo.ragxxx.com"))
    assert canonical["base"] == "https://api.ragxxx.com"
    assert alias["base"] == "https://philo.ragxxx.com"
    ui = canonical["item"].meta["ui"]
    assert canonical["item"].mime_type == "text/html;profile=mcp-app"
    assert ui["domain"] == claude_domain("https://api.ragxxx.com/mcp")
    assert alias["item"].meta["ui"]["domain"] == claude_domain("https://philo.ragxxx.com/mcp")
    assert ui["preferredDisplayMode"] == "fullscreen"
    assert set(ui["availableDisplayModes"]) == {"inline", "fullscreen"}
    assert ui["csp"]["connectDomains"] == []
    assert all(d.startswith("https://") for d in ui["csp"]["resourceDomains"])
    assert request_mcp_base() == "https://api.ragxxx.com"  # reset after the request


def test_built_reader_is_one_file_without_openai() -> None:
    html = reader_app._HTML_PATH.read_text(encoding="utf-8")
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "<script" in html and 'src="./' not in html  # inlined, no relative assets
    assert "window.openai" not in html


def _passage(**over: Any) -> dict[str, Any]:
    base = {
        "paragraph_id": "p-1", "source_id": "s-1", "segment_index": 3, "paragraph_number": 5,
        "segment_title": "Vierter Vortrag", "text": "Sie sehen, wie ich es gestern aufgezeichnet habe.",
        "citation": {"zitierform": "Reihe, Vortrag 4, Berlin, 23. Januar 1914, Abs. 5",
                     "return_url": "https://api.ragxxx.com/passage/p-1"},
    }
    base.update(over)
    return base


def test_open_reader_text_for_clients_without_ui(hosts, monkeypatch) -> None:
    async def fake_get_passage(**kw):
        assert kw == {"paragraph_id": "p-1"}
        return _passage()

    monkeypatch.setattr("app.mcp_server.tools.get_passage", fake_get_passage)
    res = asyncio.run(reader_app.open_reader(" p-1 "))
    text = res.content[0].text
    assert not res.is_error
    assert "Reihe, Vortrag 4, Berlin, 23. Januar 1914, Abs. 5" in text
    assert "Sie sehen" in text and "https://api.ragxxx.com/passage/p-1" in text
    sc = res.structured_content
    assert sc["web_path"] == "/lesen/s-1/3#p-1"
    assert sc["web_url"] == "https://lesen.ragxxx.com/lesen/s-1/3#p-1"
    assert sc["zitierform"].endswith("Abs. 5")


def test_open_reader_unknown_paragraph(hosts, monkeypatch) -> None:
    async def fake_get_passage(**kw):
        return {"error": "paragraph not found"}

    monkeypatch.setattr("app.mcp_server.tools.get_passage", fake_get_passage)
    res = asyncio.run(reader_app.open_reader("nope"))
    assert res.is_error and "nicht gefunden" in res.content[0].text


def test_get_chapter_uses_load_chapter(hosts, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_load(engine, **kw):
        calls.append(kw)
        return {"source_id": "s-1", "segment_index": 3, "paragraphs": []} if kw.get("paragraph_id") == "p-1" else None

    monkeypatch.setattr("app.services.web_reader_service.load_chapter", fake_load)
    monkeypatch.setattr("app.db.session.get_engine", lambda: object())
    ok = asyncio.run(reader_app.get_chapter(paragraph_id="p-1"))
    assert ok["web_url"] == "https://lesen.ragxxx.com/lesen/s-1/3"
    assert asyncio.run(reader_app.get_chapter(source_id="x", segment="1"))["code"] == "not_found"
    assert "error" in asyncio.run(reader_app.get_chapter())
    assert calls[0] == {"source_id": None, "segment": None, "paragraph_id": "p-1"}


def test_open_reader_by_source_id_opens_first_paragraph(hosts, monkeypatch) -> None:
    async def fake_first(sid):
        return "p-1" if sid == "s-1" else None

    async def fake_get_passage(**kw):
        assert kw == {"paragraph_id": "p-1"}
        return _passage()

    monkeypatch.setattr(reader_app, "_first_paragraph_id", fake_first)
    monkeypatch.setattr("app.mcp_server.tools.get_passage", fake_get_passage)
    assert asyncio.run(reader_app.open_reader(source_id="s-1")).structured_content["paragraph_id"] == "p-1"
    assert asyncio.run(reader_app.open_reader(source_id="none")).is_error
    assert asyncio.run(reader_app.open_reader()).is_error


def test_instructions_route_lectures_to_corpus_and_reader() -> None:
    from app.mcp_server.server import _SERVER_INSTRUCTIONS as text

    assert "open_reader(source_id=" in text
    assert "has_chunks: true" in text
    assert "frei nutzen, wenn der Korpus zu duenn ist" not in text


def test_server_advertises_mcp_apps_extension(hosts) -> None:
    # Hosts render ui:// views only for servers that negotiate the extension (SEP-2133).
    caps = _server()._lowlevel_server.create_initialization_options().capabilities
    assert "io.modelcontextprotocol/ui" in (caps.extensions or {})
