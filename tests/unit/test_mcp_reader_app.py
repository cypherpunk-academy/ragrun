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
    assert set(tools["open_reader"]["inputSchema"]["properties"]) == {"paragraph_id", "source_id", "refs"}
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


# ---- comments and protocol for the reader view ----------------------------

def test_reader_note_tools_are_app_only():
    import asyncio
    from app.mcp_server.server import _build_mcp_server

    tools = {t.name: t for t in asyncio.run(_build_mcp_server().list_tools())}
    for name in ("reader_comments", "reader_save_comment", "reader_delete_comment",
                 "reader_author", "reader_series"):
        assert tools[name].meta["ui"]["visibility"] == ["app"], name
    assert "reader_protocol" not in tools  # the protocol runs in the background, the reader does not show it


def test_reader_notes_need_the_connector_user(monkeypatch):
    import asyncio
    from app.mcp_server import reader_app

    monkeypatch.setattr(reader_app, "_user", lambda: None)
    assert asyncio.run(reader_app.list_comments("s", "1"))["code"] == "not_authenticated"
    assert asyncio.run(reader_app.save_comment(content="x"))["code"] == "not_authenticated"
    assert asyncio.run(reader_app.delete_comment("c"))["code"] == "not_authenticated"


def test_reader_save_comment_sends_only_changed_fields(monkeypatch):
    import asyncio
    from app.mcp_server import reader_app
    from app.services import comments_repository as repo

    seen = {}
    monkeypatch.setattr(reader_app, "_user", lambda: "u1")
    monkeypatch.setattr("app.db.session.get_engine", lambda: object())

    def fake_update(engine, uid, cid, *, expected_version, changed_by, **kw):
        seen.update(uid=uid, cid=cid, version=expected_version, by=changed_by, kw=kw)
        return {"ok": True}

    monkeypatch.setattr(repo, "update_comment", fake_update)
    monkeypatch.setattr(repo, "get_comment", lambda e, u, c: {"id": c, "version": 3})
    out = asyncio.run(reader_app.save_comment(
        comment_id="c1", expected_version=2, title="Neu", content="ignoriert", fields=["title"],
    ))
    assert out == {"id": "c1", "version": 3}
    assert seen == {"uid": "u1", "cid": "c1", "version": 2, "by": "user", "kw": {"title": "Neu"}}

    monkeypatch.setattr(repo, "update_comment", lambda *a, **k: {"ok": False, "error": "conflict", "code": "conflict"})
    assert asyncio.run(reader_app.save_comment(comment_id="c1", expected_version=1, fields=[]))["code"] == "conflict"


def test_reader_uri_carries_the_build_hash():
    import hashlib
    from app.mcp_server import reader_app

    digest = hashlib.sha256(reader_app._HTML_PATH.read_bytes()).hexdigest()[:10]
    assert reader_app.READER_URI == f"ui://philo/reader/{digest}"
    assert reader_app.OPEN_READER_META["ui"]["resourceUri"] == reader_app.READER_URI


def test_instructions_ask_back_on_a_bare_handoff():
    from app.mcp_server.server import _build_mcp_server

    text = _build_mcp_server().instructions
    assert "Ohne eigene Frage" in text and "hoechstens ein Satz" in text


def test_open_reader_with_refs_opens_all_sources(monkeypatch):
    import asyncio
    from app.mcp_server import reader_app
    from app.mcp_server.server import _build_mcp_server

    m = _build_mcp_server()
    tools = {t.name: t for t in asyncio.run(m.list_tools())}
    assert "show_sources" not in tools
    assert "refs" in tools["open_reader"].input_schema["properties"]
    assert not [r for r in asyncio.run(m.list_resources()) if "sources" in str(r.uri)]
    assert asyncio.run(m.read_resource(reader_app.READER_URI))[0].meta["ui"]["preferredDisplayMode"] == "fullscreen"

    async def fake_passage(paragraph_id=None, **_):
        if paragraph_id == "bad":
            return {"error": "not found"}
        n = int(paragraph_id[1:])
        return {"paragraph_id": paragraph_id, "source_id": "s1", "segment_index": 3, "paragraph_number": n,
                "text": f"Text {n}",
                "citation": {"zitierform": f"Vortrag 4, Abs. {n}", "return_url": f"https://x/passage/{paragraph_id}"}}

    monkeypatch.setattr("app.mcp_server.tools.get_passage", fake_passage)
    res = asyncio.run(reader_app.open_reader(refs=["p5", "bad", "p9"]))
    refs = res.structured_content["refs"]
    assert [(r["n"], r["paragraph_number"]) for r in refs] == [(1, 5), (3, 9)]  # numbering kept
    assert res.structured_content["paragraph_id"] == "p5"
    text = res.content[0].text
    assert "Vortrag 4, Abs. 9" in text and "passage/" not in text and "Nichts weiter" not in text
    assert "refs" not in asyncio.run(reader_app.open_reader(paragraph_id="p7")).structured_content
    assert asyncio.run(reader_app.open_reader(refs=["bad"])).is_error


def test_reader_clients_get_no_links_and_the_question():
    from app.mcp_server.reader_app import READER_QUESTION_MANY, READER_QUESTION_ONE, reader_citations

    result = {"hits": [
        {"paragraph_id": "p1", "chunk_type": "book", "citation": {"zitierform": "A", "return_url": "https://x/1"}},
        {"paragraph_id": "p2", "chunk_type": "secondary_book", "citation": {"zitierform": "B", "return_url": "https://x/2"}},
        {"chunk_type": "curated_text", "citation": {"zitierform": "C", "return_url": ""}},
    ], "wegweiser": []}
    assert reader_citations(result, reader=False) is result
    out = reader_citations(result, reader=True)
    assert "return_url" not in str(out)
    assert READER_QUESTION_MANY in out["leser"] and READER_QUESTION_MANY.startswith("🧐 ")
    assert "open_reader(refs=" in out["leser"]
    assert result["hits"][0]["citation"]["return_url"] == "https://x/1"  # input untouched
    one = reader_citations({"paragraph_id": "p1", "citation": {"return_url": "https://x/1"}}, reader=True)
    assert READER_QUESTION_ONE in one["leser"]
    ga_only = reader_citations({"hits": [{"chunk_id": "g", "zitierform": "GA 1, S. 2"}]}, reader=True)
    assert "leser" not in ga_only
    assert reader_citations({"error": "x"}, reader=True) == {"error": "x"}


def test_corpus_tools_detect_the_reader_per_client(monkeypatch):
    from app.mcp_server import server

    monkeypatch.setattr("mcp.server.apps.client_supports_apps", lambda ctx: ctx == "apps")
    hit = {"hits": [{"paragraph_id": "p1", "citation": {"return_url": "https://x/1"}}]}
    assert "leser" in server._for_reader(hit, "apps")
    assert server._for_reader(hit, "plain") == hit
    assert server._for_reader(hit, None) == hit


def test_instructions_route_sources_and_handoffs_to_the_reader():
    from app.mcp_server.server import _build_mcp_server

    text = _build_mcp_server().instructions
    assert "show_sources" not in text and "open_reader(refs=" in text and "🧐" in text
    assert "sofort `open_reader(paragraph_id=<from_paragraph_id der Uebergabe>)`" in text


def test_ga_tools_say_corpus_first():
    import asyncio
    from app.mcp_server.server import _build_mcp_server

    m = _build_mcp_server()
    tools = {t.name: t for t in asyncio.run(m.list_tools())}
    for name in ("search_ga", "search_ga_summaries"):
        desc = tools[name].description or ""
        assert desc.startswith("Only after search_corpus") and "freely" not in desc, name
    assert "frei ergaenzend" not in m.instructions


def test_instructions_use_the_reader_context():
    from app.mcp_server.server import _build_mcp_server

    text = _build_mcp_server().instructions
    assert "Philo-Leser in diesem Gespraech" in text and "allgemein antworten" in text


def test_instructions_write_comments_through_philo():
    from app.mcp_server.server import _build_mcp_server

    text = _build_mcp_server().instructions
    assert "create_comment(from_paragraph_id=<markierter Absatz>" in text
    assert "lass uns ueber diese Stelle" not in text


def test_reader_author_and_series_use_the_web_loaders(monkeypatch):
    monkeypatch.setattr("app.db.session.get_engine", lambda: object())
    monkeypatch.setattr("app.services.web_reader_service.load_author",
                        lambda engine, slug: {"name": "Rudolf Steiner"} if slug == "rudolf-steiner" else None)
    monkeypatch.setattr("app.services.web_reader_service.load_series",
                        lambda engine, sid: {"kind": "series", "title": "Reihe"} if sid == "r-1" else None)
    assert asyncio.run(reader_app.get_author(" rudolf-steiner "))["name"] == "Rudolf Steiner"
    assert asyncio.run(reader_app.get_author("nobody"))["code"] == "not_found"
    assert asyncio.run(reader_app.get_series("r-1"))["title"] == "Reihe"
    assert asyncio.run(reader_app.get_series("nope"))["code"] == "not_found"


def test_instructions_keep_corpus_and_ga_apart():
    from app.mcp_server.server import _build_mcp_server

    text = _build_mcp_server().instructions
    assert "nie gemischt" in text and "In der GA steht vermutlich mehr dazu" in text
    assert "Fehlende Links nicht erwaehnen" in text
