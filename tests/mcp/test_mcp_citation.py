"""Unit tests for MCP citation helpers."""
import asyncio
from unittest.mock import MagicMock

from app.mcp_server.citation import (
    fetch_citation,
    format_ga_zitierform,
    format_lecture_zitierform,
    format_zitierform,
    lecture_number_only,
    note_display_title,
    resolve_segment_slug,
    row_to_citation,
)
from app.mcp_server.tools import (
    _content_too_long,
    _validate_search_types,
    lecture_display_title,
)


def test_format_ga_zitierform_date_and_page_range():
    assert format_ga_zitierform("57", "1901-01-13", 183, 184) == (
        "GA 57, 13. Januar 1901, S. 183 - 184"
    )


def test_format_ga_zitierform_single_page():
    assert format_ga_zitierform("348", "1901-01-13", 211, 211) == (
        "GA 348, 13. Januar 1901, S. 211"
    )


def test_format_ga_zitierform_omits_missing_date_or_pages():
    assert format_ga_zitierform("4", None, 166, None) == "GA 4, S. 166"
    assert format_ga_zitierform("348", "1901-01-13", None, None) == (
        "GA 348, 13. Januar 1901"
    )
    assert format_ga_zitierform("332a", "1922-08-06", 202, 203) == (
        "GA 332a, 6. August 1922, S. 202 - 203"
    )


def test_format_lecture_zitierform_uses_real_title():
    assert format_lecture_zitierform(
        "Geisteswissenschaft, Naturwissenschaft und Technik",
        None,
        "Stuttgart",
        "17.06.1920",
        paragraph_number=4,
    ) == (
        "Geisteswissenschaft, Naturwissenschaft und Technik, "
        "Stuttgart, 17. Juni 1920, Abs. 4"
    )


def test_format_lecture_zitierform_numbered_with_reihe():
    assert lecture_number_only("Vortrag 1") == 1
    assert lecture_number_only("VORTRAG EINS") == 1
    assert lecture_number_only("Erster Vortrag") == 1
    assert lecture_number_only("18. Vortrag") == 18
    assert lecture_number_only("Achtzehnter Vortrag") == 18
    assert (
        lecture_number_only(
            "Vierter Vortrag (Geisteswissenschaftliche Ergebnisse)"
        )
        is None
    )
    assert format_lecture_zitierform(
        "Erster Vortrag",
        "Der menschliche und der kosmische Gedanke",
        "Berlin",
        "20.01.1914",
    ) == (
        "Der menschliche und der kosmische Gedanke, Vortrag 1, "
        "Berlin, 20. Januar 1914"
    )
    assert format_lecture_zitierform(
        "VORTRAG EINS",
        "Einführung in die Theosophie",
        "Stuttgart",
        "17.06.1920",
    ) == "Einführung in die Theosophie, Vortrag 1, Stuttgart, 17. Juni 1920"
    assert format_lecture_zitierform(
        "Vortrag 3",
        None,
        "Berlin",
        "11.02.1904",
    ) == "Vortrag 3, Berlin, 11. Februar 1904"


def test_row_to_citation_lecture_number_uses_reihe_and_long_date():
    cit = row_to_citation(
        {
            "source_type": "lecture",
            "source_title": "Band",
            "segment_title": "Erster Vortrag",
            "paragraph_number": 4,
            "paragraph_id": "p1",
            "lecture_ort": "Stuttgart",
            "lecture_datum": "17.06.1920",
            "lecture_vortragstitel": "Erster Vortrag",
            "lecture_reihe": "Allgemeine Menschenkunde",
        }
    )
    assert cit["zitierform"] == (
        "Allgemeine Menschenkunde, Vortrag 1, Stuttgart, 17. Juni 1920, Abs. 4"
    )
    assert "17.06.1920" not in cit["zitierform"]


def test_row_to_citation_lecture_real_title():
    cit = row_to_citation(
        {
            "source_type": "lecture",
            "source_title": "Band",
            "segment_title": "Erster Vortrag",
            "paragraph_number": 2,
            "paragraph_id": "p2",
            "lecture_ort": "Berlin",
            "lecture_datum": "19.01.1904",
            "lecture_vortragstitel": "Die Bildung der Aura II",
            "lecture_reihe": "",
        }
    )
    assert cit["zitierform"] == (
        "Die Bildung der Aura II, Berlin, 19. Januar 1904, Abs. 2"
    )


def test_format_zitierform_chapter_paragraph():
    z = format_zitierform(
        "Die Philosophie der Freiheit",
        "Das Bewusstsein des Freien Willens",
        12,
    )
    assert z == (
        "Die Philosophie der Freiheit, "
        "Das Bewusstsein des Freien Willens, Abs. 12."
    )


def test_format_zitierform_long_title_and_chapter_untruncated():
    z = format_zitierform(
        "Einleitungen zu Goethes Naturwissenschaftlichen Schriften",
        "XI VERHÄLTNIS DER GOETHESCHEN DENKWEISE ZU ANDEREN ANSICHTEN",
        8,
    )
    assert z == (
        "Einleitungen zu Goethes Naturwissenschaftlichen Schriften, "
        "XI VERHÄLTNIS DER GOETHESCHEN DENKWEISE ZU ANDEREN ANSICHTEN, Abs. 8."
    )


def test_bare_source_id_strips_suffixes():
    from app.mcp_server.tools import _bare_source_id

    assert _bare_source_id("abc:summary") == "abc"
    assert _bare_source_id("abc:quotes") == "abc"
    assert _bare_source_id("abc") == "abc"


def test_normalize_chunk_references_keeps_known_fields():
    from app.mcp_server.tools import _normalize_chunk_references

    raw = [
        {"chunk_id": "aaa", "description": "x", "relevance": 0.9, "extra": 1},
        {"description": "missing id"},
        "skip",
    ]
    out = _normalize_chunk_references(raw)
    assert out == [
        {"chunk_id": "aaa", "description": "x", "relevance": 0.9},
    ]


def test_fetch_chapter_citation_sets_return_url_on_first_paragraph(monkeypatch):
    from app.mcp_server import citation as citation_mod

    monkeypatch.setattr(citation_mod.settings, "mcp_base_url", "https://api.ragxxx.com")
    engine = MagicMock()
    conn = MagicMock()
    engine.connect.return_value.__enter__.return_value = conn

    slug_row = MagicMock()
    slug_row.mappings.return_value.first.return_value = {"segment_slug": "einleitung"}
    para_row = MagicMock()
    para_row.mappings.return_value.first.return_value = {
        "paragraph_id": "para-1",
        "source_title": "Die Philosophie der Freiheit",
        "source_type": "book",
        "segment_title": "Einleitung",
        "paragraph_number": 1,
        "lecture_ort": None,
        "lecture_datum": None,
    }
    conn.execute.side_effect = [slug_row, para_row]

    cit = citation_mod.fetch_chapter_citation(engine, "src-1", "einleitung")
    assert cit is not None
    assert cit["zitierform"] == "Die Philosophie der Freiheit, Einleitung."
    assert cit["paragraph_number"] == 0
    assert cit["paragraph_id"] == "para-1"
    assert cit["return_url"] == "https://api.ragxxx.com/passage/para-1"


def test_format_zitierform_chapter_only():
    z = format_zitierform("Die Philosophie der Freiheit", "Einleitung", None)
    assert z == "Die Philosophie der Freiheit, Einleitung."


def test_format_zitierform_lecture_strips_emdash_segment_from_band():
    z = format_zitierform(
        "Der menschliche und der kosmische Gedanke — Vierter Vortrag",
        "Vierter Vortrag",
        1,
    )
    assert z == (
        "Der menschliche und der kosmische Gedanke, Vierter Vortrag, Abs. 1."
    )


def test_format_zitierform_no_double_when_band_equals_segment():
    z = format_zitierform("Vierter Vortrag", "Vierter Vortrag", 1)
    assert z == "Vierter Vortrag, Abs. 1."


def test_note_display_title_stored():
    title, source = note_display_title("Mein Titel", "# Heading\nBody", None)
    assert title == "Mein Titel"
    assert source == "stored"


def test_note_display_title_heading():
    title, source = note_display_title(
        None,
        "# Filo × Claude\n\nErster Absatz.",
        None,
    )
    assert title == "Filo × Claude"
    assert source == "heading"


def test_note_display_title_citation_fallback():
    citation = {"zitierform": "Band, Kapitel, Absatz 1"}
    title, source = note_display_title(None, "", citation)
    assert title == "Band, Kapitel, Absatz 1"
    assert source == "citation"


def test_resolve_segment_slug_by_slug():
    engine = MagicMock()
    conn = MagicMock()
    engine.connect.return_value.__enter__.return_value = conn
    result = MagicMock()
    result.mappings.return_value.first.return_value = {
        "segment_slug": "xiii-der-wert-des-lebens-pessimismus-und-optimismus"
    }
    conn.execute.return_value = result

    slug = resolve_segment_slug(
        engine,
        "4b8e4c2a-3f1b-4d2e-9c4a-8e4f4b2c3a1d",
        "xiii-der-wert-des-lebens-pessimismus-und-optimismus",
    )
    assert slug == "xiii-der-wert-des-lebens-pessimismus-und-optimismus"
    assert conn.execute.call_count == 1


def test_resolve_segment_slug_by_index():
    engine = MagicMock()
    conn = MagicMock()
    engine.connect.return_value.__enter__.return_value = conn

    slug_miss = MagicMock()
    slug_miss.mappings.return_value.first.return_value = None
    index_hit = MagicMock()
    index_hit.mappings.return_value.first.return_value = {
        "segment_slug": "xiii-der-wert-des-lebens-pessimismus-und-optimismus"
    }
    conn.execute.side_effect = [slug_miss, index_hit]

    slug = resolve_segment_slug(
        engine,
        "4b8e4c2a-3f1b-4d2e-9c4a-8e4f4b2c3a1d",
        "15",
    )
    assert slug == "xiii-der-wert-des-lebens-pessimismus-und-optimismus"
    assert conn.execute.call_count == 2


def test_validate_search_types_rejects_unknown():
    err = _validate_search_types(["unbekannt"])
    assert err is not None
    assert err["code"] == "invalid_types"


def test_validate_search_types_allows_known():
    assert _validate_search_types(["text", "chapter_summary", "curated_text"]) is None


def test_content_too_long_limit():
    assert _content_too_long("ok") is None
    err = _content_too_long("x" * (1_048_576 + 1))
    assert err is not None
    assert err["code"] == "content_too_long"


def test_fetch_citation_compares_paragraph_id_as_text():
    engine = MagicMock()
    conn = MagicMock()
    engine.connect.return_value.__enter__.return_value = conn
    result = MagicMock()
    result.mappings.return_value.first.return_value = None
    conn.execute.return_value = result

    assert fetch_citation(engine, "4716e5de-80df-45a3-b906-a5d829ef65b6") is None
    sql = str(conn.execute.call_args.args[0])
    assert "p.id::text = :pid" in sql
    assert "CAST(:pid AS uuid)" not in sql


def test_lecture_display_title_prefers_stored():
    assert (
        lecture_display_title(
            "Der menschliche und der kosmische Gedanke — Erster Vortrag",
            "Erster Vortrag",
            None,
            "Berlin",
            "20.01.1914",
            "Der menschliche und der kosmische Gedanke",
            "19140120b",
        )
        == "Der menschliche und der kosmische Gedanke — Erster Vortrag"
    )


def test_lecture_display_title_anlass_when_empty():
    title = lecture_display_title(
        None,
        "",
        "Mitgliederversammlung",
        "Dornach",
        "10.10.1920",
        None,
        "19201010a",
    )
    assert title == "Mitgliederversammlung (Dornach, 10.10.1920)"
    assert "GA" not in title


def test_lecture_display_title_never_embeds_ga():
    title = lecture_display_title(
        None,
        "Erster Vortrag",
        None,
        "Berlin",
        "20.01.1914",
        None,
        "19140120b",
    )
    assert title == "Erster Vortrag"
    assert "GA" not in title


def test_get_lecture_info_requires_source_id():
    from app.mcp_server.tools import get_lecture_info

    err = asyncio.run(get_lecture_info("  "))
    assert err["code"] == "empty_source_id"


def test_list_lectures_requires_ga():
    from app.mcp_server.tools import list_lectures

    err = asyncio.run(list_lectures(""))
    assert err["code"] == "empty_ga"


def test_find_lectures_requires_a_field():
    from app.mcp_server.tools import find_lectures

    err = asyncio.run(find_lectures())
    assert err["code"] == "empty_find_lectures"


def test_find_lectures_rejects_bad_datum():
    from app.mcp_server.tools import find_lectures

    err = asyncio.run(find_lectures(datum="irgendwann"))
    assert err["code"] == "invalid_datum"


def test_parse_lecture_datum_formats():
    from app.mcp_server.tools import _parse_lecture_datum

    assert _parse_lecture_datum("10.01.1920") == ("1920-01-10", None)
    assert _parse_lecture_datum("1920-01-10") == ("1920-01-10", None)
    assert _parse_lecture_datum("10. Januar 1920") == ("1920-01-10", None)
    assert _parse_lecture_datum("19200110") == ("1920-01-10", "19200110")
    assert _parse_lecture_datum("19200110b") == ("1920-01-10", "19200110b")


def test_get_lecture_originals_requires_source_id():
    from app.mcp_server.tools import get_lecture_originals

    err = asyncio.run(get_lecture_originals(""))
    assert err["code"] == "empty_source_id"


def test_get_lecture_originals_builds_urls_from_keys(monkeypatch):
    from app.mcp_server import tools as tools_mod

    class _FakeResult:
        def mappings(self):
            return self

        def first(self):
            return {
                "lecture_id": "19220802",
                "source_id": "uuid-1",
                "manuscripts": ["19220802_scan.pdf"],
                "drawings": ["19220802_tafel_01.jpg"],
            }

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, *_args, **_kwargs):
            return _FakeResult()

    class _FakeEngine:
        def connect(self):
            return _FakeConn()

    monkeypatch.setattr(tools_mod, "get_engine", lambda: _FakeEngine())
    out = asyncio.run(tools_mod.get_lecture_originals("19220802"))
    assert out["lecture_id"] == "19220802"
    assert out["manuscripts"][0]["url"].endswith("/originals/19220802_scan.pdf")
    assert out["drawings"][0]["thumb_url"].endswith(
        "/drawings/thumbs/19220802_tafel_01.jpg"
    )
    assert "shop" not in {m.get("kind") for m in out["manuscripts"] + out["drawings"]}


def test_resolve_chunk_types_ignores_unknown():
    from app.services.app_search_service import _resolve_chunk_types

    types = _resolve_chunk_types(["bogus_type", "chapter_summary"])
    assert types == ["chapter_summary"]
    assert "bogus_type" not in types


def test_resolve_chunk_types_ga():
    from app.services.app_search_service import _resolve_chunk_types

    assert _resolve_chunk_types(["ga"]) == ["ga_text"]
    assert _resolve_chunk_types(["text", "ga"]) == ["book", "secondary_book", "ga_text"]
