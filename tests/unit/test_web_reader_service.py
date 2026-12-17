"""Web reader read model: slugs, dates, corpus grouping, series navigation (no DB)."""
from __future__ import annotations

from datetime import date

from fastapi.testclient import TestClient

from app.api import web_api
from app.services import comments_repository as repo
from app.services import web_reader_service as svc


def _lecture(sid: str, d: date | None, reihe: str | None, title: str, author: str = "Rudolf Steiner") -> dict:
    return {
        "source_id": sid, "segment_index": 0, "segment_slug": "vortrag", "segment_title": title,
        "first_paragraph_id": f"p-{sid}", "source_title": f"Band — {title}", "source_author": author,
        "source_year": None, "source_ga": "340", "is_primary": False, "sort_order": None,
        "source_type": "lecture", "lecture_ort": "Dornach", "lecture_date": d,
        "lecture_title": title, "lecture_reihe": reihe, "lecture_ga": "340",
    }


def _chapter(sid: str, idx: int, title: str, book: str, author: str, sort: int | None = 1) -> dict:
    return {
        "source_id": sid, "segment_index": idx, "segment_slug": f"k{idx}", "segment_title": title,
        "first_paragraph_id": f"p-{sid}-{idx}", "source_title": book, "source_author": author,
        "source_year": 1918, "source_ga": None, "is_primary": True, "sort_order": sort,
        "source_type": "book", "lecture_ort": None, "lecture_date": None,
        "lecture_title": None, "lecture_reihe": None, "lecture_ga": None,
    }


ROWS = [
    _chapter("b1", 1, "Zweites", "Die Philosophie der Freiheit", "Rudolf Steiner"),
    _chapter("b1", 0, "Erstes", "Die Philosophie der Freiheit", "Rudolf Steiner"),
    _lecture("l2", date(1922, 7, 25), "Nationalökonomischer Kursus", "Vortrag 2"),
    _lecture("l1", date(1922, 7, 24), "Nationalökonomischer Kursus", "Vortrag 1"),
    _lecture("l3", date(1922, 7, 26), "Nationalökonomischer Kursus", "Vortrag 3"),
    _lecture("s1", date(1916, 12, 21), None, "Über den Herthadienst"),
    _chapter("c1", 0, "Intro", "Code Version 2.0", "Lawrence Lessig", sort=None),
]


def test_slugify_keeps_umlauts_and_maps_underscores():
    assert svc.slugify("Rudolf_Steiner") == "rudolf-steiner"
    assert svc.slugify("Rudolf Steiner") == "rudolf-steiner"
    assert svc.slugify("Nationalökonomischer Kursus") == "nationalökonomischer-kursus"
    assert svc.slugify("Eric S Raymond") == "eric-s-raymond"


def test_german_date():
    assert svc.german_date(date(1922, 8, 4)) == "4. August 1922"
    assert svc.german_date(date(1920, 3, 1)) == "1. März 1920"
    assert svc.german_date(None) is None


def test_index_groups_works_series_and_single_lectures():
    index = svc._build_index([dict(r) for r in ROWS])
    steiner = index["rudolf-steiner"]
    assert [w["title"] for w in steiner["works"]] == ["Die Philosophie der Freiheit"]
    assert [c["title"] for c in steiner["works"][0]["chapters"]] == ["Erstes", "Zweites"]
    (series,) = steiner["series"]
    assert series["id"] == "nationalökonomischer-kursus"
    assert [e["title"] for e in series["lectures"]] == ["Vortrag 1", "Vortrag 2", "Vortrag 3"]
    assert (series["year_from"], series["year_to"], series["places"]) == (1922, 1922, ["Dornach"])
    assert [e["title"] for e in steiner["single_lectures"]] == ["Über den Herthadienst"]
    assert steiner["single_lectures"][0]["date_display"] == "21. Dezember 1916"
    assert "lawrence-lessig" in index


def test_corpus_puts_the_largest_author_first():
    svc._cache.update({"rows": [dict(r) for r in ROWS], "at": 1e18})
    try:
        corpus = svc.load_corpus(engine=None)  # type: ignore[arg-type]
    finally:
        svc.clear_catalog_cache()
    assert [a["name"] for a in corpus["primary"]] == ["Rudolf Steiner"]
    assert [a["name"] for a in corpus["secondary"]] == ["Lawrence Lessig"]
    assert corpus["primary"][0]["n_lectures"] == 4


def test_lecture_navigation_follows_the_series_by_date():
    rows = [dict(r) for r in ROWS]
    current = next(r for r in rows if r["source_id"] == "l2")
    prev_nav, next_nav = svc._neighbors(rows, current)
    assert prev_nav["source_id"] == "l1" and prev_nav["title"] == "Vortrag 1 (24. Juli 1922)"
    assert next_nav["source_id"] == "l3"
    single = next(r for r in rows if r["source_id"] == "s1")
    assert svc._neighbors(rows, single) == (None, None)


def test_book_navigation_follows_chapters():
    rows = [dict(r) for r in ROWS]
    first = next(r for r in rows if r["source_id"] == "b1" and r["segment_index"] == 0)
    prev_nav, next_nav = svc._neighbors(rows, first)
    assert prev_nav is None and next_nav["title"] == "Zweites"


def test_fail_maps_codes_to_http_status():
    assert web_api._fail(repo.CommentError("paragraph_not_found", "x")).status_code == 404
    assert web_api._fail({"code": "conflict", "error": "conflict", "current_version": 3}).status_code == 409
    exc = web_api._fail(repo.CommentError("invalid_range", "x"))
    assert exc.status_code == 422 and exc.detail["code"] == "invalid_range"


def test_signed_in_routes_need_a_token():
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(web_api.router)
    client = TestClient(app)
    assert client.get("/web/comments").status_code == 401
    assert client.post("/web/handoffs", json={}).status_code == 401
    assert client.get("/web/chapter?paragraph_id=abc").status_code == 404


def test_passage_link_redirects_to_the_web_app(monkeypatch):
    from fastapi import FastAPI

    from app.api import deep_links
    from app.config import settings

    monkeypatch.setattr(settings, "web_app_base_url", "http://localhost:5173/")
    app = FastAPI()
    app.include_router(deep_links.router)
    res = TestClient(app).get("/passage/004ceb5f-20dd-4291-95f5-0ca1a07d3abc", follow_redirects=False)
    assert res.status_code == 302
    assert res.headers["location"] == "http://localhost:5173/p/004ceb5f-20dd-4291-95f5-0ca1a07d3abc"


def test_account_hint_is_short_stable_and_case_insensitive():
    from app.mcp_server.citation import account_hint

    h = account_hint("288A9BE5-F0FA-4483-AA76-2F7550EFA1F8")
    assert h == account_hint("288a9be5-f0fa-4483-aa76-2f7550efa1f8") and len(h) == 10
    assert account_hint("383260ba-8f7a-4428-b4f8-e2eafef7a216") != h
    assert account_hint(None) == ""


def test_passage_return_url_carries_the_account_hint(monkeypatch):
    from app.config import settings
    from app.mcp_server.citation import account_hint, passage_return_url

    monkeypatch.setattr(settings, "mcp_base_url", "https://api.example")
    uid = "288a9be5-f0fa-4483-aa76-2f7550efa1f8"
    assert passage_return_url("p1", uid) == f"https://api.example/passage/p1?a={account_hint(uid)}"
    assert passage_return_url("p1") == "https://api.example/passage/p1"  # no MCP user: no hint


def test_passage_redirect_passes_the_account_hint_on(monkeypatch):
    from fastapi import FastAPI

    from app.api import deep_links
    from app.config import settings

    monkeypatch.setattr(settings, "web_app_base_url", "http://localhost:5173")
    app = FastAPI()
    app.include_router(deep_links.router)
    res = TestClient(app).get("/passage/p1?a=ab12cd34ef", follow_redirects=False)
    assert res.headers["location"] == "http://localhost:5173/p/p1?a=ab12cd34ef"
