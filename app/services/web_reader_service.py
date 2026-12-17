"""Read model for the public web pages: chapter/lecture text, corpus, author and series pages.

Only works and lectures that have readable paragraphs (rag_paragraphs) appear.
The segment catalog (one row per readable chapter or lecture) is small and cached
in-process; chapter text is read per request.
"""
from __future__ import annotations

import re
import threading
import time
from collections import defaultdict
from datetime import date
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.reader.html import _header_parts, annotate_text_html
from app.reader.load import _PARA_SELECT

CATALOG_TTL_SECONDS = 300

_MONTHS = (
    "Januar", "Februar", "März", "April", "Mai", "Juni",
    "Juli", "August", "September", "Oktober", "November", "Dezember",
)

_SLUG_RE = re.compile(r"[^\w]+", re.UNICODE)


def slugify(name: str | None) -> str:
    """`Rudolf_Steiner` / `Rudolf Steiner` -> `rudolf-steiner`. Umlauts stay (plan §2f)."""
    return _SLUG_RE.sub("-", (name or "").replace("_", " ").strip().lower()).strip("-")


def german_date(value: date | None) -> str | None:
    if value is None:
        return None
    return f"{value.day}. {_MONTHS[value.month - 1]} {value.year}"


# ---------------------------------------------------------------------------
# Segment catalog (cached)
# ---------------------------------------------------------------------------

_CATALOG_SQL = """
    SELECT DISTINCT ON (p.source_id, p.segment_index)
        p.source_id,
        p.segment_index,
        p.segment_slug,
        p.segment_title,
        p.id::text AS first_paragraph_id,
        s.title AS source_title,
        s.author AS source_author,
        s.year AS source_year,
        s.ga AS source_ga,
        COALESCE(s.is_primary, false) AS is_primary,
        s.sort_order,
        COALESCE(s.source_type, 'book') AS source_type,
        lc.ort AS lecture_ort,
        lc.lecture_date,
        lc.vortragstitel AS lecture_title,
        lc.reihe AS lecture_reihe,
        COALESCE(lc.ga, s.ga) AS lecture_ga
    FROM rag_paragraphs p
    JOIN rag_sources s ON s.id = NULLIF(BTRIM(p.source_id), '')::uuid
    LEFT JOIN rag_lecture_catalog lc ON lc.uuid = s.id
    WHERE p.deprecated_at IS NULL AND p.segment_index IS NOT NULL
    ORDER BY p.source_id, p.segment_index, p.paragraph_number ASC NULLS LAST, p.id
"""

_cache_lock = threading.Lock()
_cache: dict[str, Any] = {"at": 0.0, "rows": None}


def _catalog_rows(engine: Engine) -> list[dict[str, Any]]:
    now = time.monotonic()
    with _cache_lock:
        rows = _cache["rows"]
        if rows is not None and now - _cache["at"] < CATALOG_TTL_SECONDS:
            return rows
    with engine.connect() as conn:
        fresh = [dict(r) for r in conn.execute(text(_CATALOG_SQL)).mappings().all()]
    with _cache_lock:
        _cache["rows"] = fresh
        _cache["at"] = now
    return fresh


def clear_catalog_cache() -> None:
    with _cache_lock:
        _cache["rows"] = None
        _cache["at"] = 0.0


def _lecture_entry(row: dict[str, Any]) -> dict[str, Any]:
    d = row.get("lecture_date")
    return {
        "source_id": row["source_id"],
        "segment_index": row["segment_index"],
        "first_paragraph_id": row["first_paragraph_id"],
        "title": row.get("lecture_title") or row.get("segment_title") or row.get("source_title"),
        "date": d.isoformat() if d else None,
        "date_display": german_date(d),
        "place": row.get("lecture_ort"),
        "ga": row.get("lecture_ga"),
    }


def _chapter_entry(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "segment_index": row["segment_index"],
        "segment_slug": row.get("segment_slug"),
        "title": row.get("segment_title") or row.get("source_title"),
        "first_paragraph_id": row["first_paragraph_id"],
    }


def _lecture_sort_key(entry: dict[str, Any]) -> tuple[str, str]:
    return (entry.get("date") or "9999", entry["source_id"])


def _years(entries: list[dict[str, Any]]) -> tuple[int | None, int | None]:
    years = [int(e["date"][:4]) for e in entries if e.get("date")]
    return (min(years), max(years)) if years else (None, None)


def _build_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """author slug -> {name, works, series, single_lectures}."""
    authors: dict[str, dict[str, Any]] = {}
    works: dict[str, dict[str, Any]] = {}
    series: dict[tuple[str, str], dict[str, Any]] = {}

    for row in rows:
        name = (row.get("source_author") or "").strip() or "Unbekannt"
        slug = slugify(name)
        author = authors.setdefault(
            slug, {"slug": slug, "name": name, "works": [], "series": [], "single_lectures": []}
        )
        if row["source_type"] == "lecture":
            entry = _lecture_entry(row)
            reihe = (row.get("lecture_reihe") or "").strip()
            if reihe:
                key = (slug, slugify(reihe))
                s = series.get(key)
                if s is None:
                    s = {"id": key[1], "title": reihe, "lectures": []}
                    series[key] = s
                    author["series"].append(s)
                s["lectures"].append(entry)
            else:
                author["single_lectures"].append(entry)
        else:
            w = works.get(row["source_id"])
            if w is None:
                w = {
                    "id": row["source_id"],
                    "source_id": row["source_id"],
                    "title": row.get("source_title"),
                    "year": row.get("source_year"),
                    "ga": row.get("source_ga"),
                    "is_primary": bool(row.get("is_primary")),
                    "sort_order": row.get("sort_order"),
                    "chapters": [],
                }
                works[row["source_id"]] = w
                author["works"].append(w)
            w["chapters"].append(_chapter_entry(row))

    for author in authors.values():
        author["works"].sort(
            key=lambda w: (w["sort_order"] is None, w["sort_order"] or 0, (w["title"] or "").lower())
        )
        for w in author["works"]:
            w["chapters"].sort(key=lambda c: c["segment_index"])
        for s in author["series"]:
            s["lectures"].sort(key=_lecture_sort_key)
            s["year_from"], s["year_to"] = _years(s["lectures"])
            s["places"] = sorted({e["place"] for e in s["lectures"] if e.get("place")})
        author["series"].sort(key=lambda s: (s["lectures"][0].get("date") or "9999", s["title"]))
        author["single_lectures"].sort(key=_lecture_sort_key)
    return authors


def _summary(author: dict[str, Any]) -> dict[str, Any]:
    n_lectures = sum(len(s["lectures"]) for s in author["series"]) + len(author["single_lectures"])
    return {
        "slug": author["slug"],
        "name": author["name"],
        "works": [
            {k: w[k] for k in ("id", "source_id", "title", "year", "ga")} | {"n_chapters": len(w["chapters"])}
            for w in author["works"]
        ],
        "series": [
            {
                "id": s["id"],
                "title": s["title"],
                "year_from": s["year_from"],
                "year_to": s["year_to"],
                "n_lectures": len(s["lectures"]),
            }
            for s in author["series"]
        ],
        "n_single_lectures": len(author["single_lectures"]),
        "n_lectures": n_lectures,
    }


def _ordered_authors(index: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The author with the most readable items first (Rudolf Steiner), then by name."""

    def size(a: dict[str, Any]) -> int:
        return len(a["works"]) + sum(len(s["lectures"]) for s in a["series"]) + len(a["single_lectures"])

    return sorted(index.values(), key=lambda a: (-size(a), a["name"].lower()))


def load_corpus(engine: Engine) -> dict[str, Any]:
    ordered = _ordered_authors(_build_index(_catalog_rows(engine)))
    if not ordered:
        return {"primary": [], "secondary": []}
    return {
        "primary": [_summary(ordered[0])],
        "secondary": [_summary(a) for a in ordered[1:]],
    }


def load_author(engine: Engine, slug: str) -> dict[str, Any] | None:
    author = _build_index(_catalog_rows(engine)).get(slugify(slug))
    if author is None:
        return None
    return {
        "slug": author["slug"],
        "name": author["name"],
        "works": [{k: v for k, v in w.items() if k != "sort_order"} for w in author["works"]],
        "series": author["series"],
        "single_lectures": author["single_lectures"],
    }


def load_series(engine: Engine, series_id: str) -> dict[str, Any] | None:
    """A lecture series (by slug of `rag_lecture_catalog.reihe`) or a book (by source_id)."""
    sid = (series_id or "").strip()
    index = _build_index(_catalog_rows(engine))
    for author in index.values():
        for w in author["works"]:
            if w["source_id"] == sid:
                return {
                    "kind": "book",
                    "id": sid,
                    "title": w["title"],
                    "year": w["year"],
                    "ga": w["ga"],
                    "author": {"slug": author["slug"], "name": author["name"]},
                    "chapters": w["chapters"],
                }
    wanted = slugify(sid)
    for author in index.values():
        for s in author["series"]:
            if s["id"] == wanted:
                return {
                    "kind": "series",
                    "id": s["id"],
                    "title": s["title"],
                    "year_from": s["year_from"],
                    "year_to": s["year_to"],
                    "places": s["places"],
                    "author": {"slug": author["slug"], "name": author["name"]},
                    "lectures": s["lectures"],
                }
    return None


# ---------------------------------------------------------------------------
# Chapter / lecture text
# ---------------------------------------------------------------------------


def _locate(engine: Engine, *, source_id: str | None, segment: str | None, paragraph_id: str | None) -> tuple[str, int] | None:
    with engine.connect() as conn:
        if paragraph_id:
            row = conn.execute(
                text(
                    "SELECT source_id, segment_index FROM rag_paragraphs "
                    "WHERE id::text = :pid AND deprecated_at IS NULL"
                ),
                {"pid": paragraph_id.strip()},
            ).first()
            return (str(row[0]), int(row[1])) if row and row[1] is not None else None
        sid = (source_id or "").strip()
        raw = (segment or "").strip()
        if not sid:
            return None
        if not raw:
            row = conn.execute(
                text(
                    "SELECT MIN(segment_index) FROM rag_paragraphs WHERE source_id = :sid AND deprecated_at IS NULL"
                ),
                {"sid": sid},
            ).first()
            return (sid, int(row[0])) if row and row[0] is not None else None
        row = conn.execute(
            text(
                "SELECT segment_index FROM rag_paragraphs WHERE source_id = :sid AND segment_slug = :slug "
                "AND deprecated_at IS NULL LIMIT 1"
            ),
            {"sid": sid, "slug": raw},
        ).first()
        if row is None and raw.lstrip("-").isdigit():
            row = conn.execute(
                text(
                    "SELECT segment_index FROM rag_paragraphs WHERE source_id = :sid AND segment_index = :idx "
                    "AND deprecated_at IS NULL LIMIT 1"
                ),
                {"sid": sid, "idx": int(raw)},
            ).first()
        return (sid, int(row[0])) if row is not None and row[0] is not None else None


def _nav_entry(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    if row["source_type"] == "lecture":
        e = _lecture_entry(row)
        title = e["title"]
        if e.get("date_display"):
            title = f"{title} ({e['date_display']})" if title else e["date_display"]
        return {"source_id": e["source_id"], "segment_index": e["segment_index"],
                "first_paragraph_id": e["first_paragraph_id"], "title": title}
    return {"source_id": row["source_id"], "segment_index": row["segment_index"],
            "first_paragraph_id": row["first_paragraph_id"], "title": row.get("segment_title")}


def _neighbors(rows: list[dict[str, Any]], current: dict[str, Any]) -> tuple[dict | None, dict | None]:
    """Books: previous/next chapter. Lectures in a series: previous/next lecture of the series."""
    if current["source_type"] == "lecture":
        reihe = (current.get("lecture_reihe") or "").strip()
        if not reihe:
            return None, None
        same = [r for r in rows if r["source_type"] == "lecture" and (r.get("lecture_reihe") or "").strip() == reihe
                and (r.get("source_author") or "") == (current.get("source_author") or "")]
        same.sort(key=lambda r: (r["lecture_date"].isoformat() if r.get("lecture_date") else "9999", r["source_id"]))
    else:
        same = sorted((r for r in rows if r["source_id"] == current["source_id"]), key=lambda r: r["segment_index"])
    keys = [(r["source_id"], r["segment_index"]) for r in same]
    try:
        i = keys.index((current["source_id"], current["segment_index"]))
    except ValueError:
        return None, None
    prev_row = same[i - 1] if i > 0 else None
    next_row = same[i + 1] if i < len(same) - 1 else None
    return _nav_entry(prev_row), _nav_entry(next_row)


def load_chapter(
    engine: Engine,
    *,
    source_id: str | None = None,
    segment: str | None = None,
    paragraph_id: str | None = None,
) -> dict[str, Any] | None:
    loc = _locate(engine, source_id=source_id, segment=segment, paragraph_id=paragraph_id)
    if loc is None:
        return None
    sid, seg = loc
    with engine.connect() as conn:
        paras = [
            dict(r)
            for r in conn.execute(
                text(
                    _PARA_SELECT
                    + " AND p.source_id = :sid AND p.segment_index = :seg"
                    + " ORDER BY p.paragraph_number ASC NULLS LAST, p.id"
                ),
                {"sid": sid, "seg": seg},
            ).mappings().all()
        ]
    if not paras:
        return None
    first = paras[0]
    rows = _catalog_rows(engine)
    current = next((r for r in rows if r["source_id"] == sid and r["segment_index"] == seg), None)
    prev_nav, next_nav = _neighbors(rows, current) if current else (None, None)

    source_type = str(first.get("source_type") or "book")
    author = (first.get("source_author") or "").strip()
    lecture_date = current.get("lecture_date") if current else None
    datum = german_date(lecture_date) or (first.get("lecture_datum") or "")
    leading, tail, secondary = _header_parts(
        source_type=source_type,
        author=author,
        source_title=first.get("source_title") or "",
        segment=first.get("segment_title") or "",
        lecture_ort=first.get("lecture_ort") or "",
        lecture_datum=datum,
        lecture_title=first.get("lecture_title") or "",
        lecture_reihe=first.get("lecture_reihe") or "",
    )
    second_line = None
    if secondary:
        label, title = secondary
        target = slugify(title) if label == "Reihe" else sid
        second_line = {"label": label, "title": title, "series_id": target}

    return {
        "source_id": sid,
        "segment_index": seg,
        "segment_slug": first.get("segment_slug"),
        "segment_title": first.get("segment_title"),
        "source_type": source_type,
        "source_title": first.get("source_title"),
        "author": {"name": author, "slug": slugify(author)} if author else None,
        "lecture": (
            {
                "title": first.get("lecture_title"),
                "place": first.get("lecture_ort"),
                "date": lecture_date.isoformat() if lecture_date else None,
                "date_display": datum or None,
                "series": first.get("lecture_reihe"),
                "ga": first.get("lecture_ga"),
            }
            if source_type == "lecture"
            else None
        ),
        "header": {"leading": leading, "tail": tail, "second_line": second_line},
        "prev": prev_nav,
        "next": next_nav,
        "paragraphs": [
            {
                "id": p["id"],
                "number": p.get("paragraph_number"),
                "html": annotate_text_html(p.get("text_raw") or "", p.get("annotations")),
            }
            for p in paras
        ],
    }
