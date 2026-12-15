"""Load a full chapter/lecture around a paragraph for the corpus reader."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine


_PARA_SELECT = """
    SELECT
        p.id::text AS id,
        p.source_id,
        p.segment_slug,
        p.segment_title,
        p.segment_index,
        p.paragraph_number,
        p.text_raw,
        p.annotations,
        s.title AS source_title,
        s.author AS source_author,
        COALESCE(s.source_type, 'book') AS source_type,
        lc.id AS lecture_id,
        COALESCE(lc.ga, s.ga) AS lecture_ga,
        lc.ort AS lecture_ort,
        lc.datum AS lecture_datum,
        lc.vortragstitel AS lecture_title,
        lc.reihe AS lecture_reihe
    FROM rag_paragraphs p
    LEFT JOIN rag_sources s ON s.id = NULLIF(BTRIM(p.source_id), '')::uuid
    LEFT JOIN rag_lecture_catalog lc ON lc.uuid = NULLIF(BTRIM(p.source_id), '')::uuid
    WHERE p.deprecated_at IS NULL
"""


def _segment_nav_row(paragraphs: list[dict[str, Any]]) -> dict[str, Any]:
    first = paragraphs[0]
    return {
        "segment_slug": first.get("segment_slug"),
        "segment_title": first.get("segment_title"),
        "segment_index": first.get("segment_index"),
        "first_paragraph_id": str(first.get("id") or ""),
    }


def _chapter_from_group(
    paragraphs: list[dict[str, Any]],
    siblings: list[dict[str, Any]],
) -> dict[str, Any]:
    focus = paragraphs[0]
    sid = str(focus["source_id"])
    slug = str(focus.get("segment_slug") or "")
    idx = next(
        (i for i, s in enumerate(siblings) if str(s.get("segment_slug")) == slug),
        None,
    )
    prev_nav = siblings[idx - 1] if idx is not None and idx > 0 else None
    next_nav = siblings[idx + 1] if idx is not None and idx < len(siblings) - 1 else None
    return {
        "focus": dict(focus),
        "paragraphs": paragraphs,
        "source_id": sid,
        "segment_slug": slug,
        "source_title": focus.get("source_title") or "",
        "source_author": focus.get("source_author") or "",
        "source_type": focus.get("source_type") or "book",
        "lecture_id": str(focus.get("lecture_id") or "").strip(),
        "lecture_ga": str(focus.get("lecture_ga") or "").strip(),
        "lecture_ort": focus.get("lecture_ort") or "",
        "lecture_datum": focus.get("lecture_datum") or "",
        "lecture_title": focus.get("lecture_title") or "",
        "lecture_reihe": focus.get("lecture_reihe") or "",
        "segment_title": focus.get("segment_title") or "",
        "prev": prev_nav,
        "next": next_nav,
    }


def chapters_from_paragraph_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group paragraph rows into export chapters with prev/next navigation.

    Rows must already be ordered by source_id, segment_index, paragraph_number.
    Segments without a slug are skipped.
    """
    by_source: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    current_key: tuple[str, str] | None = None
    current_paras: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal current_key, current_paras
        if current_key is None or not current_paras:
            current_key = None
            current_paras = []
            return
        sid, slug = current_key
        by_source[sid].append((slug, current_paras))
        current_key = None
        current_paras = []

    for raw in rows:
        row = dict(raw)
        sid = str(row.get("source_id") or "")
        slug = str(row.get("segment_slug") or "").strip()
        if not sid or not slug:
            continue
        key = (sid, slug)
        if current_key != key:
            flush()
            current_key = key
            current_paras = [row]
        else:
            current_paras.append(row)
    flush()

    chapters: list[dict[str, Any]] = []
    for sid, groups in by_source.items():
        # Stable chapter order by segment_index then slug
        groups_sorted = sorted(
            groups,
            key=lambda g: (
                g[1][0].get("segment_index") is None,
                g[1][0].get("segment_index") or 0,
                g[0],
            ),
        )
        siblings = [_segment_nav_row(paras) for _slug, paras in groups_sorted]
        for _slug, paras in groups_sorted:
            chapters.append(_chapter_from_group(paras, siblings))
    return chapters


def load_chapter_for_paragraph(
    engine: Engine,
    paragraph_id: str,
) -> dict[str, Any] | None:
    pid = (paragraph_id or "").strip()
    if not pid:
        return None
    with engine.connect() as conn:
        focus = conn.execute(
            text(_PARA_SELECT + " AND p.id::text = :pid"),
            {"pid": pid},
        ).mappings().first()
        if not focus:
            return None
        sid = str(focus["source_id"])
        slug = str(focus["segment_slug"] or "")
        rows = conn.execute(
            text(
                _PARA_SELECT
                + """
                  AND p.source_id = :sid
                  AND p.segment_slug = :slug
                ORDER BY p.paragraph_number ASC NULLS LAST, p.id
                """
            ),
            {"sid": sid, "slug": slug},
        ).mappings().all()
        siblings = conn.execute(
            text(
                """
                SELECT DISTINCT ON (segment_slug)
                    segment_slug,
                    segment_title,
                    segment_index,
                    id::text AS first_paragraph_id
                FROM rag_paragraphs
                WHERE source_id = :sid
                  AND deprecated_at IS NULL
                ORDER BY segment_slug, paragraph_number ASC NULLS LAST, id
                """
            ),
            {"sid": sid},
        ).mappings().all()

    paragraphs = [dict(r) for r in rows]
    sibs = sorted(
        [dict(r) for r in siblings],
        key=lambda s: (s.get("segment_index") is None, s.get("segment_index") or 0),
    )
    return _chapter_from_group(paragraphs, sibs)


def load_chapters_for_export(engine: Engine) -> list[dict[str, Any]]:
    """Load every active chapter/lecture in one query for site export."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                _PARA_SELECT
                + """
                  AND p.segment_slug IS NOT NULL
                ORDER BY
                    p.source_id,
                    p.segment_index ASC NULLS LAST,
                    p.segment_slug,
                    p.paragraph_number ASC NULLS LAST,
                    p.id
                """
            )
        ).mappings().all()
    return chapters_from_paragraph_rows([dict(r) for r in rows])


def list_segments(engine: Engine) -> list[dict[str, Any]]:
    """All active (source_id, segment_slug) pairs for export."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT DISTINCT ON (p.source_id, p.segment_slug)
                    p.source_id,
                    p.segment_slug,
                    p.segment_title,
                    p.segment_index,
                    s.title AS source_title,
                    s.author AS source_author,
                    p.id::text AS first_paragraph_id
                FROM rag_paragraphs p
                LEFT JOIN rag_sources s ON s.id = NULLIF(BTRIM(p.source_id), '')::uuid
                WHERE p.deprecated_at IS NULL
                  AND p.segment_slug IS NOT NULL
                ORDER BY p.source_id, p.segment_slug, p.paragraph_number ASC NULLS LAST, p.id
                """
            )
        ).mappings().all()
    return [dict(r) for r in rows]
