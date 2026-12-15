"""Unit tests for bulk chapter grouping and prev/next navigation."""

from app.reader.load import chapters_from_paragraph_rows


def _para(
    *,
    sid: str,
    slug: str,
    title: str,
    index: int,
    number: int,
    pid: str | None = None,
) -> dict:
    return {
        "id": pid or f"{sid}-{slug}-{number}",
        "source_id": sid,
        "segment_slug": slug,
        "segment_title": title,
        "segment_index": index,
        "paragraph_number": number,
        "text_raw": f"text {number}",
        "annotations": None,
        "source_title": "Book",
        "source_author": "Author",
        "source_type": "book",
        "lecture_id": None,
        "lecture_ga": None,
        "lecture_ort": None,
        "lecture_datum": None,
        "lecture_title": None,
        "lecture_reihe": None,
    }


def test_chapters_from_paragraph_rows_groups_and_nav():
    rows = [
        _para(sid="src-a", slug="ch-1", title="One", index=1, number=1),
        _para(sid="src-a", slug="ch-1", title="One", index=1, number=2),
        _para(sid="src-a", slug="ch-2", title="Two", index=2, number=1),
        _para(sid="src-a", slug="ch-3", title="Three", index=3, number=1),
        _para(sid="src-b", slug="only", title="Only", index=1, number=1),
    ]

    chapters = chapters_from_paragraph_rows(rows)

    assert len(chapters) == 4
    a1, a2, a3, b1 = chapters

    assert a1["source_id"] == "src-a"
    assert a1["segment_slug"] == "ch-1"
    assert len(a1["paragraphs"]) == 2
    assert a1["prev"] is None
    assert a1["next"]["segment_slug"] == "ch-2"
    assert a1["next"]["first_paragraph_id"] == "src-a-ch-2-1"

    assert a2["segment_slug"] == "ch-2"
    assert a2["prev"]["segment_slug"] == "ch-1"
    assert a2["next"]["segment_slug"] == "ch-3"

    assert a3["segment_slug"] == "ch-3"
    assert a3["prev"]["segment_slug"] == "ch-2"
    assert a3["next"] is None

    assert b1["source_id"] == "src-b"
    assert b1["prev"] is None
    assert b1["next"] is None


def test_chapters_skip_blank_slug_and_sort_by_segment_index():
    rows = [
        _para(sid="src", slug="later", title="Later", index=10, number=1),
        _para(sid="src", slug="", title="NoSlug", index=1, number=1),
        _para(sid="src", slug="earlier", title="Earlier", index=2, number=1),
    ]

    chapters = chapters_from_paragraph_rows(rows)

    assert [c["segment_slug"] for c in chapters] == ["earlier", "later"]
    assert chapters[0]["next"]["segment_slug"] == "later"
    assert chapters[1]["prev"]["segment_slug"] == "earlier"
