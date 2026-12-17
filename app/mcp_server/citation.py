"""Build uniform citation (Beleg) objects for MCP tool responses."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.config import settings

_CITationRow = dict[str, Any]

_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
_FIRST_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_CONTENT_PREVIEW_CHARS = 2048


def account_hint(user_id: str | None) -> str:
    """Short, non-reversible marker of a user (no e-mail, no raw id) for links.

    The web app compares it with its signed-in user and warns when a link from
    Claude belongs to another account. The same formula lives in web/src/lib/account.ts.
    """
    uid = (user_id or "").strip().lower()
    if not uid:
        return ""
    return hashlib.sha256(f"philo-account:{uid}".encode()).hexdigest()[:10]


def _current_mcp_user_id() -> str | None:
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token
    except ImportError:  # pragma: no cover
        return None
    token = get_access_token()
    return token.subject if token is not None else None


def passage_return_url(paragraph_id: str, user_id: str | None = None) -> str:
    pid = (paragraph_id or "").strip()
    if not pid:
        return ""
    base = (settings.mcp_base_url or "").strip().rstrip("/")
    if not base:
        return ""
    hint = account_hint(user_id or _current_mcp_user_id())
    return f"{base}/passage/{pid}" + (f"?a={hint}" if hint else "")


def text_return_url(note_id: str) -> str:
    nid = (note_id or "").strip()
    if not nid:
        return ""
    base = (settings.mcp_base_url or "").strip().rstrip("/")
    if not base:
        return ""
    return f"{base}/text/{nid}"


def _band_without_segment_suffix(band: str, segment_title: str) -> str:
    """Strip `` — Vierter Vortrag`` from lecture source titles that already embed the segment."""
    b = (band or "").strip()
    seg = (segment_title or "").strip()
    if not b or not seg:
        return b
    for sep in (" — ", " – ", " - "):
        suffix = f"{sep}{seg}"
        if b.endswith(suffix):
            stripped = b[: -len(suffix)].strip()
            return stripped or b
    return b


_GA_MONTHS_DE = (
    "",
    "Januar",
    "Februar",
    "März",
    "April",
    "Mai",
    "Juni",
    "Juli",
    "August",
    "September",
    "Oktober",
    "November",
    "Dezember",
)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_DMY_DATE_RE = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})\b")

# Nominative stems for „Erster Vortrag“ / „VORTRAG EINS“. Longer tokens first.
_ORDINAL_WORDS: tuple[tuple[str, int], ...] = (
    ("dreißigst", 30),
    ("dreissigst", 30),
    ("neunundzwanzigst", 29),
    ("achtundzwanzigst", 28),
    ("siebenundzwanzigst", 27),
    ("sechsundzwanzigst", 26),
    ("fünfundzwanzigst", 25),
    ("fuenfundzwanzigst", 25),
    ("vierundzwanzigst", 24),
    ("dreiundzwanzigst", 23),
    ("zweiundzwanzigst", 22),
    ("einundzwanzigst", 21),
    ("zwanzigst", 20),
    ("neunzehnt", 19),
    ("achtzehnt", 18),
    ("siebzehnt", 17),
    ("sechzehnt", 16),
    ("fünfzehnt", 15),
    ("fuenfzehnt", 15),
    ("vierzehnt", 14),
    ("dreizehnt", 13),
    ("zwölft", 12),
    ("zwoelft", 12),
    ("elft", 11),
    ("zehnt", 10),
    ("neunt", 9),
    ("acht", 8),
    ("siebt", 7),
    ("siebent", 7),
    ("sechst", 6),
    ("fünft", 5),
    ("fuenft", 5),
    ("funft", 5),
    ("viert", 4),
    ("dritt", 3),
    ("zweit", 2),
    ("erst", 1),
)
_CARDINAL_WORDS: tuple[tuple[str, int], ...] = (
    ("dreißig", 30),
    ("dreissig", 30),
    ("neunundzwanzig", 29),
    ("achtundzwanzig", 28),
    ("siebenundzwanzig", 27),
    ("sechsundzwanzig", 26),
    ("fünfundzwanzig", 25),
    ("fuenfundzwanzig", 25),
    ("vierundzwanzig", 24),
    ("dreiundzwanzig", 23),
    ("zweiundzwanzig", 22),
    ("einundzwanzig", 21),
    ("zwanzig", 20),
    ("neunzehn", 19),
    ("achtzehn", 18),
    ("siebzehn", 17),
    ("sechzehn", 16),
    ("fünfzehn", 15),
    ("fuenfzehn", 15),
    ("vierzehn", 14),
    ("dreizehn", 13),
    ("zwölf", 12),
    ("zwoelf", 12),
    ("elf", 11),
    ("zehn", 10),
    ("neun", 9),
    ("acht", 8),
    ("sieben", 7),
    ("sechs", 6),
    ("fünf", 5),
    ("fuenf", 5),
    ("vier", 4),
    ("drei", 3),
    ("zwei", 2),
    ("eins", 1),
)
_ORDINAL_ALT = "|".join(word for word, _n in _ORDINAL_WORDS)
_CARDINAL_ALT = "|".join(word for word, _n in _CARDINAL_WORDS)
_LECTURE_NUMBER_ONLY_RE = re.compile(
    rf"""^
        (?:(?:der|die|das)\s+)?
        (?:
            vortrag\s+(?P<digit>\d+)
            | (?P<digit2>\d+)\.?\s+vortrag
            | (?P<ord>{_ORDINAL_ALT})(?:er|e)\s+vortrag
            | vortrag\s+(?P<card>{_CARDINAL_ALT})
        )
    $""",
    re.IGNORECASE | re.VERBOSE,
)
_ORDINAL_BY_WORD = {word: n for word, n in _ORDINAL_WORDS}
_CARDINAL_BY_WORD = {word: n for word, n in _CARDINAL_WORDS}


def format_de_datum(raw: Any) -> str:
    """``1901-01-13`` or ``17.06.1920`` to ``17. Juni 1920``.

    Other non-empty strings pass through.
    """
    s = str(raw or "").strip()
    if not s or s.lower() in {"none", "null"}:
        return ""
    iso = _ISO_DATE_RE.match(s)
    dmy = None if iso else _DMY_DATE_RE.match(s)
    if iso:
        year, month, day = int(iso.group(1)), int(iso.group(2)), int(iso.group(3))
    elif dmy:
        day, month, year = int(dmy.group(1)), int(dmy.group(2)), int(dmy.group(3))
    else:
        return s
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return s
    return f"{day}. {_GA_MONTHS_DE[month]} {year}"


def format_ga_datum(raw: Any) -> str:
    """ISO or numeric date to ``13. Januar 1901``. Other strings pass through."""
    return format_de_datum(raw)


def lecture_number_only(title: str | None) -> int | None:
    """Lecture index when the title is only a number, else None.

    Matches ``Vortrag 1``, ``1. Vortrag``, ``Erster Vortrag`` and ``VORTRAG EINS``.
    A title with any further words is a real Vortragstitel.
    """
    s = " ".join(str(title or "").strip().split()).rstrip(".").strip()
    if not s:
        return None
    m = _LECTURE_NUMBER_ONLY_RE.match(s)
    if not m:
        return None
    if m.group("digit"):
        return int(m.group("digit"))
    if m.group("digit2"):
        return int(m.group("digit2"))
    if m.group("ord"):
        stem = m.group("ord").lower()
        return _ORDINAL_BY_WORD.get(stem)
    if m.group("card"):
        return _CARDINAL_BY_WORD.get(m.group("card").lower())
    return None


def format_lecture_zitierform(
    vortragstitel: Any = None,
    reihe: Any = None,
    ort: Any = None,
    datum: Any = None,
    segment_title: Any = None,
    paragraph_number: int | None = None,
) -> str:
    """Lecture source-list line.

    Real title: ``Geisteswissenschaft, Naturwissenschaft und Technik, Stuttgart, 17. Juni 1920, Abs. 4``.
    A bare number (``Vortrag 1``, ``Erster Vortrag``, ``VORTRAG EINS``) becomes
    ``Reihe, Vortrag 1, Stuttgart, 17. Juni 1920, Abs. 4``.
    """
    title = str(vortragstitel or "").strip() or str(segment_title or "").strip()
    series = str(reihe or "").strip()
    place = str(ort or "").strip()
    when = format_de_datum(datum)
    num = int(paragraph_number) if paragraph_number is not None else 0
    absatz = f"Abs. {num}" if num > 0 else ""
    number = lecture_number_only(title)
    if number is not None:
        parts = [p for p in (series, f"Vortrag {number}", place, when, absatz) if p]
        return ", ".join(parts)
    head = title or ""
    tail = [p for p in (place, when, absatz) if p]
    if head:
        return ", ".join([head, *tail])
    return ", ".join(tail)


def _ga_page(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return None
    if n < 1:
        return None
    return n


def format_ga_pages(page_start: Any, page_end: Any) -> str:
    """``S. 211`` or ``S. 183 - 184``. Empty when both pages are missing."""
    start = _ga_page(page_start)
    end = _ga_page(page_end)
    if start is None and end is None:
        return ""
    if start is None:
        return f"S. {end}"
    if end is None or end == start:
        return f"S. {start}"
    lo, hi = (start, end) if start <= end else (end, start)
    return f"S. {lo} - {hi}"


def format_ga_zitierform(
    ga: Any,
    lecture_date: Any = None,
    page_start: Any = None,
    page_end: Any = None,
) -> str:
    """GA source-list line without parentheses.

    ``GA 348, 13. Januar 1901, S. 211`` or ``GA 57, 13. Januar 1901, S. 183 - 184``.
    Date and pages are omitted when missing.
    """
    ga_s = str(ga or "").strip()
    if not ga_s or ga_s.lower() in {"none", "null"}:
        return ""
    parts = [f"GA {ga_s}"]
    datum = format_ga_datum(lecture_date)
    if datum:
        parts.append(datum)
    pages = format_ga_pages(page_start, page_end)
    if pages:
        parts.append(pages)
    return ", ".join(parts)


def format_zitierform(
    band: str,
    segment_title: str,
    paragraph_number: int | None,
) -> str:
    """Full citation: band, chapter, optional Abs. n — no truncation."""
    seg = (segment_title or "").strip()
    b = _band_without_segment_suffix(band, seg) or "Unbekannte Quelle"
    num = int(paragraph_number) if paragraph_number is not None else 0
    title = b.strip()
    chapter = seg if seg and b != seg else ""
    parts: list[str] = [title]
    if chapter:
        parts.append(chapter)
    if num > 0:
        parts.append(f"Abs. {num}")
    result = ", ".join(parts)
    if not result.endswith("."):
        result += "."
    return result


def row_to_citation(row: _CITationRow, *, include_paragraph: bool = True) -> dict[str, Any]:
    source_type = str(row.get("source_type") or "book").strip().lower()
    segment_kind = "vortrag" if source_type == "lecture" else "kapitel"
    band = str(row.get("source_title") or "").strip() or "Unbekannte Quelle"
    segment_title = str(row.get("segment_title") or "").strip()
    paragraph_number = int(row["paragraph_number"]) if row.get("paragraph_number") is not None else 0
    pid = str(row.get("paragraph_id") or "").strip() if include_paragraph else ""

    ort = ""
    datum = ""
    vortragstitel = ""
    reihe = ""
    if segment_kind == "vortrag":
        ort = str(row.get("lecture_ort") or "").strip()
        datum = str(row.get("lecture_datum") or "").strip()
        vortragstitel = str(row.get("lecture_vortragstitel") or "").strip()
        reihe = str(row.get("lecture_reihe") or "").strip()
        zitier = format_lecture_zitierform(
            vortragstitel,
            reihe,
            ort,
            datum,
            segment_title=segment_title,
            paragraph_number=paragraph_number if include_paragraph else None,
        )
        if not zitier:
            zitier = format_zitierform(
                band,
                segment_title,
                paragraph_number if include_paragraph else None,
            )
    else:
        zitier = format_zitierform(
            band,
            segment_title,
            paragraph_number if include_paragraph else None,
        )
    return {
        "paragraph_id": pid,
        "band": band,
        "segment_kind": segment_kind,
        "segment_title": segment_title,
        "paragraph_number": paragraph_number if include_paragraph else 0,
        "ort": ort,
        "datum": datum,
        "vortragstitel": vortragstitel,
        "reihe": reihe,
        "zitierform": zitier,
        "return_url": passage_return_url(pid) if pid else "",
    }


def _first_markdown_heading(content: str | None) -> str | None:
    if not content:
        return None
    m = _HEADING_RE.search(content)
    if not m:
        return None
    h = m.group(1).strip()
    return h or None


def _first_sentence(content: str | None, max_len: int = 60) -> str | None:
    if not content:
        return None
    flat = " ".join(content.strip().split())
    if not flat:
        return None
    parts = _FIRST_SENTENCE_RE.split(flat, maxsplit=1)
    sentence = parts[0].strip()
    if len(sentence) <= max_len:
        return sentence
    return sentence[: max_len - 1].rstrip() + "…"


def note_display_title(
    title: str | None,
    content: str | None,
    citation: dict[str, Any] | None,
) -> tuple[str, str]:
    """Return (display_title, title_source) for comment lists."""
    if title and str(title).strip():
        return str(title).strip(), "stored"
    heading = _first_markdown_heading(content)
    if heading:
        return heading, "heading"
    sentence = _first_sentence(content)
    if sentence:
        return sentence, "first_sentence"
    if citation and citation.get("zitierform"):
        return str(citation["zitierform"]), "citation"
    return "Kommentar ohne Titel", "fallback"


_CITation_SELECT = """
    SELECT
        p.id::text AS paragraph_id,
        p.source_id,
        p.segment_slug,
        p.segment_title,
        p.paragraph_number,
        COALESCE(s.title, '') AS source_title,
        COALESCE(s.source_type, 'book') AS source_type,
        lc.ort AS lecture_ort,
        lc.datum AS lecture_datum,
        lc.vortragstitel AS lecture_vortragstitel,
        lc.reihe AS lecture_reihe
    FROM rag_paragraphs p
    LEFT JOIN rag_sources s ON s.id::text = p.source_id
    LEFT JOIN rag_lecture_catalog lc ON lc.uuid::text = p.source_id
    WHERE p.deprecated_at IS NULL
"""


def fetch_citation(engine: Engine, paragraph_id: str) -> dict[str, Any] | None:
    pid = (paragraph_id or "").strip()
    if not pid:
        return None
    with engine.connect() as conn:
        row = conn.execute(
            text(_CITation_SELECT + " AND p.id::text = :pid"),
            {"pid": pid},
        ).mappings().first()
    if not row:
        return None
    return row_to_citation(dict(row))


def fetch_citations_batch(
    engine: Engine,
    paragraph_ids: list[str],
) -> dict[str, dict[str, Any]]:
    ids = [p.strip() for p in paragraph_ids if p and str(p).strip()]
    if not ids:
        return {}
    with engine.connect() as conn:
        rows = conn.execute(
            text(_CITation_SELECT + " AND p.id::text = ANY(:ids)"),
            {"ids": ids},
        ).mappings().all()
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        pid = str(row["paragraph_id"])
        out[pid] = row_to_citation(dict(row))
    return out


def resolve_segment_slug(
    engine: Engine,
    source_id: str,
    segment_slug: str,
) -> str | None:
    """Map a segment index or alias to the canonical ``rag_paragraphs.segment_slug``.

    Accepts the stored slug, or a numeric segment index (e.g. ``\"15\"``).
    Returns None if neither resolves for the source.
    """
    sid = (source_id or "").strip()
    raw = (segment_slug or "").strip()
    if not sid or not raw:
        return None

    with engine.connect() as conn:
        by_slug = conn.execute(
            text(
                """
                SELECT segment_slug
                FROM rag_paragraphs
                WHERE source_id = :sid
                  AND segment_slug = :slug
                  AND deprecated_at IS NULL
                LIMIT 1
                """
            ),
            {"sid": sid, "slug": raw},
        ).mappings().first()
        if by_slug and by_slug["segment_slug"]:
            return str(by_slug["segment_slug"])

        if raw.isdigit():
            by_idx = conn.execute(
                text(
                    """
                    SELECT segment_slug
                    FROM rag_paragraphs
                    WHERE source_id = :sid
                      AND segment_index = :idx
                      AND deprecated_at IS NULL
                    ORDER BY paragraph_number ASC NULLS LAST
                    LIMIT 1
                    """
                ),
                {"sid": sid, "idx": int(raw)},
            ).mappings().first()
            if by_idx and by_idx["segment_slug"]:
                return str(by_idx["segment_slug"])

    return None


def fetch_chapter_citation(
    engine: Engine,
    source_id: str,
    segment_slug: str,
) -> dict[str, Any] | None:
    sid = (source_id or "").strip()
    raw_slug = (segment_slug or "").strip()
    if not sid or not raw_slug:
        return None
    slug = resolve_segment_slug(engine, sid, raw_slug) or raw_slug
    with engine.connect() as conn:
        row = conn.execute(
            text(
                _CITation_SELECT
                + """
                  AND p.source_id = :sid
                  AND p.segment_slug = :slug
                ORDER BY p.paragraph_number ASC NULLS LAST
                LIMIT 1
                """
            ),
            {"sid": sid, "slug": slug},
        ).mappings().first()
        if row:
            cit = row_to_citation(dict(row), include_paragraph=False)
            pid = str(row.get("paragraph_id") or "").strip()
            if pid:
                cit["paragraph_id"] = pid
                cit["return_url"] = passage_return_url(pid)
            return cit

        band_row = conn.execute(
            text(
                """
                SELECT COALESCE(title, '') AS source_title,
                       COALESCE(source_type, 'book') AS source_type
                FROM rag_sources
                WHERE id::text = :sid
                """
            ),
            {"sid": sid},
        ).mappings().first()
        if not band_row:
            return None
        pseudo = {
            "paragraph_id": "",
            "segment_title": "",
            "paragraph_number": 0,
            "source_title": band_row["source_title"],
            "source_type": band_row["source_type"],
            "lecture_ort": "",
            "lecture_datum": "",
        }
        return row_to_citation(pseudo, include_paragraph=False)
