"""External links for a lecture: shop, anthroposophy.ai, manuscripts, drawings.

Shop URLs and manuscript/drawing keys come from the steineroriginals sibling
repo (STEINERORIGINALS_ROOT). anthroposophy.ai URLs need only catalog id + ga.
"""
from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

ORIGINALS_PUBLIC_BASE = "https://steiner.ragxxx.com"
ANTHROPOSOPHY_BASE = "https://anthroposophy.ai/v1/steiner/de/ga"

_DATUM_RE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{4})$")
_LECTURE_ID_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})([a-z]?)$", re.I)


def resolve_steineroriginals_root() -> Path | None:
    """STEINERORIGINALS_ROOT, else sibling ``steineroriginals`` next to ragrun."""
    env = (os.environ.get("STEINERORIGINALS_ROOT") or "").strip()
    if env:
        path = Path(env).expanduser()
        if path.is_dir():
            return path
        logger.warning("STEINERORIGINALS_ROOT is set but not a directory: %s", path)
        return None
    sibling = Path(__file__).resolve().parents[2].parent / "steineroriginals"
    if sibling.is_dir():
        return sibling
    return None


def split_ga_values(ga: str | None) -> list[str]:
    if not ga or not str(ga).strip():
        return []
    return [
        part.strip().lower()
        for part in str(ga).split(",")
        if part.strip()
    ]


def display_ga(ga: str) -> str:
    """Human-readable GA token (keep letter suffix lowercase)."""
    return (ga or "").strip().lower()


def anthroposophy_lecture_key(lecture_id: str, datum: str | None) -> str | None:
    """YYYY-MM-DD when catalog id and datum agree on a calendar day.

    Letter suffixes on the catalog id (``19220802a``) are omitted: the REST
    surface keys lectures by date within a GA volume (and may redirect to a
    disambiguated slug such as ``1922-08-02_02``).
    """
    lid = (lecture_id or "").strip()
    m_id = _LECTURE_ID_RE.match(lid)
    if not m_id:
        return None
    datum_s = (datum or "").strip()
    m_d = _DATUM_RE.match(datum_s)
    if not m_d:
        return None
    day, month, year = m_d.group(1), m_d.group(2), m_d.group(3)
    y, mo, d = m_id.group(1), m_id.group(2), m_id.group(3)
    if y != year or mo != month or d != day:
        return None
    return f"{y}-{mo}-{d}"


def _basename(key: str) -> str:
    return key.replace("\\", "/").lstrip("/").rsplit("/", 1)[-1]


def _object_url(prefix: str, key: str) -> str:
    base = ORIGINALS_PUBLIC_BASE.rstrip("/")
    name = key.replace("\\", "/").lstrip("/")
    if name.startswith(f"{prefix}/"):
        return f"{base}/{name}"
    return f"{base}/{prefix}/{name}"


def manuscript_thumb_url(key: str) -> str:
    """Public JPEG preview for an originals PDF (``originals/thumbs/<stem>.jpg``)."""
    stem = _basename(key)
    if stem.lower().endswith(".pdf"):
        stem = stem[:-4]
    return f"{ORIGINALS_PUBLIC_BASE.rstrip('/')}/originals/thumbs/{stem}.jpg"


def drawing_thumb_url(key: str) -> str:
    """Public landscape JPEG preview (``drawings/thumbs/<stem>.jpg``)."""
    stem = _basename(key)
    lower = stem.lower()
    if lower.endswith(".jpeg"):
        stem = stem[:-5]
    elif lower.endswith(".jpg"):
        stem = stem[:-4]
    return f"{ORIGINALS_PUBLIC_BASE.rstrip('/')}/drawings/thumbs/{stem}.jpg"


@lru_cache(maxsize=1)
def _load_shop_by_ga() -> dict[str, dict[str, Any]]:
    root = resolve_steineroriginals_root()
    if root is None:
        return {}
    path = root / "reference" / "ga-shop.yaml"
    if not path.is_file():
        logger.info("ga-shop.yaml not found at %s", path)
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        logger.exception("Failed to load %s", path)
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in raw.get("volumes") or []:
        if not isinstance(row, dict):
            continue
        ga = str(row.get("ga") or "").strip().lower()
        url = str(row.get("url") or "").strip()
        if not ga or not url:
            continue
        out[ga] = {
            "ga": ga,
            "url": url,
            "isbn": str(row.get("isbn") or "").strip() or None,
            "year": row.get("year"),
        }
    return out


@lru_cache(maxsize=1)
def _load_assets_by_lecture_id() -> dict[str, dict[str, list[str]]]:
    root = resolve_steineroriginals_root()
    if root is None:
        return {}
    path = root / "rudolf-steiner-ga-lecture-catalog.yaml"
    if not path.is_file():
        logger.info("lecture catalog not found at %s", path)
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        logger.exception("Failed to load %s", path)
        return {}
    out: dict[str, dict[str, list[str]]] = {}
    for entry in raw.get("lectures") or []:
        if not isinstance(entry, dict):
            continue
        lid = entry.get("id")
        if lid is None:
            continue
        lid_s = str(lid).strip()
        manuscripts: list[str] = []
        for m in entry.get("manuscripts") or []:
            if isinstance(m, dict) and m.get("key"):
                manuscripts.append(str(m["key"]).strip())
        drawings: list[str] = []
        for d in entry.get("drawings") or []:
            if isinstance(d, dict) and d.get("key"):
                drawings.append(str(d["key"]).strip())
        if manuscripts or drawings:
            out[lid_s] = {"manuscripts": manuscripts, "drawings": drawings}
    return out


def clear_lecture_link_caches() -> None:
    """Test helper."""
    _load_shop_by_ga.cache_clear()
    _load_assets_by_lecture_id.cache_clear()


def manuscript_links_from_keys(keys: list[str] | None) -> list[dict[str, Any]]:
    """Public manuscript links from catalog key strings."""
    links: list[dict[str, Any]] = []
    for i, key in enumerate(keys or [], start=1):
        key_s = str(key or "").strip()
        if not key_s:
            continue
        links.append(
            {
                "kind": "manuscript",
                "label": f"Manuskript #{i}",
                "url": _object_url("originals", key_s),
                "thumb_url": manuscript_thumb_url(key_s),
            }
        )
    return links


def drawing_links_from_keys(keys: list[str] | None) -> list[dict[str, Any]]:
    """Public Tafelzeichnung links from catalog key strings."""
    links: list[dict[str, Any]] = []
    for i, key in enumerate(keys or [], start=1):
        key_s = str(key or "").strip()
        if not key_s:
            continue
        links.append(
            {
                "kind": "drawing",
                "label": f"Tafelzeichnung #{i}",
                "url": _object_url("drawings", key_s),
                "thumb_url": drawing_thumb_url(key_s),
            }
        )
    return links


def build_original_links(
    *,
    manuscripts: list[str] | None = None,
    drawings: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Manuscript and drawing links only (no shop / anthroposophy.ai)."""
    return {
        "manuscripts": manuscript_links_from_keys(manuscripts),
        "drawings": drawing_links_from_keys(drawings),
    }


def build_lecture_links(
    *,
    lecture_id: str | None,
    ga: str | None,
    datum: str | None = None,
    include_assets: bool = True,
) -> list[dict[str, Any]]:
    """Ordered footer links for a lecture. Empty when nothing is available.

    Each item has ``kind`` (``shop`` | ``anthroposophy`` | ``manuscript`` |
    ``drawing``), ``label``, ``url``, and optional ``crumbs`` / ``thumb_url``.

    ``include_assets`` loads manuscript/drawing keys from the local catalog YAML
    (reader footer). MCP tools that must not auto-offer originals pass False and
    use ``get_lecture_originals`` / ``build_original_links`` instead.
    """
    links: list[dict[str, Any]] = []
    ga_values = split_ga_values(ga)
    shop = _load_shop_by_ga()

    for g in ga_values:
        row = shop.get(g)
        if not row:
            continue
        ga_disp = display_ga(g)
        links.append(
            {
                "kind": "shop",
                "label": f"Rudolf Steiner Gesamtausgabe, GA {ga_disp}: Shop",
                "url": row["url"],
                "ga": ga_disp,
            }
        )

    lecture_key = anthroposophy_lecture_key(lecture_id or "", datum)
    if lecture_key and ga_values:
        multi = len(ga_values) > 1
        for g in ga_values:
            ga_disp = display_ga(g)
            locus = f"GA {ga_disp}/{lecture_key}"
            url = f"{ANTHROPOSOPHY_BASE}/{g}/{lecture_key}"
            crumbs = [
                "anthroposophy.ai",
                "Gesamtausgabe",
                f"GA {ga_disp}",
                locus,
            ]
            links.append(
                {
                    "kind": "anthroposophy",
                    "label": (
                        f"anthroposophy.ai, GA {ga_disp}"
                        if multi
                        else "anthroposophy.ai"
                    ),
                    "url": url,
                    "crumbs": crumbs,
                    "ga": ga_disp,
                }
            )

    if include_assets:
        assets = _load_assets_by_lecture_id().get((lecture_id or "").strip()) or {}
        links.extend(manuscript_links_from_keys(assets.get("manuscripts")))
        links.extend(drawing_links_from_keys(assets.get("drawings")))

    return links


def drawing_links(
    *,
    lecture_id: str | None,
    ga: str | None,
    datum: str | None = None,
) -> list[dict[str, Any]]:
    """Tafelzeichnung links for one lecture (``label``, ``url``, ``thumb_url``)."""
    return [
        link
        for link in build_lecture_links(
            lecture_id=lecture_id,
            ga=ga,
            datum=datum,
            include_assets=True,
        )
        if link.get("kind") == "drawing"
    ]


def _render_shop_item(link: dict[str, Any]) -> str:
    url = html_escape(str(link.get("url") or ""), quote=True)
    ga = html_escape(str(link.get("ga") or ""))
    return (
        f'    <li class="book-footer-item book-footer-shop">\n'
        f'      <a href="{url}" rel="noopener noreferrer">\n'
        f'        <span class="book-footer-shop-title">Rudolf Steiner Gesamtausgabe</span>\n'
        f'        <span class="book-footer-shop-ga">GA {ga}</span>\n'
        f'        <span class="book-footer-shop-cta">Shop</span>\n'
        f"      </a>\n"
        f"    </li>"
    )


def _render_anthroposophy_item(link: dict[str, Any]) -> str:
    url = html_escape(str(link.get("url") or ""), quote=True)
    crumbs = link.get("crumbs") or []
    parts: list[str] = []
    for i, crumb in enumerate(crumbs):
        cls = "book-footer-crumb-brand" if i == 0 else "book-footer-crumb-part"
        parts.append(
            f'<span class="{cls}">{html_escape(str(crumb))}</span>'
        )
    sep = '<span class="book-footer-crumb-sep" aria-hidden="true">/</span>'
    inner = sep.join(parts)
    return (
        f'    <li class="book-footer-item book-footer-ai">\n'
        f'      <a class="book-footer-crumb" href="{url}" rel="noopener noreferrer">{inner}</a>\n'
        f"    </li>"
    )


def _render_media_item(link: dict[str, Any], *, css_class: str) -> str:
    url = html_escape(str(link.get("url") or ""), quote=True)
    label = html_escape(str(link.get("label") or ""))
    thumb = html_escape(str(link.get("thumb_url") or ""), quote=True)
    img = ""
    if thumb:
        img = (
            f'<img class="book-footer-thumb" src="{thumb}" alt="" '
            f'loading="lazy" decoding="async" />'
        )
    return (
        f'    <li class="book-footer-item {css_class}">\n'
        f'      <a href="{url}" rel="noopener noreferrer">\n'
        f"        {img}\n"
        f'        <span class="book-footer-media-label">{label}</span>\n'
        f"      </a>\n"
        f"    </li>"
    )


def render_footer_html(links: list[dict[str, Any]]) -> str:
    """HTML fragment for the chapter footer (empty string when no links)."""
    if not links:
        return ""
    items: list[str] = []
    for link in links:
        kind = str(link.get("kind") or "")
        url = str(link.get("url") or "").strip()
        if not url:
            continue
        if kind == "shop":
            items.append(_render_shop_item(link))
        elif kind == "anthroposophy":
            items.append(_render_anthroposophy_item(link))
        elif kind == "manuscript":
            items.append(_render_media_item(link, css_class="book-footer-ms"))
        elif kind == "drawing":
            items.append(_render_media_item(link, css_class="book-footer-drawing"))
        else:
            label = html_escape(str(link.get("label") or ""))
            href = html_escape(url, quote=True)
            if label:
                items.append(
                    f'    <li class="book-footer-item">'
                    f'<a href="{href}" rel="noopener noreferrer">{label}</a></li>'
                )
    if not items:
        return ""
    body = "\n".join(items)
    return (
        '<footer class="book-footer">\n'
        '  <ul class="book-footer-links">\n'
        f"{body}\n"
        "  </ul>\n"
        "</footer>"
    )


def html_escape(s: str, quote: bool = False) -> str:
    import html as html_mod

    return html_mod.escape(s, quote=quote)
