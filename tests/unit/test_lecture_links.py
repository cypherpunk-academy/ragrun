"""Unit tests for lecture footer link builders."""
from __future__ import annotations

from pathlib import Path

import yaml

from app.services import lecture_links as ll


def test_anthroposophy_lecture_key_strips_letter():
    assert (
        ll.anthroposophy_lecture_key("19061203a", "03.12.1906") == "1906-12-03"
    )


def test_anthroposophy_lecture_key_plain_day():
    assert ll.anthroposophy_lecture_key("19061203", "03.12.1906") == "1906-12-03"


def test_anthroposophy_lecture_key_rejects_non_calendar_datum():
    assert ll.anthroposophy_lecture_key("19030101a", "1903 Sommer") is None


def test_anthroposophy_lecture_key_rejects_id_datum_mismatch():
    assert ll.anthroposophy_lecture_key("19061203", "04.12.1906") is None


def test_manuscript_thumb_url():
    assert ll.manuscript_thumb_url("19220802_scan.pdf") == (
        "https://steiner.ragxxx.com/originals/thumbs/19220802_scan.jpg"
    )
    assert ll.manuscript_thumb_url("originals/foo.pdf") == (
        "https://steiner.ragxxx.com/originals/thumbs/foo.jpg"
    )


def test_drawing_thumb_url():
    assert ll.drawing_thumb_url("19220802_tafel_01.jpg") == (
        "https://steiner.ragxxx.com/drawings/thumbs/19220802_tafel_01.jpg"
    )
    assert ll.drawing_thumb_url("drawings/foo.jpeg") == (
        "https://steiner.ragxxx.com/drawings/thumbs/foo.jpg"
    )


def test_build_lecture_links_shop_and_api(tmp_path: Path, monkeypatch):
    root = tmp_path / "steineroriginals"
    (root / "reference").mkdir(parents=True)
    shop = {
        "volumes": [
            {
                "ga": "347",
                "url": "https://example.com/shop/ga-347/",
                "isbn": "978-3-7274-3470-9",
                "year": 1995,
            }
        ]
    }
    (root / "reference" / "ga-shop.yaml").write_text(
        yaml.dump(shop), encoding="utf-8"
    )
    catalog = {
        "lectures": [
            {
                "id": "19220802",
                "ga": "347",
                "datum": "02.08.1922",
                "manuscripts": [{"key": "19220802_scan.pdf"}],
                "drawings": [{"key": "19220802_tafel_01.jpg"}],
            }
        ]
    }
    (root / "rudolf-steiner-ga-lecture-catalog.yaml").write_text(
        yaml.dump(catalog), encoding="utf-8"
    )

    monkeypatch.setenv("STEINERORIGINALS_ROOT", str(root))
    ll.clear_lecture_link_caches()

    links = ll.build_lecture_links(
        lecture_id="19220802",
        ga="347",
        datum="02.08.1922",
    )
    assert links[0]["kind"] == "shop"
    assert links[0]["label"] == "Rudolf Steiner Gesamtausgabe, GA 347: Shop"
    assert links[1]["kind"] == "anthroposophy"
    assert links[1]["crumbs"] == [
        "anthroposophy.ai",
        "Gesamtausgabe",
        "GA 347",
        "GA 347/1922-08-02",
    ]
    assert links[2]["kind"] == "manuscript"
    assert links[2]["thumb_url"].endswith(
        "/originals/thumbs/19220802_scan.jpg"
    )
    assert links[3]["kind"] == "drawing"
    assert links[3]["thumb_url"].endswith(
        "/drawings/thumbs/19220802_tafel_01.jpg"
    )
    assert links[3]["url"].endswith("/drawings/19220802_tafel_01.jpg")

    drawings = ll.drawing_links(
        lecture_id="19220802",
        ga="347",
        datum="02.08.1922",
    )
    assert [d["kind"] for d in drawings] == ["drawing"]
    assert drawings[0]["label"] == "Tafelzeichnung #1"

    html = ll.render_footer_html(links)
    assert "book-footer-shop" in html
    assert "book-footer-crumb-brand" in html
    assert "Gesamtausgabe" in html
    assert "book-footer-ms" in html
    assert "Manuskript #1" in html
    assert "book-footer-drawing" in html

    ll.clear_lecture_link_caches()


def test_build_original_links_from_keys():
    out = ll.build_original_links(
        manuscripts=["19220802_scan.pdf"],
        drawings=["19220802_tafel_01.jpg"],
    )
    assert out["manuscripts"][0]["label"] == "Manuskript #1"
    assert out["manuscripts"][0]["url"].endswith("/originals/19220802_scan.pdf")
    assert out["drawings"][0]["label"] == "Tafelzeichnung #1"
    assert out["drawings"][0]["thumb_url"].endswith(
        "/drawings/thumbs/19220802_tafel_01.jpg"
    )


def test_build_lecture_links_can_skip_assets(tmp_path: Path, monkeypatch):
    root = tmp_path / "steineroriginals"
    (root / "reference").mkdir(parents=True)
    (root / "reference" / "ga-shop.yaml").write_text(
        yaml.dump(
            {
                "volumes": [
                    {"ga": "347", "url": "https://example.com/shop/ga-347/", "year": 1995}
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "rudolf-steiner-ga-lecture-catalog.yaml").write_text(
        yaml.dump(
            {
                "lectures": [
                    {
                        "id": "19220802",
                        "ga": "347",
                        "datum": "02.08.1922",
                        "manuscripts": [{"key": "19220802_scan.pdf"}],
                        "drawings": [{"key": "19220802_tafel_01.jpg"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("STEINERORIGINALS_ROOT", str(root))
    ll.clear_lecture_link_caches()

    links = ll.build_lecture_links(
        lecture_id="19220802",
        ga="347",
        datum="02.08.1922",
        include_assets=False,
    )
    assert {link["kind"] for link in links} == {"shop", "anthroposophy"}

    ll.clear_lecture_link_caches()


def test_build_lecture_links_multi_ga_labels(tmp_path: Path, monkeypatch):
    root = tmp_path / "steineroriginals"
    (root / "reference").mkdir(parents=True)
    (root / "reference" / "ga-shop.yaml").write_text(
        yaml.dump(
            {
                "volumes": [
                    {"ga": "286", "url": "https://ex/286/", "isbn": "1", "year": 2000},
                    {"ga": "291", "url": "https://ex/291/", "isbn": "2", "year": 2001},
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "rudolf-steiner-ga-lecture-catalog.yaml").write_text(
        yaml.dump({"lectures": []}), encoding="utf-8"
    )
    monkeypatch.setenv("STEINERORIGINALS_ROOT", str(root))
    ll.clear_lecture_link_caches()

    links = ll.build_lecture_links(
        lecture_id="19140726",
        ga="286,291",
        datum="26.07.1914",
    )
    labels = [x["label"] for x in links]
    assert "Rudolf Steiner Gesamtausgabe, GA 286: Shop" in labels
    assert "Rudolf Steiner Gesamtausgabe, GA 291: Shop" in labels
    assert "anthroposophy.ai, GA 286" in labels
    assert "anthroposophy.ai, GA 291" in labels

    ll.clear_lecture_link_caches()


def test_render_chapter_includes_footer_for_lecture():
    from app.reader.html import render_chapter_html

    page = render_chapter_html(
        source_title="x",
        source_author="Rudolf Steiner",
        source_type="lecture",
        lecture_ort="Dornach",
        lecture_datum="02.08.1922",
        lecture_title="Vortrag",
        segment_title="Vortrag",
        paragraphs=[
            {
                "id": "p1",
                "paragraph_number": 1,
                "text_raw": "Text.",
                "annotations": None,
            }
        ],
        footer_links=[
            {
                "kind": "shop",
                "label": "Rudolf Steiner Gesamtausgabe, GA 347: Shop",
                "url": "https://example.com/shop/",
                "ga": "347",
            }
        ],
    )
    assert "book-footer" in page
    assert "Rudolf Steiner Gesamtausgabe" in page
    assert "book-footer-shop" in page
    assert "Special+Elite" in page
    assert 'href="https://example.com/shop/"' in page
