from app.reader.html import annotate_text_html, render_chapter_html
from app.reader.urls import chapter_object_key, chapter_public_url, passage_link


def test_annotate_italics_and_quotes():
    text = "abc def ghi"
    html = annotate_text_html(
        text,
        {
            "italics": [{"start": 0, "end": 3}],
            "foreign_quotes": [{"start": 4, "end": 7}],
        },
    )
    assert "<i>abc</i>" in html
    assert "<q>«def»</q>" in html
    assert "ghi" in html


def test_annotate_page_ref_uses_passage_path(monkeypatch):
    from app.reader import urls as urls_mod

    monkeypatch.setattr(urls_mod.settings, "mcp_base_url", "https://api.ragxxx.com")
    html = annotate_text_html(
        "siehe S. 12 hier",
        {
            "page_refs": [
                {
                    "start": 6,
                    "end": 11,
                    "target_paragraph_id": "para-2",
                }
            ]
        },
    )
    assert 'href="https://api.ragxxx.com/passage/para-2"' in html
    assert "S. 12" in html


def test_annotate_escapes_plain_text():
    html = annotate_text_html("<script>", None)
    assert "&lt;script&gt;" in html
    assert "<script>" not in html


def test_render_chapter_marks_target():
    page = render_chapter_html(
        source_title="Die Philosophie der Freiheit",
        source_author="Rudolf Steiner",
        segment_title="Einleitung",
        paragraphs=[
            {
                "id": "p1",
                "paragraph_number": 1,
                "text_raw": "Erster Absatz.",
                "annotations": None,
            },
            {
                "id": "p2",
                "paragraph_number": 2,
                "text_raw": "Zweiter Absatz.",
                "annotations": {"italics": [{"start": 0, "end": 7}]},
            },
        ],
        target_paragraph_id="p2",
        inline_assets=True,
        prev_nav={"href": "/passage/p0", "title": "Vorwort"},
        next_nav={"href": "/passage/p3", "title": "Erstes Kapitel"},
    )
    assert 'id="p2"' in page
    assert "is-target" in page
    assert 'data-passage-id="p2"' in page
    assert 'scrollIntoView({ block: "start" })' in page
    assert "<i>Zweiter</i>" in page
    assert "ragapp://passage/" not in page
    assert "In der App öffnen" not in page
    assert 'class="book-header-arrow" href="/passage/p0"' in page
    assert 'aria-label="Voriges Kapitel"' in page
    assert ">←</a>" in page
    assert 'class="book-header-arrow" href="/passage/p3"' in page
    assert ">→</a>" in page
    assert "Vorwort" not in page.split("<header", 1)[1].split("</header>", 1)[0].replace('title="Vorwort"', "")
    assert "chapter-nav" not in page
    assert "Cormorant Garamond" in page
    assert "Marcellus" in page
    assert "book-header" in page
    assert "Rudolf Steiner" in page
    assert "Die Philosophie der Freiheit" in page
    assert "Einleitung" in page
    assert 'class="book-header-secondary"' in page
    assert 'class="book-header-secondary-prefix">Buch:</span>' in page
    assert "Die Philosophie der Freiheit" in page.split("book-header-secondary", 1)[1]
    assert "Die Philosophie der Freiheit" not in page.split("<p class=\"book-header-line\">", 1)[1].split(
        "</p>", 1
    )[0]


def test_render_lecture_header_is_author_place_title():
    page = render_chapter_html(
        source_title="Allgemeine Menschenkunde — Vortrag 4",
        source_author="Rudolf Steiner",
        source_type="lecture",
        lecture_ort="Stuttgart",
        lecture_datum="25.08.1919",
        lecture_title="Vortrag 4",
        lecture_reihe="Allgemeine Pädagogik",
        segment_title="Vortrag 4",
        paragraphs=[
            {
                "id": "p9",
                "paragraph_number": 9,
                "text_raw": "Absatz.",
                "annotations": None,
            }
        ],
        author_href="/autor/rudolf-steiner",
        series_href="/reihe/allgemeine-paedagogik",
    )
    header = page.split("<header", 1)[1].split("</header>", 1)[0]
    assert "Rudolf Steiner" in header
    assert "Stuttgart, 25.08.1919" in header
    assert 'class="book-header-tail">Vortrag 4</span>' in header
    assert "Allgemeine Pädagogik" not in header.split("book-header-line", 1)[1].split("</p>", 1)[0]
    assert 'class="book-header-secondary"' in header
    assert 'class="book-header-secondary-prefix">Reihe:</span>' in header
    assert 'class="book-header-secondary-title">Allgemeine Pädagogik</span>' in header
    assert 'href="/autor/rudolf-steiner"' in header
    assert 'href="/reihe/allgemeine-paedagogik"' in header
    assert "book-header-link" in header
    assert "Allgemeine Menschenkunde" not in header


def test_render_lecture_header_without_reihe_has_no_secondary():
    page = render_chapter_html(
        source_title="Einzelvortrag",
        source_author="Rudolf Steiner",
        source_type="lecture",
        lecture_ort="Dornach",
        lecture_datum="01.01.1920",
        lecture_title="Ein Titel",
        lecture_reihe="",
        segment_title="Ein Titel",
        paragraphs=[
            {
                "id": "p1",
                "paragraph_number": 1,
                "text_raw": "Absatz.",
                "annotations": None,
            }
        ],
    )
    header = page.split("<header", 1)[1].split("</header>", 1)[0]
    assert "book-header-secondary" not in header
    assert "Ein Titel" in header


def test_render_images_after():
    page = render_chapter_html(
        source_title="GA 196",
        source_author="Rudolf Steiner",
        segment_title="Sechster Vortrag",
        paragraphs=[
            {
                "id": "p1",
                "paragraph_number": 13,
                "text_raw": "schematisch gezeichnet:",
                "annotations": {
                    "images_after": [
                        {
                            "src": "https://steiner.ragxxx.com/drawings/tafel_01.jpg",
                            "alt": "Tafelzeichnung",
                        }
                    ]
                },
            },
            {
                "id": "p2",
                "paragraph_number": 14,
                "text_raw": "Ja, sehen Sie.",
                "annotations": None,
            },
        ],
        inline_assets=True,
    )
    assert '<figure class="book-drawing">' in page
    assert 'src="https://steiner.ragxxx.com/drawings/tafel_01.jpg"' in page
    assert 'alt="Tafelzeichnung"' in page
    assert "loading=\"lazy\"" in page
    # Image appears inside p1's section, before p2
    p1_section = page.split('id="p1"')[1].split("</section>")[0]
    assert "book-drawing" in p1_section
    p2_section = page.split('id="p2"')[1].split("</section>")[0]
    assert "book-drawing" not in p2_section


def test_chapter_urls(monkeypatch):
    from app.reader import urls as urls_mod

    monkeypatch.setattr(urls_mod.settings, "corpus_public_base_url", "https://corpus.ragxxx.com")
    monkeypatch.setattr(urls_mod.settings, "r2_prefix", "")
    monkeypatch.setattr(urls_mod.settings, "mcp_base_url", "https://api.ragxxx.com")
    assert chapter_object_key("sid", "einleitung") == "books/sid/einleitung.html"
    assert chapter_public_url("sid", "einleitung", "p1") == (
        "https://corpus.ragxxx.com/books/sid/einleitung.html?p=p1"
    )
    assert passage_link("p1") == "https://api.ragxxx.com/passage/p1"
