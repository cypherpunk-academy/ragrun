"""rag_comments against a real Postgres (plan suche-lesen-web §4).

Needs a throwaway database: RAGRUN_TEST_PG_DSN=postgresql+psycopg://...
The test creates a minimal rag_paragraphs table, runs migration 0032 and
drops everything afterwards. Skipped without the variable.
"""
from __future__ import annotations

import importlib.util
import json
import os
import uuid
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text

from app.services import comments_repository as repo
from app.services.lemma_fingerprint import lemmas, paragraph_lemma_fingerprint

DSN = os.environ.get("RAGRUN_TEST_PG_DSN", "").strip()
pytestmark = pytest.mark.skipif(not DSN, reason="RAGRUN_TEST_PG_DSN not set")

MIGRATION = Path(__file__).resolve().parents[2] / "app/db/migrations/versions/0032_rag_comments.py"
SRC = "src-test"
USER = str(uuid.uuid4())
OTHER = str(uuid.uuid4())

TEXTS = [
    "Ich habe Ihnen ja gestern gesagt, dass der Preis sich bildet.",
    "Nun kommt es darauf an, wie wir das Geld betrachten wollen heute.",
    "Denn sehen Sie, die Arbeit selbst hat keinen Preis im eigentlichen Sinne.",
    "Das Kapital wandert dorthin, wo der Geist es hinlenkt, meine Herren.",
]


def _run(engine, fn):
    with engine.begin() as conn:
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            fn()


@pytest.fixture(scope="module")
def engine():
    eng = create_engine(DSN, future=True)
    spec = importlib.util.spec_from_file_location("m0032", MIGRATION)
    mig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig)
    with eng.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS rag_paragraphs CASCADE"))
        conn.execute(
            text(
                """
                CREATE TABLE rag_paragraphs (
                  id uuid PRIMARY KEY, source_id text NOT NULL, segment_index int NOT NULL,
                  segment_slug text, paragraph_number int NOT NULL, text_raw text NOT NULL,
                  lemma_fingerprint jsonb, deprecated_at timestamptz
                )
                """
            )
        )
    _run(eng, mig.upgrade)
    _run(eng, mig.upgrade)  # idempotent
    yield eng
    _run(eng, mig.downgrade)
    with eng.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS rag_paragraphs"))
    eng.dispose()


def _add_para(engine, number, body, *, seg=0, slug="v1", src=SRC, fingerprint=True):
    pid = str(uuid.uuid4())
    fp = json.dumps(paragraph_lemma_fingerprint(body)) if fingerprint else None
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO rag_paragraphs VALUES (CAST(:id AS uuid), :src, :seg, :slug, :n, :t, CAST(:fp AS jsonb), NULL)"
            ),
            {"id": pid, "src": src, "seg": seg, "slug": slug, "n": number, "t": body, "fp": fp},
        )
    return pid


def _deprecate(engine, *pids):
    with engine.begin() as conn:
        for pid in pids:
            conn.execute(text("UPDATE rag_paragraphs SET deprecated_at = now() WHERE id = CAST(:id AS uuid)"), {"id": pid})


@pytest.fixture()
def chapter(engine):
    src = f"src-{uuid.uuid4().hex[:8]}"
    return src, [_add_para(engine, i + 1, t, src=src) for i, t in enumerate(TEXTS)]


def test_sql_lemma_text_matches_python(engine):
    sample = "»Der Preis« – ist <i>nicht</i> ein­fach: Arbeit, Boden; Kapital!  1922."
    with engine.connect() as conn:
        got = conn.execute(text("SELECT rag_lemma_text(:t)"), {"t": sample}).scalar()
    assert got == " ".join(lemmas(sample))


def test_single_paragraph_anchor_is_its_fingerprint(engine, chapter):
    src, p = chapter
    out = repo.create_comment(engine, USER, content="x", from_paragraph_id=p[1])
    c = repo.get_comment(engine, USER, out["id"])
    assert c["from_paragraph_id"] == c["to_paragraph_id"] == p[1]
    assert (c["source_id"], c["segment_index"], c["from_paragraph_number"]) == (src, 0, 2)
    with engine.connect() as conn:
        anchor = conn.execute(text("SELECT anchor FROM rag_comments WHERE id = CAST(:i AS uuid)"), {"i": out["id"]}).scalar()
    assert anchor == paragraph_lemma_fingerprint(TEXTS[1])


def test_range_anchor_head_of_first_tail_of_last(engine, chapter):
    _, p = chapter
    out = repo.create_comment(engine, USER, content="x", from_paragraph_id=p[0], to_paragraph_id=p[2])
    with engine.connect() as conn:
        anchor = conn.execute(text("SELECT anchor FROM rag_comments WHERE id = CAST(:i AS uuid)"), {"i": out["id"]}).scalar()
    assert anchor["head"] == paragraph_lemma_fingerprint(TEXTS[0])["head"]
    assert anchor["tail"] == paragraph_lemma_fingerprint(TEXTS[2])["tail"]


def test_missing_fingerprint_is_computed(engine):
    src = f"src-{uuid.uuid4().hex[:8]}"
    pid = _add_para(engine, 1, TEXTS[3], src=src, fingerprint=False)
    out = repo.create_comment(engine, USER, content="x", from_paragraph_id=pid)
    with engine.connect() as conn:
        anchor = conn.execute(text("SELECT anchor FROM rag_comments WHERE id = CAST(:i AS uuid)"), {"i": out["id"]}).scalar()
    assert anchor == paragraph_lemma_fingerprint(TEXTS[3])


@pytest.mark.parametrize("case", ["reversed", "other_segment", "deprecated", "unknown", "not_uuid"])
def test_invalid_ranges(engine, chapter, case):
    src, p = chapter
    if case == "reversed":
        f, t, code = p[2], p[0], "invalid_range"
    elif case == "other_segment":
        f, t, code = p[0], _add_para(engine, 1, "anderer Vortrag hier", src=src, seg=1, slug="v2"), "invalid_range"
    elif case == "deprecated":
        _deprecate(engine, p[3])
        f, t, code = p[3], p[3], "paragraph_deprecated"
    elif case == "unknown":
        f, t, code = str(uuid.uuid4()), None, "paragraph_not_found"
    else:
        f, t, code = "abc", None, "invalid_paragraph_id"
    with pytest.raises(repo.CommentError) as exc:
        repo.create_comment(engine, USER, content="x", from_paragraph_id=f, to_paragraph_id=t)
    assert exc.value.code == code


def test_bookmark_needs_one_paragraph(engine, chapter):
    _, p = chapter
    with pytest.raises(repo.CommentError):
        repo.create_comment(engine, USER, content="", kind="bookmark", from_paragraph_id=p[0], to_paragraph_id=p[1])
    assert repo.create_comment(engine, USER, content="", kind="bookmark", from_paragraph_id=p[0])["ok"]


def test_update_versions_conflict_and_owner(engine, chapter):
    _, p = chapter
    cid = repo.create_comment(engine, USER, content="v1", title="T", from_paragraph_id=p[0])["id"]
    assert repo.update_comment(engine, USER, cid, expected_version=1, content="v2")["new_version"] == 2
    conflict = repo.update_comment(engine, USER, cid, expected_version=1, content="v3")
    assert conflict["code"] == "conflict" and conflict["current_content"] == "v2"
    assert repo.update_comment(engine, OTHER, cid, expected_version=2, content="x")["code"] == "not_found"
    assert repo.get_comment(engine, OTHER, cid) is None
    # range change resets anchor_status and moves the range
    assert repo.update_comment(engine, USER, cid, expected_version=2, paragraphs=(p[1], p[3]))["ok"]
    c = repo.get_comment(engine, USER, cid)
    assert (c["from_paragraph_number"], c["to_paragraph_number"], c["version"]) == (2, 4, 3)
    with engine.connect() as conn:
        versions = conn.execute(
            text("SELECT version, content FROM rag_comment_versions WHERE comment_id = CAST(:i AS uuid) ORDER BY version"),
            {"i": cid},
        ).all()
    assert [tuple(v) for v in versions] == [(1, "v1"), (2, "v2")]


def test_list_by_segment_in_paragraph_order_and_delete(engine, chapter):
    src, p = chapter
    late = repo.create_comment(engine, USER, content="b", from_paragraph_id=p[3])["id"]
    early = repo.create_comment(engine, USER, content="a", from_paragraph_id=p[1], to_paragraph_id=p[2])["id"]
    whole = repo.create_comment(engine, USER, content="w", source_id=src, segment_index=0)["id"]
    ids = [c["id"] for c in repo.list_comments(engine, USER, source_id=src, segment_index=0)]
    assert ids == [whole, early, late]
    assert repo.delete_comment(engine, USER, early) == {"ok": True}
    assert repo.delete_comment(engine, USER, early)["code"] == "not_found"
    assert early not in [c["id"] for c in repo.list_comments(engine, USER, source_id=src, segment_index=0)]


def test_protocol_entries(engine, chapter):
    src, p = chapter
    assert repo.append_protocol(engine, USER, source_id=src, segment_index=0, entry_type="note", content="eins")["ok"]
    repo.append_protocol(
        engine, USER, source_id=src, segment_index=0, entry_type="question", content="zwei",
        from_paragraph_id=p[1], to_paragraph_id=p[2],
    )
    entries = repo.list_protocol(engine, USER, src, 0)
    assert [e["content"] for e in entries] == ["eins", "zwei"]
    assert (entries[1]["from_paragraph_number"], entries[1]["to_paragraph_number"]) == (2, 3)
    assert repo.list_protocol(engine, OTHER, src, 0) == []
    with pytest.raises(repo.CommentError) as exc:
        repo.append_protocol(engine, USER, source_id=src, segment_index=9, entry_type="note", content="x")
    assert exc.value.code == "segment_not_found"


def test_handoff_roundtrip(engine, chapter):
    _, p = chapter
    cid = repo.create_comment(engine, USER, content="x", from_paragraph_id=p[0])["id"]
    hid = repo.create_handoff(engine, USER, from_paragraph_id=p[0], to_paragraph_id=p[1], comment_id=cid, marked_text="Preis")["id"]
    assert len(hid) == 5
    h = repo.get_handoff(engine, USER, hid.upper())
    assert h["comment_id"] == cid and h["to_paragraph_id"] == p[1] and h["is_expired"] is False
    assert repo.get_handoff(engine, OTHER, hid) is None
    with pytest.raises(repo.CommentError):
        repo.create_handoff(engine, OTHER, comment_id=cid)


def _reanchor(engine, src):
    with engine.begin() as conn:
        return conn.execute(text("SELECT rag_comments_reanchor(:s)"), {"s": src}).scalar()


def _range(engine, cid):
    c = repo.get_comment(engine, USER, cid)
    return c["from_paragraph_number"], c["to_paragraph_number"], c["anchor_status"]


def test_reanchor_split(engine, chapter):
    """Paragraph 2 is split in two: the range keeps head (first part) and tail (second part)."""
    src, p = chapter
    cid = repo.create_comment(engine, USER, content="x", from_paragraph_id=p[1])["id"]
    first, second = TEXTS[1].split(", ", 1)
    _deprecate(engine, p[1], p[2], p[3])
    _add_para(engine, 2, first + ",", src=src)
    _add_para(engine, 3, second, src=src)
    _add_para(engine, 4, TEXTS[2], src=src)
    assert _reanchor(engine, src) == 1
    assert _range(engine, cid) == (2, 3, "moved")


def test_reanchor_merge(engine, chapter):
    """Paragraphs 2 and 3 are merged: head and tail now lie in one paragraph."""
    src, p = chapter
    cid = repo.create_comment(engine, USER, content="x", from_paragraph_id=p[1], to_paragraph_id=p[2])["id"]
    _deprecate(engine, p[1], p[2], p[3])
    _add_para(engine, 2, TEXTS[1] + " " + TEXTS[2], src=src)
    _add_para(engine, 3, TEXTS[3], src=src)
    _reanchor(engine, src)
    assert _range(engine, cid) == (2, 2, "moved")


def test_reanchor_text_inside_paragraph(engine, chapter):
    """Paragraph 1 merged into a new paragraph that starts with other words."""
    src, p = chapter
    cid = repo.create_comment(engine, USER, content="x", from_paragraph_id=p[0])["id"]
    _deprecate(engine, p[0])
    _add_para(engine, 1, "Vorweg ein paar Worte. " + TEXTS[0], src=src)
    _reanchor(engine, src)
    assert _range(engine, cid)[2] == "moved"


def test_reanchor_lost_keeps_old_ids(engine, chapter):
    src, p = chapter
    cid = repo.create_comment(engine, USER, content="x", from_paragraph_id=p[2])["id"]
    _deprecate(engine, p[2])
    _add_para(engine, 3, "Ganz neuer Wortlaut ohne jede Ähnlichkeit zum alten Absatz.", src=src)
    _reanchor(engine, src)
    c = repo.get_comment(engine, USER, cid)
    assert c["from_paragraph_id"] == p[2] and c["anchor_status"] == "lost"


def test_reanchor_leaves_untouched_comments_alone(engine, chapter):
    src, p = chapter
    cid = repo.create_comment(engine, USER, content="x", from_paragraph_id=p[0])["id"]
    assert _reanchor(engine, src) == 0
    assert _range(engine, cid) == (1, 1, "ok")


# ---------------------------------------------------------------------------
# MCP tools on top of the repository
# ---------------------------------------------------------------------------


@pytest.fixture()
def tools(engine):
    from unittest.mock import patch

    from app.mcp_server import tools as tools_mod

    with patch.object(tools_mod, "get_engine", return_value=engine), patch.object(
        tools_mod, "_get_user_id", return_value=USER
    ), patch.object(tools_mod, "fetch_citations_batch", return_value={}), patch.object(
        tools_mod, "fetch_citation", return_value=None
    ), patch.object(tools_mod, "fetch_chapter_citation", return_value=None):
        yield tools_mod


@pytest.mark.asyncio
async def test_tool_comment_lifecycle(tools, chapter):
    src, p = chapter
    made = await tools.create_comment(title="Preis", content="eins", from_paragraph_id=p[1], to_paragraph_id=p[2])
    cid = made["comment_id"]
    got = await tools.get_comment(cid)
    assert got["paragraphs"] == "Abs. 2–3" and got["created_by"] == "claude" and got["content"] == "eins"
    listed = await tools.list_comments(source_id=src, segment_slug="v1")
    assert [c["comment_id"] for c in listed] == [cid]
    assert (await tools.list_comments(source_id=src, segment_slug="0"))[0]["comment_id"] == cid
    assert (await tools.update_comment(cid, expected_version=1, title="Neu"))["new_version"] == 2
    assert (await tools.get_comment(cid))["content"] == "eins"  # untouched content stays
    assert (await tools.update_comment(cid, expected_version=2, remove_paragraphs=True))["ok"]
    assert (await tools.get_comment(cid))["paragraphs"] is None
    assert (await tools.update_comment(cid, expected_version=1, content="x"))["code"] == "conflict"
    assert (await tools.delete_comment(cid)) == {"ok": True}
    assert (await tools.get_comment(cid))["code"] == "not_found"


@pytest.mark.asyncio
async def test_tool_errors_are_answers(tools, chapter):
    _, p = chapter
    bad = await tools.create_comment(title="t", content="x", from_paragraph_id=p[2], to_paragraph_id=p[0])
    assert bad["code"] == "invalid_range"
    assert (await tools.list_comments(source_id="nope", segment_slug="v1"))[0]["code"] == "segment_not_found"
    assert (await tools.update_comment(str(uuid.uuid4()), expected_version=1, to_paragraph_id=p[0]))["code"] == "invalid_range"


@pytest.mark.asyncio
async def test_tool_protocol_and_handoff(tools, chapter):
    src, p = chapter
    assert (await tools.get_protocol(src, "v1"))["protocol"] is None
    ok = await tools.append_to_protocol(src, "v1", "question", "Warum?", from_paragraph_id=p[0])
    assert ok["ok"]
    proto = await tools.get_protocol(src, "0")
    assert proto["segment_index"] == 0 and proto["entries"][0]["paragraphs"] == "Abs. 1"
    cid = (await tools.create_comment(title="t", content="x", from_paragraph_id=p[0]))["comment_id"]
    hid = repo.create_handoff(tools.get_engine(), USER, from_paragraph_id=p[0], comment_id=cid, user_question="Und?")["id"]
    h = await tools.get_handoff(hid)
    assert h["comment_id"] == cid and h["user_question"] == "Und?" and h["from_paragraph_id"] == p[0]


# ---------------------------------------------------------------------------
# Data takeover from the ragapp tables
# ---------------------------------------------------------------------------


def test_migrate_ragapp_comments(engine):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import migrate_ragapp_comments as mig

    src = f"src-{uuid.uuid4().hex[:8]}"
    p1 = _add_para(engine, 1, TEXTS[0], src=src, slug="kap-1")
    p2 = _add_para(engine, 2, TEXTS[1], src=src, slug="kap-1", fingerprint=False)
    gone = _add_para(engine, 3, TEXTS[2], src=src, slug="kap-1")
    _deprecate(engine, gone)
    _add_para(engine, 3, "Vorweg. " + TEXTS[2], src=src, slug="kap-1")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE app_notes (id text PRIMARY KEY, user_id uuid, paragraph_id text, source_id text,
                  content text, created_at timestamptz DEFAULT now(), updated_at timestamptz DEFAULT now(),
                  deleted_at timestamptz, segment_slug text, title text, text_type varchar, status varchar,
                  conversation_url text, version int, quote_exact text, created_by varchar);
                CREATE TABLE app_note_versions (id uuid PRIMARY KEY DEFAULT gen_random_uuid(), note_id text,
                  version int, title text, content text, status varchar, changed_by varchar,
                  created_at timestamptz DEFAULT now());
                CREATE TABLE app_bookmarks (id text PRIMARY KEY, user_id uuid, paragraph_id text, source_id text,
                  is_last_read boolean, is_manual boolean, created_at timestamptz DEFAULT now(),
                  updated_at timestamptz, deleted_at timestamptz, quote_exact text);
                CREATE TABLE protocols (id uuid PRIMARY KEY DEFAULT gen_random_uuid(), user_id uuid,
                  source_id text, segment_slug text);
                CREATE TABLE protocol_entries (id uuid PRIMARY KEY DEFAULT gen_random_uuid(), protocol_id uuid,
                  paragraph_id uuid, entry_type varchar, content text, conversation_url text,
                  created_at timestamptz DEFAULT now());
                """
            )
        )
        inserts = (
                """
                INSERT INTO app_notes (id, user_id, paragraph_id, source_id, content, title, text_type, status, version, created_by, segment_slug)
                VALUES ('n-para', CAST(:u AS uuid), :p1, :src, 'mit Absatz', 'A', 'note', 'final', 3, 'claude', NULL),
                       ('n-nofp', CAST(:u AS uuid), :p2, :src, 'ohne Fingerprint', 'B', 'note', 'draft', 1, 'user', NULL),
                       ('n-gone', CAST(:u AS uuid), :gone, :src, 'veralteter Absatz', 'C', 'note', 'draft', 1, 'user', NULL),
                       ('n-slug', CAST(:u AS uuid), NULL, :src, 'nur Kapitel', 'D', 'essay', 'draft', 1, 'user', 'kap-1'),
                       ('n-bad', CAST(:u AS uuid), 'kaputt', :src, 'kaputte ID', 'E', 'note', 'draft', 1, 'user', NULL),
                       ('n-del', CAST(:u AS uuid), NULL, :src, 'geloescht', 'F', 'note', 'draft', 1, 'user', NULL);
                UPDATE app_notes SET deleted_at = now() WHERE id = 'n-del';
                INSERT INTO app_note_versions (note_id, version, title, content, status, changed_by)
                VALUES ('n-para', 1, 'A', 'v1', 'draft', 'user'), ('n-para', 2, 'A', 'v2', 'draft', 'claude');
                INSERT INTO app_bookmarks (id, user_id, paragraph_id, source_id, is_last_read, is_manual)
                VALUES ('b1', CAST(:u AS uuid), :p1, :src, true, false), ('b2', CAST(:u AS uuid), 'x', :src, false, true);
                """
        )
        params = {"u": USER, "p1": p1, "p2": p2, "gone": gone, "src": src}
        for stmt in inserts.split(";"):
            if stmt.strip():
                conn.execute(text(stmt), {k: v for k, v in params.items() if f":{k}" in stmt})
        pr = conn.execute(
            text("INSERT INTO protocols (user_id, source_id, segment_slug) VALUES (CAST(:u AS uuid), :src, '0') RETURNING id"),
            {"u": USER, "src": src},
        ).scalar()
        conn.execute(
            text("INSERT INTO protocol_entries (protocol_id, paragraph_id, entry_type, content) VALUES (:pr, CAST(:p AS uuid), 'note', 'P')"),
            {"pr": pr, "p": p1},
        )
    try:
        with engine.connect() as conn:  # dry run
            trans = conn.begin()
            dry = mig.run(conn)
            trans.rollback()
        assert dry["comments"] == 5 and dry["bookmarks"] == 1 and dry["protocol_entries"] == 1
        with engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM rag_comments WHERE legacy_note_id LIKE 'n-%'")).scalar() == 0
        with engine.begin() as conn:
            first = mig.run(conn)
        with engine.begin() as conn:
            second = mig.run(conn)
        assert (first["comments"], first["comment_versions"], first["bookmarks"]) == (5, 2, 1)
        assert first["anchors_computed"] == 1 and first["reanchored"] >= 1
        assert (second["comments"], second["comment_versions"], second["bookmarks"], second["protocol_entries"]) == (0, 0, 0, 0)
        assert [r[0] for r in first["unresolved"]["notes_paragraph_not_found"]] == ["n-bad"]
        assert [r[0] for r in first["unresolved"]["bookmarks_paragraph_not_found"]] == ["b2"]
        with engine.connect() as conn:
            rows = {
                r.legacy_note_id: r
                for r in conn.execute(
                    text(
                        """
                        SELECT c.legacy_note_id, c.kind, c.text_type, c.status, c.version, c.created_by, c.segment_index,
                               c.anchor, c.anchor_status, pf.paragraph_number AS n
                        FROM rag_comments c LEFT JOIN rag_paragraphs pf ON pf.id = c.from_paragraph_id
                        WHERE c.source_id = :src
                        """
                    ),
                    {"src": src},
                )
            }
        assert rows["n-para"].status == "final" and rows["n-para"].version == 3 and rows["n-para"].created_by == "claude"
        assert rows["n-nofp"].anchor == paragraph_lemma_fingerprint(TEXTS[1])
        assert rows["n-gone"].anchor_status == "moved" and rows["n-gone"].n == 3
        assert rows["n-slug"].n is None and rows["n-slug"].segment_index == 0
        assert rows["bookmark:b1"].kind == "bookmark" and rows["bookmark:b1"].text_type == "last_read"
        assert "n-del" not in rows
    finally:
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE app_notes, app_note_versions, app_bookmarks, protocols, protocol_entries"))
