#!/usr/bin/env python3
"""Copy comments, bookmarks and protocols from the ragapp tables into rag_* (plan §4).

The ragapp tables (app_notes, app_note_versions, app_bookmarks, protocols,
protocol_entries) are only read, never changed. Running it again copies
nothing twice (legacy_* columns are unique, ON CONFLICT DO NOTHING).

- app_notes (not deleted)   -> rag_comments kind=comment, legacy_note_id = id
- app_note_versions         -> rag_comment_versions
- app_bookmarks (not deleted) -> rag_comments kind=bookmark,
  legacy_note_id = "bookmark:" + id, text_type = last_read | bookmark
- protocols + protocol_entries -> rag_protocol_entries (segment_slug -> segment_index)

A paragraph id becomes from = to with the paragraph's lemma fingerprint as
anchor. Unknown paragraphs: no range, source_id kept, listed in the report.
Paragraphs that are already deprecated go through rag_comments_reanchor.

Default is a dry run: everything runs in one transaction that is rolled back,
so the report shows exact numbers. --execute commits.

Usage:
  python scripts/migrate_ragapp_comments.py            # dry run against RAGRUN_POSTGRES_DSN
  python scripts/migrate_ragapp_comments.py --execute
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import Connection

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.db.session import get_engine  # noqa: E402
from app.services.lemma_fingerprint import paragraph_lemma_fingerprint  # noqa: E402

RAGAPP_TABLES = ("app_notes", "app_note_versions", "app_bookmarks", "protocols", "protocol_entries")
EMPTY_ANCHOR = '{"head": [], "tail": []}'

# Paragraph join: only real UUIDs, so a bad text id never breaks the cast.
_PARA_JOIN = """
    LEFT JOIN rag_paragraphs p
      ON p.id = CASE WHEN {col} ~* '^[0-9a-f]{{8}}-[0-9a-f]{{4}}-[0-9a-f]{{4}}-[0-9a-f]{{4}}-[0-9a-f]{{12}}$'
                     THEN CAST({col} AS uuid) END
"""

# Segment of a note without paragraph: slug, else numeric index.
_SEG_JOIN = """
    LEFT JOIN LATERAL (
      SELECT rp.segment_index FROM rag_paragraphs rp
      WHERE rp.source_id = {src} AND rp.deprecated_at IS NULL
        AND (rp.segment_slug = {slug}
             OR rp.segment_index = CASE WHEN {slug} ~ '^[0-9]+$' THEN CAST({slug} AS integer) END)
      ORDER BY (rp.segment_slug = {slug}) DESC
      LIMIT 1
    ) seg ON true
"""


def _existing(conn: Connection) -> set[str]:
    rows = conn.execute(
        text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' AND table_name = ANY(:t)"),
        {"t": list(RAGAPP_TABLES)},
    ).scalars()
    return set(rows)


def copy_notes(conn: Connection) -> int:
    return conn.execute(
        text(
            f"""
            INSERT INTO rag_comments
              (user_id, kind, title, content, text_type, status, version, source_id, segment_index,
               from_paragraph_id, to_paragraph_id, anchor, quote, conversation_url, created_by,
               created_at, updated_at, legacy_note_id)
            SELECT n.user_id, 'comment', n.title, coalesce(n.content, ''),
                   coalesce(nullif(n.text_type, ''), 'note'),
                   CASE WHEN n.status IN ('draft', 'final') THEN n.status ELSE 'draft' END,
                   greatest(coalesce(n.version, 1), 1),
                   coalesce(p.source_id, n.source_id),
                   coalesce(p.segment_index, seg.segment_index),
                   p.id, p.id,
                   CASE WHEN p.id IS NULL THEN NULL ELSE coalesce(p.lemma_fingerprint, CAST(:empty AS jsonb)) END,
                   nullif(n.quote_exact, ''), nullif(n.conversation_url, ''),
                   CASE WHEN n.created_by = 'claude' THEN 'claude' ELSE 'user' END,
                   n.created_at, coalesce(n.updated_at, n.created_at), n.id
            FROM app_notes n
            {_PARA_JOIN.format(col="n.paragraph_id")}
            {_SEG_JOIN.format(src="n.source_id", slug="n.segment_slug")}
            WHERE n.deleted_at IS NULL
            ON CONFLICT (legacy_note_id) DO NOTHING
            """
        ),
        {"empty": EMPTY_ANCHOR},
    ).rowcount


def copy_versions(conn: Connection) -> int:
    return conn.execute(
        text(
            """
            INSERT INTO rag_comment_versions (comment_id, version, title, content, status, changed_by, created_at)
            SELECT c.id, v.version, v.title, coalesce(v.content, ''), v.status,
                   CASE WHEN v.changed_by = 'claude' THEN 'claude' ELSE 'user' END, v.created_at
            FROM app_note_versions v
            JOIN rag_comments c ON c.legacy_note_id = v.note_id
            ON CONFLICT (comment_id, version) DO NOTHING
            """
        )
    ).rowcount


def copy_bookmarks(conn: Connection) -> int:
    return conn.execute(
        text(
            f"""
            INSERT INTO rag_comments
              (user_id, kind, content, text_type, source_id, segment_index,
               from_paragraph_id, to_paragraph_id, anchor, quote, created_at, updated_at, legacy_note_id)
            SELECT b.user_id, 'bookmark', '',
                   CASE WHEN b.is_last_read THEN 'last_read' ELSE 'bookmark' END,
                   p.source_id, p.segment_index, p.id, p.id,
                   coalesce(p.lemma_fingerprint, CAST(:empty AS jsonb)),
                   nullif(b.quote_exact, ''), b.created_at, coalesce(b.updated_at, b.created_at),
                   'bookmark:' || b.id
            FROM app_bookmarks b
            {_PARA_JOIN.format(col="b.paragraph_id")}
            WHERE b.deleted_at IS NULL AND p.id IS NOT NULL
            ON CONFLICT (legacy_note_id) DO NOTHING
            """
        ),
        {"empty": EMPTY_ANCHOR},
    ).rowcount


def copy_protocols(conn: Connection) -> int:
    return conn.execute(
        text(
            f"""
            INSERT INTO rag_protocol_entries
              (user_id, source_id, segment_index, entry_type, content,
               from_paragraph_id, to_paragraph_id, anchor, conversation_url, created_at, legacy_entry_id)
            SELECT pr.user_id, pr.source_id, coalesce(p.segment_index, seg.segment_index),
                   e.entry_type, coalesce(e.content, ''),
                   p.id, p.id,
                   CASE WHEN p.id IS NULL THEN NULL ELSE coalesce(p.lemma_fingerprint, CAST(:empty AS jsonb)) END,
                   nullif(e.conversation_url, ''), e.created_at, e.id
            FROM protocol_entries e
            JOIN protocols pr ON pr.id = e.protocol_id
            {_PARA_JOIN.format(col="e.paragraph_id::text")}
            {_SEG_JOIN.format(src="pr.source_id", slug="pr.segment_slug")}
            WHERE coalesce(p.segment_index, seg.segment_index) IS NOT NULL
            ON CONFLICT (legacy_entry_id) DO NOTHING
            """
        ),
        {"empty": EMPTY_ANCHOR},
    ).rowcount


def fill_missing_anchors(conn: Connection) -> int:
    """Paragraphs without a stored fingerprint: compute it like ragprep does."""
    fixed = 0
    for table in ("rag_comments", "rag_protocol_entries"):
        rows = conn.execute(
            text(
                f"""
                SELECT t.id::text, pf.text_raw AS ftext, pt.text_raw AS ttext
                FROM {table} t
                JOIN rag_paragraphs pf ON pf.id = t.from_paragraph_id
                JOIN rag_paragraphs pt ON pt.id = t.to_paragraph_id
                WHERE jsonb_array_length(coalesce(t.anchor -> 'head', '[]'::jsonb)) = 0
                """
            )
        ).all()
        for rid, ftext, ttext in rows:
            anchor = {
                "head": paragraph_lemma_fingerprint(ftext)["head"],
                "tail": paragraph_lemma_fingerprint(ttext)["tail"],
            }
            conn.execute(
                text(f"UPDATE {table} SET anchor = CAST(:a AS jsonb) WHERE id = CAST(:id AS uuid)"),
                {"a": json.dumps(anchor, ensure_ascii=False), "id": rid},
            )
            fixed += 1
    return fixed


def report_unresolved(conn: Connection, tables: set[str]) -> dict[str, list]:
    out: dict[str, list] = {}
    if "app_notes" in tables:
        out["notes_paragraph_not_found"] = conn.execute(
            text(
                f"""
                SELECT n.id, n.paragraph_id FROM app_notes n
                {_PARA_JOIN.format(col="n.paragraph_id")}
                WHERE n.deleted_at IS NULL AND n.paragraph_id IS NOT NULL AND p.id IS NULL
                """
            )
        ).all()
    if "app_bookmarks" in tables:
        out["bookmarks_paragraph_not_found"] = conn.execute(
            text(
                f"""
                SELECT b.id, b.paragraph_id FROM app_bookmarks b
                {_PARA_JOIN.format(col="b.paragraph_id")}
                WHERE b.deleted_at IS NULL AND p.id IS NULL
                """
            )
        ).all()
    if "protocol_entries" in tables and "protocols" in tables:
        out["protocol_entries_segment_not_found"] = conn.execute(
            text(
                f"""
                SELECT e.id::text, pr.source_id, pr.segment_slug FROM protocol_entries e
                JOIN protocols pr ON pr.id = e.protocol_id
                {_PARA_JOIN.format(col="e.paragraph_id::text")}
                {_SEG_JOIN.format(src="pr.source_id", slug="pr.segment_slug")}
                WHERE coalesce(p.segment_index, seg.segment_index) IS NULL
                """
            )
        ).all()
    return out


def run(conn: Connection) -> dict[str, object]:
    tables = _existing(conn)
    counts: dict[str, object] = {"ragapp_tables": sorted(tables)}
    if "app_notes" in tables:
        counts["comments"] = copy_notes(conn)
        if "app_note_versions" in tables:
            counts["comment_versions"] = copy_versions(conn)
    if "app_bookmarks" in tables:
        counts["bookmarks"] = copy_bookmarks(conn)
    if "protocols" in tables and "protocol_entries" in tables:
        counts["protocol_entries"] = copy_protocols(conn)
    counts["anchors_computed"] = fill_missing_anchors(conn)
    counts["reanchored"] = conn.execute(text("SELECT rag_comments_reanchor(NULL)")).scalar()
    counts["unresolved"] = {k: [list(map(str, r)) for r in v] for k, v in report_unresolved(conn, tables).items()}
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true", help="commit (default: dry run, rolled back)")
    args = parser.parse_args()
    engine = get_engine()
    print(f"database: {engine.url.host}/{engine.url.database}")
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            counts = run(conn)
        except Exception:
            trans.rollback()
            raise
        if args.execute:
            trans.commit()
        else:
            trans.rollback()
    print(json.dumps(counts, indent=2, ensure_ascii=False))
    print("committed" if args.execute else "dry run: rolled back, nothing written (use --execute)")


if __name__ == "__main__":
    main()
