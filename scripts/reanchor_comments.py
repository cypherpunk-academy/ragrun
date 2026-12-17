#!/usr/bin/env python3
"""Re-anchor comments and protocol entries after a new paragraph cut (plan §4).

Calls rag_comments_reanchor: every comment whose from/to paragraph is
deprecated is moved to the active paragraph with the same head/tail lemmas
(anchor_status=moved), or marked lost. ragprep calls the same function at
the end of a paragraph ingest; this script is for reruns and checks.

Usage:
  python scripts/reanchor_comments.py                 # all sources, dry run
  python scripts/reanchor_comments.py --source-id X --execute
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.db.session import get_engine  # noqa: E402

_STATUS = """
    SELECT anchor_status, count(*) FROM (
      SELECT anchor_status, from_paragraph_id, source_id FROM rag_comments WHERE deleted_at IS NULL
      UNION ALL
      SELECT anchor_status, from_paragraph_id, source_id FROM rag_protocol_entries
    ) t
    WHERE from_paragraph_id IS NOT NULL AND (CAST(:sid AS text) IS NULL OR source_id = :sid)
    GROUP BY anchor_status ORDER BY anchor_status
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source-id", default=None)
    parser.add_argument("--execute", action="store_true", help="commit (default: dry run, rolled back)")
    args = parser.parse_args()
    engine = get_engine()
    print(f"database: {engine.url.host}/{engine.url.database}")
    with engine.connect() as conn:
        trans = conn.begin()
        touched = conn.execute(text("SELECT rag_comments_reanchor(:sid)"), {"sid": args.source_id}).scalar()
        status = dict(conn.execute(text(_STATUS), {"sid": args.source_id}).all())
        (trans.commit if args.execute else trans.rollback)()
    print(f"touched: {touched}")
    print("anchor_status:", status)
    print("committed" if args.execute else "dry run: rolled back (use --execute)")


if __name__ == "__main__":
    main()
