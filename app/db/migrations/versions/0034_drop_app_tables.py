"""Drop the tables of the discontinued ragapp (plan suche-lesen-web §4).

The Expo app is gone; comments, protocol and handoffs live in rag_* tables
(0032), the web reader signs in through Claude (0033).

- App notes, bookmarks, protocols, handoffs: created by ragapp's own Supabase
  migrations, emptied on 2026-12-16 in all environments.
- App chat: rag_talks, rag_turns, rag_references (0010 ff.). Deleted with
  their rows on the user's decision of 2026-12-17.

rag_usage keeps its turn_id/talk_id columns (old rows); foreign keys to the
dropped tables go first. Not reversible: downgrade does nothing.
"""
from __future__ import annotations

from alembic import op

revision = "0034_drop_app_tables"
down_revision = "0033_web_login"
branch_labels = None
depends_on = None

# Children before parents.
_EMPTY_APP_TABLES = ("app_note_versions", "app_notes", "app_bookmarks", "protocol_entries", "protocols", "handoffs")
_CHAT_TABLES = ("rag_references", "rag_turns", "rag_talks")


def upgrade() -> None:
    # Guard: the ragapp tables were emptied on purpose; stop if anything came back.
    for table in _EMPTY_APP_TABLES:
        op.execute(
            f"""
            DO $$ BEGIN
              IF to_regclass('public.{table}') IS NOT NULL
                 AND EXISTS (SELECT 1 FROM public.{table} LIMIT 1) THEN
                RAISE EXCEPTION 'public.{table} is not empty; refusing to drop it';
              END IF;
            END $$
            """
        )
    # Foreign keys from tables we keep (e.g. rag_usage) to the chat tables.
    op.execute(
        """
        DO $$ DECLARE r record; BEGIN
          FOR r IN
            SELECT con.conname, rel.relname
            FROM pg_constraint con
            JOIN pg_class rel ON rel.oid = con.conrelid
            JOIN pg_class ref ON ref.oid = con.confrelid
            JOIN pg_namespace n ON n.oid = rel.relnamespace
            WHERE con.contype = 'f' AND n.nspname = 'public'
              AND ref.relname IN ('rag_talks', 'rag_turns', 'rag_references')
              AND rel.relname NOT IN ('rag_talks', 'rag_turns', 'rag_references')
          LOOP
            EXECUTE format('ALTER TABLE public.%I DROP CONSTRAINT %I', r.relname, r.conname);
          END LOOP;
        END $$
        """
    )
    for table in _CHAT_TABLES + _EMPTY_APP_TABLES:
        # No CASCADE: anything else that still depends on these tables should fail loudly.
        op.execute(f"DROP TABLE IF EXISTS public.{table}")


def downgrade() -> None:
    # The app is discontinued; the tables and their data are not restored.
    pass
