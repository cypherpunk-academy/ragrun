"""Repair rag_paragraphs when 0023 was stamped without its DDL.

Some databases reached 0028 with text primary keys and no lemma_fingerprint.
Production already has UUID ids, the fingerprint column, and the natural key.
This migration only fills those gaps. It does not truncate paragraphs or chunks.
"""
from __future__ import annotations

from alembic import op

revision = "0029_paragraph_lemma_fp"
down_revision = "0028_enable_rls_server_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE rag_paragraphs
          ADD COLUMN IF NOT EXISTS lemma_fingerprint JSONB
        """
    )
    op.execute("ALTER TABLE rag_paragraphs ALTER COLUMN id DROP DEFAULT")
    op.execute(
        """
        DO $$
        BEGIN
          IF EXISTS (
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'rag_paragraphs'
              AND column_name = 'id'
              AND udt_name <> 'uuid'
          ) THEN
            ALTER TABLE rag_paragraphs
              ALTER COLUMN id TYPE uuid USING id::uuid;
          END IF;
        END $$;
        """
    )
    op.execute(
        "ALTER TABLE rag_paragraphs ALTER COLUMN id SET DEFAULT gen_random_uuid()"
    )
    op.execute(
        """
        DO $$
        BEGIN
          IF EXISTS (
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'app_paragraph_chunk'
              AND column_name = 'paragraph_id'
              AND udt_name <> 'uuid'
          ) THEN
            ALTER TABLE app_paragraph_chunk
              ALTER COLUMN paragraph_id TYPE uuid USING paragraph_id::uuid;
          END IF;
        END $$;
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS rag_paragraphs_natural_key
          ON rag_paragraphs (source_id, segment_slug, paragraph_number)
          WHERE deprecated_at IS NULL
        """
    )


def downgrade() -> None:
    # No-op: production already had this shape before 0029, so reversing it
    # would drop a live column and turn UUID keys back into text.
    pass
