"""Add manuscripts and drawings JSONB to rag_lecture_catalog.

Keys come from steineroriginals catalog YAML via sync_lectures.ts.
MCP builds public URLs from these keys without reading the YAML at runtime.
"""
from __future__ import annotations

from alembic import op

revision = "0030_lecture_catalog_assets"
down_revision = "0029_paragraph_lemma_fp"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE rag_lecture_catalog
          ADD COLUMN IF NOT EXISTS manuscripts jsonb NOT NULL DEFAULT '[]'::jsonb
        """
    )
    op.execute(
        """
        ALTER TABLE rag_lecture_catalog
          ADD COLUMN IF NOT EXISTS drawings jsonb NOT NULL DEFAULT '[]'::jsonb
        """
    )


def downgrade() -> None:
    op.execute("ALTER TABLE rag_lecture_catalog DROP COLUMN IF EXISTS drawings")
    op.execute("ALTER TABLE rag_lecture_catalog DROP COLUMN IF EXISTS manuscripts")
