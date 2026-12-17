"""MCP query log: one row per search_corpus call, one row per returned hit.

Plan suche-lesen-web §9. Only search_corpus is logged (not search_ga). The
user is stored as a salted SHA-256 hash, never in clear text. Server-only
tables: RLS on, no policies, no Data API grants (like 0028).
"""
from __future__ import annotations

from alembic import op

revision = "0031_mcp_query_log"
down_revision = "0030_lecture_catalog_assets"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS mcp_queries (
          query_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
          created_at  timestamptz NOT NULL DEFAULT now(),
          user_hash   text NOT NULL,
          assistant   text NOT NULL,
          tool_name   text NOT NULL,
          args        jsonb NOT NULL DEFAULT '{}'::jsonb,
          query_text  text,
          model       text,
          client      text,
          collection  text,
          k           integer,
          latency_ms  integer
        )
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS mcp_query_hits (
          hit_id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
          query_id          uuid NOT NULL REFERENCES mcp_queries(query_id) ON DELETE CASCADE,
          rank              integer NOT NULL,
          hit_kind          text NOT NULL,
          chunk_type        text,
          chunk_id          text,
          source_id         text,
          series            text,
          paragraph_id      uuid,
          paragraph_number  integer,
          score             double precision,
          source_title      text,
          segment_title     text,
          zitierform        text,
          return_url        text,
          selected          boolean NOT NULL DEFAULT true
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_mcp_queries_assistant_created "
        "ON mcp_queries (assistant, created_at)"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_mcp_query_hits_query ON mcp_query_hits (query_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_mcp_query_hits_source ON mcp_query_hits (source_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_mcp_query_hits_chunk ON mcp_query_hits (chunk_id)")
    for table in ("mcp_queries", "mcp_query_hits"):
        op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"""
            DO $$ BEGIN
              REVOKE ALL ON TABLE public.{table} FROM anon, authenticated;
            EXCEPTION WHEN undefined_object THEN NULL;
            END $$;
            """
        )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS mcp_query_hits")
    op.execute("DROP TABLE IF EXISTS mcp_queries")
