"""Sign in to the web reader through Claude (plan suche-lesen-web §2, step 9).

The MCP tool web_login creates a one-time code for the connector's user; the
link it returns opens the web app, which exchanges the code for a web session.
No e-mail sign-in in the web.

- rag_web_login_codes: one-time codes (sha256 stored), 10 minutes, used once.
- rag_web_sessions: web sessions (sha256 of the bearer token), 30 days,
  revoked on sign-out.

Server-only tables: RLS on, no policies, no Data API grants (like 0032).
"""
from __future__ import annotations

from alembic import op

revision = "0033_web_login"
down_revision = "0032_rag_comments"
branch_labels = None
depends_on = None

_TABLES = ("rag_web_login_codes", "rag_web_sessions")


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_web_login_codes (
          code_hash    text PRIMARY KEY,
          user_id      uuid NOT NULL,
          email        text,
          client_name  text,
          return_path  text,
          created_at   timestamptz NOT NULL DEFAULT now(),
          expires_at   timestamptz NOT NULL,
          used_at      timestamptz
        )
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_rag_web_login_codes_expires ON rag_web_login_codes (expires_at)")
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_web_sessions (
          token_hash    text PRIMARY KEY,
          user_id       uuid NOT NULL,
          email         text,
          client_name   text,
          created_at    timestamptz NOT NULL DEFAULT now(),
          expires_at    timestamptz NOT NULL,
          last_used_at  timestamptz,
          revoked_at    timestamptz
        )
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_rag_web_sessions_user ON rag_web_sessions (user_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_rag_web_sessions_expires ON rag_web_sessions (expires_at)")
    for table in _TABLES:
        op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"""
            DO $$ BEGIN
              REVOKE ALL ON TABLE public.{table} FROM anon, authenticated;
            EXCEPTION WHEN undefined_object THEN NULL; END $$
            """
        )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS rag_web_sessions")
    op.execute("DROP TABLE IF EXISTS rag_web_login_codes")
