"""Web sign-in through the MCP connector (plan suche-lesen-web §2, step 9).

Claude (or another MCP client) calls the tool web_login; it creates a one-time
code for the connector's user and returns a link into the web app. The web app
exchanges the code for a session token (30 days). Only hashes are stored.
"""
from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

from sqlalchemy import text
from sqlalchemy.engine import Engine

CODE_MINUTES = 10
SESSION_DAYS = 30


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def safe_return_path(path: str | None) -> str | None:
    """Only same-site paths (no scheme, no //host), at most 500 characters."""
    p = (path or "").strip()
    if not p.startswith("/") or p.startswith("//") or "\\" in p or len(p) > 500:
        return None
    return p


def client_display_name(client_name: str | None, client_kind: str | None) -> str:
    kind = (client_kind or "").lower()
    name = (client_name or "").strip()
    if "claude" in kind or "claude" in name.lower():
        return "Claude"
    if "chatgpt" in kind or "openai" in kind or "chatgpt" in name.lower():
        return "ChatGPT"
    return name or "Claude"


def login_url(base: str, code: str, return_path: str | None) -> str:
    url = f"{base.rstrip('/')}/anmelden/link?c={quote(code, safe='')}"
    rp = safe_return_path(return_path)
    return url + (f"&r={quote(rp, safe='')}" if rp else "")


def create_code(
    engine: Engine,
    *,
    user_id: str,
    client_name: str | None,
    return_path: str | None,
) -> tuple[str, datetime]:
    code = secrets.token_urlsafe(24)
    expires = datetime.now(timezone.utc) + timedelta(minutes=CODE_MINUTES)
    with engine.begin() as conn:
        email = conn.execute(
            text("SELECT email FROM auth.users WHERE id = CAST(:uid AS uuid)"), {"uid": user_id}
        ).scalar()
        conn.execute(
            text(
                """
                INSERT INTO rag_web_login_codes (code_hash, user_id, email, client_name, return_path, expires_at)
                VALUES (:h, CAST(:uid AS uuid), :email, :client, :rp, :exp)
                """
            ),
            {"h": _hash(code), "uid": user_id, "email": email, "client": client_name,
             "rp": safe_return_path(return_path), "exp": expires},
        )
        # Housekeeping: drop codes and sessions that ended more than a day ago.
        conn.execute(text("DELETE FROM rag_web_login_codes WHERE expires_at < now() - interval '1 day'"))
        conn.execute(text("DELETE FROM rag_web_sessions WHERE expires_at < now() - interval '1 day'"))
    return code, expires


def exchange_code(engine: Engine, code: str) -> dict[str, Any] | None:
    """Use a code once; return a new session, or None if unknown, used or expired."""
    c = (code or "").strip()
    if not c or len(c) > 100:
        return None
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                UPDATE rag_web_login_codes SET used_at = now()
                WHERE code_hash = :h AND used_at IS NULL AND expires_at > now()
                RETURNING user_id::text AS user_id, email, client_name, return_path
                """
            ),
            {"h": _hash(c)},
        ).mappings().first()
        if row is None:
            return None
        conn.execute(
            text(
                """
                INSERT INTO rag_web_sessions (token_hash, user_id, email, client_name, expires_at)
                VALUES (:h, CAST(:uid AS uuid), :email, :client, :exp)
                """
            ),
            {"h": _hash(token), "uid": row["user_id"], "email": row["email"],
             "client": row["client_name"], "exp": expires},
        )
    return {
        "token": token,
        "expires_at": expires.isoformat(),
        "user_id": row["user_id"],
        "email": row["email"],
        "client_name": row["client_name"],
        "return_path": row["return_path"],
    }


def session_user(engine: Engine, token: str) -> dict[str, Any] | None:
    t = (token or "").strip()
    if not t or len(t) > 200:
        return None
    with engine.begin() as conn:
        return conn.execute(
            text(
                """
                UPDATE rag_web_sessions SET last_used_at = now()
                WHERE token_hash = :h AND revoked_at IS NULL AND expires_at > now()
                RETURNING user_id::text AS user_id, email, client_name
                """
            ),
            {"h": _hash(t)},
        ).mappings().first()


def revoke_session(engine: Engine, token: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE rag_web_sessions SET revoked_at = now() WHERE token_hash = :h AND revoked_at IS NULL"),
            {"h": _hash((token or "").strip())},
        )
