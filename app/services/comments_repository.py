"""Comments, protocol entries and handoffs in ragrun's own tables (plan §4).

Shared by the MCP tools and the web REST routes. Every query is filtered by
``user_id``; the tables have RLS without policies, so only ragrun reads them.

Paragraph references are always a contiguous range: ``from_paragraph_id`` to
``to_paragraph_id`` (equal for one paragraph), in the same chapter/lecture.
The server sets ``anchor`` = head lemmas of the first and tail lemmas of the
last paragraph, taken from ``rag_paragraphs.lemma_fingerprint``.
"""
from __future__ import annotations

import json
import re
import secrets
from collections.abc import Mapping
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from app.services.lemma_fingerprint import paragraph_lemma_fingerprint, range_anchor

UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
KINDS = ("comment", "bookmark")
STATUSES = ("draft", "final")
CREATORS = ("user", "claude")
HANDOFF_ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"
UNSET: Any = object()

_COMMENT_COLS = """
    c.id::text AS id, c.kind, c.title, c.content, c.text_type, c.status, c.version,
    c.source_id, c.segment_index,
    c.from_paragraph_id::text AS from_paragraph_id, c.to_paragraph_id::text AS to_paragraph_id,
    pf.paragraph_number AS from_paragraph_number, pt.paragraph_number AS to_paragraph_number,
    c.anchor_status, c.quote, c.conversation_url, c.created_by,
    c.created_at, c.updated_at
"""
_COMMENT_FROM = """
    FROM rag_comments c
    LEFT JOIN rag_paragraphs pf ON pf.id = c.from_paragraph_id
    LEFT JOIN rag_paragraphs pt ON pt.id = c.to_paragraph_id
"""


class CommentError(ValueError):
    """Validation error with a stable code for MCP/REST answers."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict[str, Any]:
        return {"error": self.message, "code": self.code}


def is_uuid(value: str | None) -> bool:
    return bool(value) and bool(UUID_RE.match(str(value).strip()))


# ---------------------------------------------------------------------------
# Paragraph range
# ---------------------------------------------------------------------------


def resolve_range(conn: Connection, from_paragraph_id: str | None, to_paragraph_id: str | None) -> dict[str, Any] | None:
    """Check a paragraph range and build its anchor.

    ``to`` defaults to ``from``. Both must be active paragraphs of the same
    chapter/lecture with from <= to. Returns None when no paragraph is given.
    """
    fid = (from_paragraph_id or "").strip()
    tid = (to_paragraph_id or "").strip() or fid
    if not fid:
        if tid:
            raise CommentError("invalid_range", "to_paragraph_id needs from_paragraph_id")
        return None
    if not is_uuid(fid) or not is_uuid(tid):
        raise CommentError("invalid_paragraph_id", "paragraph ids must be UUIDs")
    rows = conn.execute(
        text(
            """
            SELECT id::text AS id, source_id, segment_index, segment_slug, paragraph_number,
                   text_raw, lemma_fingerprint, deprecated_at
            FROM rag_paragraphs
            WHERE id IN (CAST(:f AS uuid), CAST(:t AS uuid))
            """
        ),
        {"f": fid, "t": tid},
    ).mappings().all()
    by_id = {r["id"]: r for r in rows}
    first, last = by_id.get(fid.lower()), by_id.get(tid.lower())
    if first is None or last is None:
        raise CommentError("paragraph_not_found", "paragraph not found")
    if first["deprecated_at"] is not None or last["deprecated_at"] is not None:
        raise CommentError("paragraph_deprecated", "paragraph is outdated; read the passage again")
    if first["source_id"] != last["source_id"] or first["segment_index"] != last["segment_index"]:
        raise CommentError("invalid_range", "from and to paragraph must be in the same chapter or lecture")
    if int(first["paragraph_number"]) > int(last["paragraph_number"]):
        raise CommentError("invalid_range", "from paragraph must not come after to paragraph")
    return {
        "source_id": first["source_id"],
        "segment_index": first["segment_index"],
        "from_paragraph_id": first["id"],
        "to_paragraph_id": last["id"],
        "anchor": range_anchor(_fingerprint(first), _fingerprint(last)),
    }


def _fingerprint(row: Mapping[str, Any]) -> dict[str, list[str]]:
    fp = row.get("lemma_fingerprint")
    if isinstance(fp, str):
        try:
            fp = json.loads(fp)
        except ValueError:
            fp = None
    if isinstance(fp, Mapping) and fp.get("head"):
        return {"head": list(fp.get("head") or []), "tail": list(fp.get("tail") or [])}
    return dict(paragraph_lemma_fingerprint(row.get("text_raw")))


def _range_params(rng: Mapping[str, Any] | None) -> dict[str, Any]:
    if rng is None:
        return {"from": None, "to": None, "anchor": None}
    return {
        "from": rng["from_paragraph_id"],
        "to": rng["to_paragraph_id"],
        "anchor": json.dumps(rng["anchor"], ensure_ascii=False),
    }


# ---------------------------------------------------------------------------
# Comments
# ---------------------------------------------------------------------------


def create_comment(
    engine: Engine,
    user_id: str,
    *,
    content: str,
    title: str | None = None,
    kind: str = "comment",
    text_type: str = "note",
    from_paragraph_id: str | None = None,
    to_paragraph_id: str | None = None,
    source_id: str | None = None,
    segment_index: int | None = None,
    quote: str | None = None,
    conversation_url: str | None = None,
    created_by: str = "user",
) -> dict[str, Any]:
    if kind not in KINDS:
        raise CommentError("invalid_kind", f"kind must be one of {', '.join(KINDS)}")
    if created_by not in CREATORS:
        raise CommentError("invalid_created_by", "created_by must be user or claude")
    with engine.begin() as conn:
        rng = resolve_range(conn, from_paragraph_id, to_paragraph_id)
        if kind == "bookmark" and (rng is None or rng["from_paragraph_id"] != rng["to_paragraph_id"]):
            raise CommentError("invalid_range", "a bookmark needs exactly one paragraph")
        sid = rng["source_id"] if rng else ((source_id or "").strip() or None)
        seg = rng["segment_index"] if rng else segment_index
        row = conn.execute(
            text(
                """
                INSERT INTO rag_comments
                  (user_id, kind, title, content, text_type, source_id, segment_index,
                   from_paragraph_id, to_paragraph_id, anchor, quote, conversation_url, created_by)
                VALUES
                  (CAST(:uid AS uuid), :kind, :title, :content, :ttype, :sid, :seg,
                   CAST(:from AS uuid), CAST(:to AS uuid), CAST(:anchor AS jsonb), :quote, :conv, :by)
                RETURNING id::text AS id, version
                """
            ),
            {
                "uid": user_id,
                "kind": kind,
                "title": (title or "").strip() or None,
                "content": content or "",
                "ttype": (text_type or "").strip() or "note",
                "sid": sid,
                "seg": seg,
                "quote": (quote or "").strip() or None,
                "conv": (conversation_url or "").strip() or None,
                "by": created_by,
                **_range_params(rng),
            },
        ).mappings().one()
    return {"ok": True, "id": row["id"], "version": row["version"]}


def get_comment(engine: Engine, user_id: str, comment_id: str) -> dict[str, Any] | None:
    if not is_uuid(comment_id):
        return None
    with engine.connect() as conn:
        row = conn.execute(
            text(
                f"SELECT {_COMMENT_COLS} {_COMMENT_FROM} "
                "WHERE c.id = CAST(:id AS uuid) AND c.user_id = CAST(:uid AS uuid) AND c.deleted_at IS NULL"
            ),
            {"id": comment_id.strip(), "uid": user_id},
        ).mappings().first()
    return dict(row) if row else None


def list_comments(
    engine: Engine,
    user_id: str,
    *,
    kind: str | None = None,
    source_id: str | None = None,
    segment_index: int | None = None,
    text_type: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    clauses = ["c.user_id = CAST(:uid AS uuid)", "c.deleted_at IS NULL"]
    params: dict[str, Any] = {"uid": user_id, "lim": max(1, min(int(limit), 200))}
    if kind:
        clauses.append("c.kind = :kind")
        params["kind"] = kind
    if source_id:
        clauses.append("c.source_id = :sid")
        params["sid"] = source_id
    if segment_index is not None:
        clauses.append("c.segment_index = :seg")
        params["seg"] = int(segment_index)
    if text_type:
        clauses.append("c.text_type = :ttype")
        params["ttype"] = text_type
    order = (
        "pf.paragraph_number NULLS FIRST, c.created_at"
        if segment_index is not None
        else "c.updated_at DESC"
    )
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                f"SELECT {_COMMENT_COLS} {_COMMENT_FROM} WHERE {' AND '.join(clauses)} "
                f"ORDER BY {order} LIMIT :lim"
            ),
            params,
        ).mappings().all()
    return [dict(r) for r in rows]


def update_comment(
    engine: Engine,
    user_id: str,
    comment_id: str,
    *,
    expected_version: int,
    content: Any = UNSET,
    title: Any = UNSET,
    status: Any = UNSET,
    paragraphs: Any = UNSET,
    changed_by: str = "user",
) -> dict[str, Any]:
    """Save with optimistic locking. The previous state goes to rag_comment_versions.

    ``paragraphs``: UNSET keeps the range, None removes it,
    ``(from_id, to_id)`` sets a new one.
    """
    if not is_uuid(comment_id):
        return {"error": "comment not found", "code": "not_found"}
    if status is not UNSET and status not in STATUSES:
        raise CommentError("invalid_status", "status must be draft or final")
    if changed_by not in CREATORS:
        raise CommentError("invalid_created_by", "changed_by must be user or claude")
    with engine.begin() as conn:
        cur = conn.execute(
            text(
                """
                SELECT id::text AS id, kind, title, content, status, version
                FROM rag_comments
                WHERE id = CAST(:id AS uuid) AND user_id = CAST(:uid AS uuid) AND deleted_at IS NULL
                FOR UPDATE
                """
            ),
            {"id": comment_id.strip(), "uid": user_id},
        ).mappings().first()
        if cur is None:
            return {"error": "comment not found", "code": "not_found"}
        if int(cur["version"]) != int(expected_version):
            return {
                "error": "conflict",
                "code": "conflict",
                "current_version": cur["version"],
                "current_content": cur["content"],
                "current_title": cur["title"],
            }
        sets = ["version = version + 1", "updated_at = now()"]
        params: dict[str, Any] = {"id": cur["id"]}
        if content is not UNSET:
            sets.append("content = :content")
            params["content"] = content or ""
        if title is not UNSET:
            sets.append("title = :title")
            params["title"] = (title or "").strip() or None
        if status is not UNSET:
            sets.append("status = :status")
            params["status"] = status
        if paragraphs is not UNSET:
            pair = paragraphs if paragraphs is not None else (None, None)
            rng = resolve_range(conn, pair[0], pair[1])
            if cur["kind"] == "bookmark" and (rng is None or rng["from_paragraph_id"] != rng["to_paragraph_id"]):
                raise CommentError("invalid_range", "a bookmark needs exactly one paragraph")
            sets += [
                "from_paragraph_id = CAST(:from AS uuid)",
                "to_paragraph_id = CAST(:to AS uuid)",
                "anchor = CAST(:anchor AS jsonb)",
                "anchor_status = 'ok'",
            ]
            params.update(_range_params(rng))
            if rng is not None:
                sets += ["source_id = :sid", "segment_index = :seg"]
                params.update({"sid": rng["source_id"], "seg": rng["segment_index"]})
        conn.execute(
            text(
                """
                INSERT INTO rag_comment_versions (comment_id, version, title, content, status, changed_by)
                VALUES (CAST(:id AS uuid), :v, :t, :c, :s, :by)
                """
            ),
            {"id": cur["id"], "v": cur["version"], "t": cur["title"], "c": cur["content"], "s": cur["status"], "by": changed_by},
        )
        conn.execute(text(f"UPDATE rag_comments SET {', '.join(sets)} WHERE id = CAST(:id AS uuid)"), params)
    return {"ok": True, "new_version": int(cur["version"]) + 1}


def delete_comment(engine: Engine, user_id: str, comment_id: str) -> dict[str, Any]:
    if not is_uuid(comment_id):
        return {"error": "comment not found", "code": "not_found"}
    with engine.begin() as conn:
        n = conn.execute(
            text(
                """
                UPDATE rag_comments SET deleted_at = now(), updated_at = now()
                WHERE id = CAST(:id AS uuid) AND user_id = CAST(:uid AS uuid) AND deleted_at IS NULL
                """
            ),
            {"id": comment_id.strip(), "uid": user_id},
        ).rowcount
    return {"ok": True} if n else {"error": "comment not found", "code": "not_found"}


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


def list_protocol(engine: Engine, user_id: str, source_id: str, segment_index: int) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT e.id::text AS entry_id, e.entry_type, e.content, e.conversation_url, e.created_at,
                       e.from_paragraph_id::text AS from_paragraph_id, e.to_paragraph_id::text AS to_paragraph_id,
                       pf.paragraph_number AS from_paragraph_number, pt.paragraph_number AS to_paragraph_number,
                       e.anchor_status
                FROM rag_protocol_entries e
                LEFT JOIN rag_paragraphs pf ON pf.id = e.from_paragraph_id
                LEFT JOIN rag_paragraphs pt ON pt.id = e.to_paragraph_id
                WHERE e.user_id = CAST(:uid AS uuid) AND e.source_id = :sid AND e.segment_index = :seg
                ORDER BY e.created_at
                """
            ),
            {"uid": user_id, "sid": source_id, "seg": int(segment_index)},
        ).mappings().all()
    return [dict(r) for r in rows]


def resolve_segment(conn: Connection, source_id: str, segment: str | int | None) -> tuple[int, str | None] | None:
    """Map a chapter slug or numeric segment index to (segment_index, segment_slug)."""
    sid = (source_id or "").strip()
    raw = str(segment if segment is not None else "").strip()
    if not sid or not raw:
        return None
    row = conn.execute(
        text(
            "SELECT segment_index, segment_slug FROM rag_paragraphs WHERE source_id = :sid "
            "AND segment_slug = :slug AND deprecated_at IS NULL LIMIT 1"
        ),
        {"sid": sid, "slug": raw},
    ).first()
    if row is None and raw.lstrip("-").isdigit():
        row = conn.execute(
            text(
                "SELECT segment_index, segment_slug FROM rag_paragraphs WHERE source_id = :sid "
                "AND segment_index = :idx AND deprecated_at IS NULL LIMIT 1"
            ),
            {"sid": sid, "idx": int(raw)},
        ).first()
    return (int(row[0]), row[1]) if row is not None else None


def segment_exists(conn: Connection, source_id: str, segment_index: int) -> bool:
    return (
        conn.execute(
            text(
                "SELECT 1 FROM rag_paragraphs WHERE source_id = :sid AND segment_index = :seg "
                "AND deprecated_at IS NULL LIMIT 1"
            ),
            {"sid": source_id, "seg": int(segment_index)},
        ).first()
        is not None
    )


def append_protocol(
    engine: Engine,
    user_id: str,
    *,
    source_id: str,
    segment_index: int,
    entry_type: str,
    content: str,
    from_paragraph_id: str | None = None,
    to_paragraph_id: str | None = None,
    conversation_url: str | None = None,
) -> dict[str, Any]:
    sid = (source_id or "").strip()
    etype = (entry_type or "").strip()
    if not sid or not etype:
        raise CommentError("missing_field", "source_id and entry_type are required")
    with engine.begin() as conn:
        if not segment_exists(conn, sid, segment_index):
            raise CommentError("segment_not_found", "chapter or lecture not found")
        rng = resolve_range(conn, from_paragraph_id, to_paragraph_id)
        if rng is not None and (rng["source_id"] != sid or rng["segment_index"] != int(segment_index)):
            raise CommentError("invalid_range", "paragraphs must belong to this chapter or lecture")
        row = conn.execute(
            text(
                """
                INSERT INTO rag_protocol_entries
                  (user_id, source_id, segment_index, entry_type, content,
                   from_paragraph_id, to_paragraph_id, anchor, conversation_url)
                VALUES
                  (CAST(:uid AS uuid), :sid, :seg, :etype, :content,
                   CAST(:from AS uuid), CAST(:to AS uuid), CAST(:anchor AS jsonb), :conv)
                RETURNING id::text AS entry_id
                """
            ),
            {
                "uid": user_id,
                "sid": sid,
                "seg": int(segment_index),
                "etype": etype,
                "content": content or "",
                "conv": (conversation_url or "").strip() or None,
                **_range_params(rng),
            },
        ).mappings().one()
    return {"ok": True, "entry_id": row["entry_id"]}


# ---------------------------------------------------------------------------
# Handoffs
# ---------------------------------------------------------------------------


def create_handoff(
    engine: Engine,
    user_id: str,
    *,
    from_paragraph_id: str | None = None,
    to_paragraph_id: str | None = None,
    comment_id: str | None = None,
    marked_text: str | None = None,
    user_question: str | None = None,
    return_url: str | None = None,
) -> dict[str, Any]:
    with engine.begin() as conn:
        rng = resolve_range(conn, from_paragraph_id, to_paragraph_id)
        cid = (comment_id or "").strip() or None
        if cid is not None:
            own = conn.execute(
                text(
                    "SELECT 1 FROM rag_comments WHERE id = CAST(:id AS uuid) AND user_id = CAST(:uid AS uuid) "
                    "AND deleted_at IS NULL"
                ),
                {"id": cid, "uid": user_id},
            ).first() if is_uuid(cid) else None
            if own is None:
                raise CommentError("not_found", "comment not found")
        for _ in range(20):
            hid = "".join(secrets.choice(HANDOFF_ALPHABET) for _ in range(5))
            inserted = conn.execute(
                text(
                    """
                    INSERT INTO rag_handoffs
                      (id, user_id, source_id, segment_index, from_paragraph_id, to_paragraph_id,
                       comment_id, marked_text, user_question, return_url)
                    VALUES
                      (:hid, CAST(:uid AS uuid), :sid, :seg, CAST(:from AS uuid), CAST(:to AS uuid),
                       CAST(:cid AS uuid), :marked, :question, :url)
                    ON CONFLICT (id) DO NOTHING
                    """
                ),
                {
                    "hid": hid,
                    "uid": user_id,
                    "sid": rng["source_id"] if rng else None,
                    "seg": rng["segment_index"] if rng else None,
                    "from": rng["from_paragraph_id"] if rng else None,
                    "to": rng["to_paragraph_id"] if rng else None,
                    "cid": cid,
                    "marked": (marked_text or "").strip() or None,
                    "question": (user_question or "").strip() or None,
                    "url": (return_url or "").strip() or None,
                },
            ).rowcount
            if inserted:
                return {"ok": True, "id": hid}
    raise CommentError("handoff_failed", "could not allocate a handoff id")


def get_handoff(engine: Engine, user_id: str, handoff_id: str) -> dict[str, Any] | None:
    hid = (handoff_id or "").strip().lower()
    if not hid:
        return None
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT id, source_id, segment_index,
                       from_paragraph_id::text AS from_paragraph_id, to_paragraph_id::text AS to_paragraph_id,
                       comment_id::text AS comment_id, marked_text, user_question, return_url,
                       created_at, expires_at, expires_at < now() AS is_expired
                FROM rag_handoffs
                WHERE id = :hid AND user_id = CAST(:uid AS uuid)
                """
            ),
            {"hid": hid, "uid": user_id},
        ).mappings().first()
    return dict(row) if row else None


def handoff_exists(engine: Engine, handoff_id: str) -> bool:
    """True if a handoff with this id exists for any user (to explain an account mismatch)."""
    hid = (handoff_id or "").strip().lower()
    if not hid:
        return False
    with engine.connect() as conn:
        return conn.execute(text("SELECT 1 FROM rag_handoffs WHERE id = :hid"), {"hid": hid}).first() is not None
