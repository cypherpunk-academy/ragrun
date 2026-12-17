"""SQLAlchemy table definitions."""
from __future__ import annotations

from sqlalchemy import (
    ARRAY,
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID

metadata = MetaData()

# Prefer JSONB when available (Postgres) but gracefully fall back to generic JSON.
JSONType = JSONB().with_variant(JSON(), "sqlite")

# Mirror of Qdrant chunk payloads (formerly rag_chunks).
vector_chunks_table = Table(
    "vector_chunks",
    metadata,
    Column("collection", String(128), primary_key=True),
    Column("chunk_id", String(256), primary_key=True),
    Column("source_id", String(256), nullable=False),
    Column("chunk_type", String(64), nullable=False),
    Column("language", String(8), nullable=False),
    Column("worldviews", ARRAY(String)),
    Column("importance", Integer),
    Column("content_hash", String(128), nullable=False),
    Column("text", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("metadata", JSONType, nullable=False),
    Column("references", JSONType),
)

# Primary chunk store (DB-first); embedded_at set after successful Qdrant/vector_chunks sync.
rag_chunks_table = Table(
    "rag_chunks",
    metadata,
    Column("rag_partition", String(128), primary_key=True),
    Column("chunk_id", String(256), primary_key=True),
    Column("source_id", String(256), nullable=False),
    Column("chunk_type", String(64), nullable=False),
    Column("language", String(8), nullable=False),
    Column("worldviews", ARRAY(String)),
    Column("importance", Integer),
    Column("content_hash", String(128), nullable=False),
    Column("text", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("metadata", JSONType, nullable=False),
    Column("references", JSONType),
    Column("scope", String(64)),
    Column("embedded_at", DateTime(timezone=True)),
    Column("deprecated_at", DateTime(timezone=True)),
)

Index("idx_rag_chunks_source_id", rag_chunks_table.c.source_id)
Index(
    "idx_rag_chunks_rag_partition_embedded_at",
    rag_chunks_table.c.rag_partition,
    rag_chunks_table.c.embedded_at,
)

# --- rag_usage: Abrechnungsdaten pro LLM-Aufruf ---
rag_usage_table = Table(
    "rag_usage",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("account_id", String(128), nullable=False, server_default="anonymous"),
    Column("thread_id", String(64), nullable=True),
    Column("endpoint", String(256), nullable=True),
    Column("model", String(128), nullable=True),
    Column("provider", String(64), nullable=False, server_default="deepseek"),
    Column("prompt_tokens", Integer, nullable=True),
    Column("completion_tokens", Integer, nullable=True),
    Column("total_tokens", Integer, nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    # Former app chat (rag_talks / rag_turns, dropped in 0034); old rows keep the ids.
    Column("turn_id", UUID(as_uuid=False), nullable=True),
    Column("talk_id", UUID(as_uuid=False), nullable=True),
)

Index("idx_ru_account_id", rag_usage_table.c.account_id)
Index("idx_ru_created_at", rag_usage_table.c.created_at)
Index("idx_ru_turn_id", rag_usage_table.c.turn_id)
Index("idx_ru_talk_id", rag_usage_table.c.talk_id)


# --- llm_pricing: Modellpreise für on-demand Kostenkalkulation ---
llm_pricing_table = Table(
    "llm_pricing",
    metadata,
    Column("model", String(128), primary_key=True),
    Column("provider", String(64), nullable=False, server_default="deepseek"),
    Column("prompt_per_1m_usd", Float, nullable=False),
    Column("completion_per_1m_usd", Float, nullable=False),
    Column("updated_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("note", Text, nullable=True),
)


# --- users: Dashboard users authenticated via GitHub OIDC ---
users_table = Table(
    "users",
    metadata,
    Column("user_id", UUID(as_uuid=False), primary_key=True, server_default=text("gen_random_uuid()")),
    Column("github_id", String(64), nullable=False, unique=True),
    Column("github_login", String(128), nullable=False),
    Column("email", String(256), nullable=True),
    Column("name", String(256), nullable=True),
    Column("avatar_url", Text, nullable=True),
    Column("role", String(32), nullable=False, server_default="viewer"),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("updated_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
)

Index("idx_users_github_login", users_table.c.github_login)


# --- MCP query log (plan suche-lesen-web §9, migration 0031) ---
mcp_queries_table = Table(
    "mcp_queries",
    metadata,
    Column("query_id", UUID(as_uuid=False), primary_key=True, server_default=text("gen_random_uuid()")),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("user_hash", Text, nullable=False),
    Column("assistant", Text, nullable=False),
    Column("tool_name", Text, nullable=False),
    Column("args", JSONType, nullable=False, server_default=text("'{}'::jsonb")),
    Column("query_text", Text, nullable=True),
    Column("model", Text, nullable=True),
    Column("client", Text, nullable=True),
    Column("collection", Text, nullable=True),
    Column("k", Integer, nullable=True),
    Column("latency_ms", Integer, nullable=True),
)

Index("idx_mcp_queries_assistant_created", mcp_queries_table.c.assistant, mcp_queries_table.c.created_at)

mcp_query_hits_table = Table(
    "mcp_query_hits",
    metadata,
    Column("hit_id", BigInteger, primary_key=True, autoincrement=True),
    Column(
        "query_id",
        UUID(as_uuid=False),
        ForeignKey("mcp_queries.query_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("rank", Integer, nullable=False),
    Column("hit_kind", Text, nullable=False),
    Column("chunk_type", Text, nullable=True),
    Column("chunk_id", Text, nullable=True),
    Column("source_id", Text, nullable=True),
    Column("series", Text, nullable=True),
    Column("paragraph_id", UUID(as_uuid=False), nullable=True),
    Column("paragraph_number", Integer, nullable=True),
    Column("score", Float, nullable=True),
    Column("source_title", Text, nullable=True),
    Column("segment_title", Text, nullable=True),
    Column("zitierform", Text, nullable=True),
    Column("return_url", Text, nullable=True),
    Column("selected", Boolean, nullable=False, server_default=text("true")),
)

Index("idx_mcp_query_hits_query", mcp_query_hits_table.c.query_id)
Index("idx_mcp_query_hits_source", mcp_query_hits_table.c.source_id)
Index("idx_mcp_query_hits_chunk", mcp_query_hits_table.c.chunk_id)


