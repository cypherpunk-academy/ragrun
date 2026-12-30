"""Shared domain models used by ingestion and retrieval."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, constr, model_validator

# Allowed chunk types per CHUNK_METADATA_MODEL §4
CHUNK_TYPE_ENUM = (
    "book",
    "secondary_book",
    "chapter_summary",
    "begriff",
    "talk",
    "talk_summary",
    "quote",
    "quote_explanation",
    "typology",
    "curated_text",
    "ga_text",
    "knowledge",
    "core_concept",
    "harvest",
)

_TYPOLOGY_OPTIONAL_FIELDS = (
    "typology_slug",
    "typology_role",
    "group_id",
    "group_title",
    "health",
    "counterpart_chunk_id",
)


class ChunkMetadata(BaseModel):
    """Metadata payload stored alongside each chunk."""

    author: Optional[str] = Field(None, description="Primary author/creator of the source.")
    source_id: str = Field(..., description="Stable identifier for the originating artifact.")
    source_title: Optional[str] = Field(None, description="Human-readable title.")
    source_index: Optional[int] = Field(
        None,
        ge=0,
        description="Zero-based index of the chunk within the same source_id.",
    )
    segment_id: Optional[str] = Field(
        None,
        description="Identifier for the logical segment (chapter, concept entry, etc.).",
    )
    segment_title: Optional[str] = Field(None, description="Title/label for the segment.")
    segment_index: Optional[int] = Field(
        None,
        ge=0,
        description="Zero-based index of the chunk within the segment.",
    )
    parent_id: Optional[str] = Field(
        None,
        description="Reference back to the original artifact when chunk is AI-generated.",
    )
    chunk_id: str = Field(..., description="Unique chunk identifier (must match point id).")
    chunk_type: constr(strip_whitespace=True) = Field(..., description="Chunk category enum.")
    worldviews: Optional[List[str]] = Field(
        None,
        description="List of worldviews where this chunk is a reference.",
    )
    importance: int = Field(
        5,
        ge=1,
        le=10,
        description="Ranking used for scoring adjustments and curation workflows.",
    )
    text: Optional[str] = Field(None, description="Actual chunk text; stored separately when needed.")
    embed_text: Optional[str] = Field(
        None,
        description="Text to embed and BM25-index instead of the chunk text (e.g. modern spelling). "
        "Never shown; the chunk text stays the original.",
    )
    content_hash: str = Field(..., description="SHA-256 of canonical text for dedupe.")
    created_at: datetime = Field(..., description="ISO timestamp when chunk was created.")
    updated_at: datetime = Field(..., description="ISO timestamp when metadata was last modified.")
    source_type: Optional[str] = Field(
        None,
        description="Optional container type (book, begriff, etc.).",
    )
    book_title: Optional[str] = Field(None, description="Full work title for search cards.")
    venue: Optional[str] = Field(None, description="Lecture venue or city.")
    lecture_date: Optional[str] = Field(None, description="Lecture date (ISO YYYY-MM-DD preferred).")
    vortragstitel: Optional[str] = Field(
        None,
        description="Catalog topic title for lectures; shown below phase5 H1 segment_title on cards.",
    )
    lecture_id: Optional[str] = Field(
        None,
        description="Readable catalog lecture id (e.g. 19190525); not rag_chunks source_id.",
    )
    ga: Optional[str] = Field(
        None,
        description="GA volume id from folder (e.g. 332a, 90b); used by rudolf-steiner-ga search.",
    )
    source_url: Optional[str] = Field(
        None,
        description="Original URL of a thought source (YouTube, TikTok, text origin, etc.).",
    )
    published_date: Optional[str] = Field(
        None,
        description="Publication date of a thought source (ISO YYYY-MM-DD preferred).",
    )
    topic: Optional[str] = Field(
        None,
        description="Thought topic label from thought-manifest.yaml.",
    )
    thought_topic_id: Optional[str] = Field(
        None,
        description="Stable UUID of the thought topic (thought-topic-id in manifest).",
    )
    channel: Optional[str] = Field(
        None,
        description="Video/channel uploader when distinct from author (e.g. YouTube channel).",
    )
    speaker_start: Optional[str] = Field(
        None,
        description="Speaker active at the start of a knowledge chunk (last NAME: before chunk start).",
    )
    speakers: Optional[List[str]] = Field(
        None,
        description="Speakers who speak in this knowledge chunk, speaker_start first.",
    )
    # Core-concept (phase5) payload fields
    satz: Optional[str] = Field(None, description="Kernaussage sentence from phase3.")
    kurztext: Optional[str] = Field(None, description="Short formulation of a Kernaussage.")
    year: Optional[int] = Field(None, description="Publication year of the topic/source.")
    source_ids: Optional[List[str]] = Field(
        None, description="Body source_ids that contributed to this Kernaussage."
    )
    assistant: Optional[str] = Field(
        None, description="Assistant slug used to formulate the Kernaussage."
    )
    kernaussage_id: Optional[str] = Field(
        None, description="Local Kernaussage label (K1, K2, …)."
    )
    sprecher: Optional[List[str]] = Field(
        None, description="Speakers associated with the Kernaussage."
    )
    strittig: Optional[bool] = Field(
        None, description="True when the Kernaussage is marked disputed in phase3."
    )
    candidates: Optional[List[str]] = Field(
        None, description="phase2 candidate ids supporting this Kernaussage."
    )
    relations: Optional[List[Dict[str, Any]]] = Field(
        None, description="Typed relations to other Kernaussagen in the same topic."
    )
    page_start: Optional[int] = Field(
        None,
        ge=1,
        description="First GA print page covered by this chunk (from inline page markers).",
    )
    page_end: Optional[int] = Field(
        None,
        ge=1,
        description="Last GA print page covered by this chunk (from inline page markers).",
    )
    paragraph: Optional[int] = Field(
        None,
        ge=1,
        description="Paragraph number in source segment (1-based), e.g. quote anchor.",
    )
    body_source_id: Optional[str] = Field(
        None,
        description="Body chunk source_id (book-id or lecture uuid) for paragraph lookup.",
    )
    paragraph_id: Optional[str] = Field(
        None,
        description="rag_paragraphs.id for quote navigation.",
    )
    quote_span: Optional[Dict[str, Any]] = Field(
        None,
        description="Character offsets {start,end} of quote text in paragraph text_raw.",
    )
    quote_verified: Optional[bool] = Field(
        None,
        description="True when quote_span was verified against paragraph text_raw.",
    )
    quotes: Optional[Literal["none", "author", "quoted"]] = Field(
        None,
        description=(
            "Catalog quote presence on body chunks for Qdrant filters: "
            "none | author | quoted. Mark list lives in quote_marks."
        ),
    )
    quote_marks: Optional[List[Dict[str, Any]]] = Field(
        None,
        description=(
            "Catalog quote marks on body chunks: "
            "[{id, author, paragraph_id, span:{start,end}}, …]. Wording from text_raw."
        ),
    )
    language: str = Field(..., min_length=2, max_length=5, description="ISO language code.")
    tags: List[str] = Field(default_factory=list, description="Free-form tags for downstream filters.")
    references: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="References to chunks that influenced this chunk's generation.",
    )
    kurzfassung: Optional[str] = Field(
        None,
        max_length=300,
        description=(
            "Short prose summary of GA passages for this chunk. "
            "Not a citation and not a reference."
        ),
    )
    aliases: List[str] = Field(
        default_factory=list,
        description="Synonyme / Suchbegriffe, die diesen Chunk semantisch triggern (z. B. Typologien).",
    )
    typology_slug: Optional[str] = Field(
        None,
        description="Typology this chunk belongs to (e.g. soziale-gesundheit).",
    )
    typology_role: Optional[Literal["overview", "group", "member"]] = Field(
        None,
        description="Level in the typology tree.",
    )
    group_id: Optional[str] = Field(
        None,
        description="Typology group (e.g. feld-1); group and its members only.",
    )
    group_title: Optional[str] = Field(
        None,
        description="Direction of the typology group (e.g. 'Geist -> Recht').",
    )
    health: Optional[Literal["gesund", "krank"]] = Field(
        None,
        description="Pole of a typology member; absent means not applicable.",
    )
    counterpart_chunk_id: Optional[str] = Field(
        None,
        description="Member with the same group_id, the other health and the same segment_index.",
    )
    kuratiert: Optional[bool] = Field(
        None,
        description=(
            "Hand-curated typology/concept flag. When true, MCP wegweiser includes "
            "the full chunk text. Absent or false means augment-only."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_quotes_array(cls, data: Any) -> Any:
        """Accept legacy metadata.quotes as mark list until quotes:mark rewrites rows."""
        if not isinstance(data, dict):
            return data
        raw_quotes = data.get("quotes")
        if not isinstance(raw_quotes, list):
            return data
        out = dict(data)
        if not out.get("quote_marks"):
            out["quote_marks"] = raw_quotes
        book_author = str(out.get("author") or "").strip().lower()
        kind: Literal["none", "author", "quoted"] = "none"
        if raw_quotes:
            kind = "author"
            for item in raw_quotes:
                if not isinstance(item, dict):
                    continue
                mark_author = str(item.get("author") or "").strip().lower()
                if not book_author or not mark_author or mark_author != book_author:
                    kind = "quoted"
                    break
        out["quotes"] = kind
        return out

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        """Omit empty Kurzfassung and non-true kuratiert so unchanged chunks stay stable."""
        data = super().model_dump(**kwargs)
        kf = data.get("kurzfassung")
        if not isinstance(kf, str) or not kf.strip():
            data.pop("kurzfassung", None)
        if data.get("kuratiert") is not True:
            data.pop("kuratiert", None)
        et = data.get("embed_text")
        if not isinstance(et, str) or not et.strip():
            data.pop("embed_text", None)
        return data

    @classmethod
    def json_schema(cls) -> dict:
        """Return the JSON schema used by clients (explicit alias)."""

        return cls.model_json_schema()

    @classmethod
    def validate_chunk_type(cls, value: str) -> str:
        """Ensure chunk_type matches the allowed enum list."""

        if value not in CHUNK_TYPE_ENUM:
            raise ValueError(f"chunk_type '{value}' is not supported")
        return value

    @classmethod
    def _normalize_worldviews(cls, payload: dict) -> None:
        """Ensure worldviews is a list of strings and reject legacy worldview."""

        if "worldview" in payload and payload.get("worldview") is not None:
            raise ValueError("legacy 'worldview' is no longer supported; use 'worldviews' array")

        worldviews = payload.get("worldviews")
        if worldviews is None:
            return
        if not isinstance(worldviews, list):
            raise ValueError("'worldviews' must be a list of strings")

        normalized: list[str] = []
        for entry in worldviews:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError("'worldviews' entries must be non-empty strings")
            normalized.append(entry.strip())

        # Deduplicate while preserving order
        payload["worldviews"] = list(dict.fromkeys(normalized))

    @classmethod
    def from_payload(cls, payload: dict) -> "ChunkMetadata":
        """Parse metadata, applying enum validation for chunk_type."""

        chunk_type = payload.get("chunk_type")
        if chunk_type is None:
            raise ValueError("chunk_type is required")
        payload["chunk_type"] = cls.validate_chunk_type(chunk_type)
        cls._normalize_worldviews(payload)
        if payload.get("aliases") is None:
            payload.pop("aliases", None)
        kf = payload.get("kurzfassung")
        if isinstance(kf, str):
            kf = " ".join(kf.split()).strip()[:300]
            if kf:
                payload["kurzfassung"] = kf
            else:
                payload.pop("kurzfassung", None)
        elif "kurzfassung" in payload:
            payload.pop("kurzfassung", None)
        for key in _TYPOLOGY_OPTIONAL_FIELDS:
            value = payload.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                payload.pop(key, None)
        return cls(**payload)


class ChunkRecord(BaseModel):
    """Top-level chunk container including text and metadata."""

    id: str = Field(..., description="Primary identifier, mirrors chunk_id.")
    text: str = Field(..., description="Chunk content (<=512 tokens recommended).")
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = Field(
        None,
        description="Vector embedding (filled post-embedding step).",
    )

    @property
    def index_text(self) -> str:
        """Text for dense and BM25 vectors: ``embed_text`` when present, else the text."""

        alt = self.metadata.embed_text
        return alt if alt and alt.strip() else self.text

    @classmethod
    def from_dict(cls, payload: dict) -> "ChunkRecord":
        """Construct a chunk record from raw dict input."""

        metadata = payload.get("metadata")
        if metadata is None:
            raise ValueError("metadata is required")
        metadata_model = ChunkMetadata.from_payload(metadata)
        return cls(
            id=payload.get("id") or metadata_model.chunk_id,
            text=payload["text"],
            metadata=metadata_model,
            embedding=payload.get("embedding"),
        )


__all__ = [
    "ChunkRecord",
    "ChunkMetadata",
    "CHUNK_TYPE_ENUM",
]
