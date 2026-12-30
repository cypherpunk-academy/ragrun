"""embed_text feeds the vectors; the stored and returned text stays the original."""
from __future__ import annotations

import pytest

from app.ingestion.services.ingestion_service import IngestionService
from app.shared.models import ChunkRecord
from tests.ingestion.test_ingestion_service import (
    FakeEmbeddingClient,
    FakeQdrantClient,
    _chunk_payload,
)

ORIGINAL = "> [355] Juristerey und Medicin,"
MODERN = "Juristerei und Medizin,"


class _Mirror:
    async def upsert_chunks(self, collection, chunks):
        return None


def _record(embed_text: str | None) -> ChunkRecord:
    data = _chunk_payload("c1", "h1")
    data["text"] = ORIGINAL
    if embed_text is not None:
        data["metadata"]["embed_text"] = embed_text
    return ChunkRecord.from_dict(data)


def _service():
    emb, qdrant = FakeEmbeddingClient(), FakeQdrantClient()
    qdrant.sparse_names = {"bm25"}
    return (
        IngestionService(
            embedding_client=emb, qdrant_client=qdrant, vector_chunks_repository=_Mirror()
        ),
        emb,
        qdrant,
    )


@pytest.mark.asyncio
async def test_vectors_use_embed_text_and_payload_keeps_original():
    service, emb, qdrant = _service()
    await service.upload_chunks(
        collection="c", chunks=[_record(MODERN)], skip_cleanup=True, prefix_passage="passage: "
    )
    assert emb.calls[0]["texts"] == ["passage: " + MODERN]
    point = qdrant.upserts[0]["points"][0]
    assert point["vector"]["bm25"]["text"] == MODERN
    assert point["payload"]["text"] == ORIGINAL
    assert "embed_text" not in point["payload"]
    assert point["payload"]["embed_text_hash"]


def test_changed_embed_text_is_embedded_again():
    service, _, _ = _service()
    old = service._qdrant_payload(_record(MODERN))
    same = service._classify_chunks([_record(MODERN)], {"c1": old})
    assert [len(x) for x in same] == [1, 0, 0, 0]
    for incoming in (_record("anders"), _record(None)):
        assert [len(x) for x in service._classify_chunks([incoming], {"c1": old})] == [0, 1, 0, 0]


def test_without_embed_text_nothing_changes():
    rec = _record(None)
    assert rec.index_text == ORIGINAL
    assert "embed_text" not in rec.metadata.model_dump(mode="json")
    assert "embed_text_hash" not in IngestionService._qdrant_payload(rec)
