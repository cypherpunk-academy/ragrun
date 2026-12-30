"""RAGRUN_BM25_NATIVE routes the BM25 branch to Qdrant's built-in German BM25."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from app.infra.bm25_native import BM25_VECTOR, bm25_document
from app.retrieval.utils import retrievers


def _run(coro):
    return asyncio.run(coro)


def test_native_uses_bm25_points_on_suffixed_collection(monkeypatch):
    monkeypatch.setattr(retrievers.settings, "bm25_native", True, raising=False)
    monkeypatch.setattr(retrievers.settings, "bm25_collection_suffix", "-bm25de", raising=False)
    client = MagicMock()
    client.sparse_vector_names = AsyncMock(return_value={"bm25", "text-sparse"})
    client.search_bm25_points = AsyncMock(return_value=[{"id": 1}])
    client.search_sparse_points = AsyncMock()
    embedder = MagicMock()
    out = _run(
        retrievers._sparse_points(
            lex="Ding an sich", limit=7, collection="philo-von-freisinn",
            qdrant_client=client, sparse_embedder=embedder, filter_={"must": []},
        )
    )
    assert out == [{"id": 1}]
    client.search_bm25_points.assert_awaited_once_with(
        "philo-von-freisinn-bm25de", "Ding an sich", limit=7, filter_={"must": []}
    )
    client.search_sparse_points.assert_not_called()
    embedder.embed_query.assert_not_called()


def test_native_falls_back_when_the_collection_has_no_bm25_slot(monkeypatch):
    monkeypatch.setattr(retrievers.settings, "bm25_native", True, raising=False)
    monkeypatch.setattr(retrievers.settings, "bm25_collection_suffix", "", raising=False)
    client = MagicMock()
    client.sparse_vector_names = AsyncMock(return_value={"text-sparse"})
    client.search_sparse_points = AsyncMock(return_value=[{"id": 2}])
    client.search_bm25_points = AsyncMock()
    embedder = MagicMock()
    embedder.embed_query.return_value = {"indices": [1], "values": [0.5]}
    out = _run(
        retrievers._sparse_points(
            lex="Ding", limit=3, collection="knowledgebase", qdrant_client=client,
            sparse_embedder=embedder, filter_=None,
        )
    )
    assert out == [{"id": 2}]
    client.search_bm25_points.assert_not_called()


def test_query_is_searched_in_old_and_new_spelling(monkeypatch):
    monkeypatch.setattr(retrievers.settings, "bm25_native", False, raising=False)
    client = MagicMock()
    client.search_sparse_points = AsyncMock(return_value=[])
    embedder = MagicMock()
    embedder.embed_query.return_value = {"indices": [1], "values": [0.5]}
    _run(
        retrievers._sparse_points(
            lex="Irrthümer bey Lessing", limit=3, collection="c", qdrant_client=client,
            sparse_embedder=embedder, filter_=None,
        )
    )
    embedder.embed_query.assert_called_once_with("Irrthümer bey Lessing Irrtümer bei")


def test_default_keeps_fastembed_sparse_vectors(monkeypatch):
    monkeypatch.setattr(retrievers.settings, "bm25_native", False, raising=False)
    client = MagicMock()
    client.search_sparse_points = AsyncMock(return_value=[])
    client.search_bm25_points = AsyncMock()
    embedder = MagicMock()
    embedder.embed_query.return_value = {"indices": [1], "values": [0.5]}
    _run(
        retrievers._sparse_points(
            lex="Ding", limit=3, collection="c", qdrant_client=client,
            sparse_embedder=embedder, filter_=None,
        )
    )
    client.search_sparse_points.assert_awaited_once_with(
        collection="c", indices=[1], values=[0.5], limit=3, filter_=None
    )
    client.search_bm25_points.assert_not_called()


def test_bm25_document_is_german_without_stopwords():
    doc = bm25_document("Das Ich")
    assert BM25_VECTOR == "bm25"
    assert doc["model"] == "qdrant/bm25"
    assert doc["options"]["language"] == "german"
    assert doc["options"]["stopwords"] == {"languages": [], "custom": []}
