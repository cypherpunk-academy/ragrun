"""search_corpus(source_id=…) limits the normal search to one work."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

SID = "4b8e4c2a-3f1b-4d2e-9c4a-8e4f4b2c3a1d"


@pytest.mark.asyncio
async def test_search_corpus_rejects_non_uuid_source_id():
    from app.mcp_server import tools as tools_mod

    out = await tools_mod.search_corpus(query="Freiheit", source_id="Philosophie der Freiheit")
    assert out["code"] == "invalid_source_id"


@pytest.mark.asyncio
async def test_search_corpus_passes_source_id_to_app_search():
    from app.mcp_server import tools as tools_mod

    with patch.object(tools_mod, "app_search", new=AsyncMock(return_value=[])) as mocked, patch.object(
        tools_mod, "get_engine", return_value=MagicMock()
    ):
        out = await tools_mod.search_corpus(query="Freiheit", source_id=f" {SID} ")
    assert out["hits"] == []
    assert mocked.await_args.kwargs["source_id"] == SID


@pytest.mark.asyncio
async def test_search_corpus_without_source_id_passes_none():
    from app.mcp_server import tools as tools_mod

    with patch.object(tools_mod, "app_search", new=AsyncMock(return_value=[])) as mocked, patch.object(
        tools_mod, "get_engine", return_value=MagicMock()
    ):
        await tools_mod.search_corpus(query="Freiheit")
    assert mocked.await_args.kwargs["source_id"] is None


@pytest.mark.asyncio
async def test_app_search_filters_hybrid_and_title_by_source_id():
    from app.services import app_search_service as svc

    hybrid = AsyncMock(return_value=[])
    title = AsyncMock(return_value=[])
    with patch.object(svc, "hybrid_retrieve", new=hybrid), patch.object(
        svc, "_title_match_search", new=title
    ), patch.object(svc, "get_embedding_client"), patch.object(svc, "get_qdrant_client"):
        await svc.app_search(query="Freiheit", engine=MagicMock(), source_id=SID)
    assert hybrid.await_args.kwargs["extra_must"] == [
        {"key": "source_id", "match": {"value": SID}}
    ]
    assert title.await_args.kwargs["source_id"] == SID


@pytest.mark.asyncio
async def test_app_search_without_source_id_has_no_extra_filter():
    from app.services import app_search_service as svc

    hybrid = AsyncMock(return_value=[])
    title = AsyncMock(return_value=[])
    with patch.object(svc, "hybrid_retrieve", new=hybrid), patch.object(
        svc, "_title_match_search", new=title
    ), patch.object(svc, "get_embedding_client"), patch.object(svc, "get_qdrant_client"):
        await svc.app_search(query="Freiheit", engine=MagicMock())
    assert hybrid.await_args.kwargs["extra_must"] is None
    assert title.await_args.kwargs["source_id"] is None
