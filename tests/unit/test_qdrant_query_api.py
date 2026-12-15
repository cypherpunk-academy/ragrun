"""Query API bodies for dense, sparse and recommend search."""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from app.infra.qdrant_client import QdrantClient


class _Response:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = ""

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://qdrant/collections/c/points/query")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("query failed", request=request, response=response)


class _Client:
    posts: list[tuple[str, dict[str, Any]]] = []
    script: list[_Response] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    async def __aenter__(self) -> "_Client":
        return self

    async def __aexit__(self, *args: object) -> None:
        del args

    async def post(self, url: str, json: dict[str, Any]) -> _Response:
        _Client.posts.append((url, json))
        if _Client.script:
            return _Client.script.pop(0)
        return _Response(200, {"result": {"points": []}})


def _run(coro: object) -> object:
    return asyncio.run(coro)  # type: ignore[arg-type]


def test_search_points_posts_query_and_unwraps_points(monkeypatch) -> None:
    _Client.posts = []
    _Client.script = [
        _Response(200, {"result": {"points": [{"id": "p1", "score": 0.5, "payload": {"text": "a"}}]}})
    ]
    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    client = QdrantClient("http://qdrant")

    hits = _run(
        client.search_points("philo", [0.1, 0.2], limit=4, filter_={"must": []}, with_payload=True)
    )

    assert hits == [{"id": "p1", "score": 0.5, "payload": {"text": "a"}}]
    url, body = _Client.posts[0]
    assert url.endswith("/collections/philo/points/query")
    assert body["query"] == [0.1, 0.2]
    assert body["limit"] == 4
    assert body["filter"] == {"must": []}


def test_search_sparse_points_uses_text_sparse_slot(monkeypatch) -> None:
    _Client.posts = []
    _Client.script = [_Response(200, {"result": {"points": [{"id": "s1", "score": 3.0}]}})]
    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    client = QdrantClient("http://qdrant")

    hits = _run(client.search_sparse_points(collection="ga", indices=[1, 4], values=[0.2, 0.8], limit=2))

    assert hits[0]["id"] == "s1"
    _, body = _Client.posts[0]
    assert body["using"] == "text-sparse"
    assert body["query"] == {"indices": [1, 4], "values": [0.2, 0.8]}
    assert body["with_vector"] is False


def test_recommend_retries_without_empty_using(monkeypatch) -> None:
    _Client.posts = []
    _Client.script = [
        _Response(400, {"status": {"error": "unknown vector"}}),
        _Response(200, {"result": {"points": [{"id": "n1", "score": 0.4}]}}),
    ]
    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    client = QdrantClient("http://qdrant")

    hits = _run(client.recommend_points("kb", positive=["abc"], limit=3, using=""))

    assert hits == [{"id": "n1", "score": 0.4}]
    assert len(_Client.posts) == 2
    assert _Client.posts[0][1]["using"] == ""
    assert "using" not in _Client.posts[1][1]
    assert _Client.posts[0][1]["query"] == {"recommend": {"positive": ["abc"]}}
