"""MCP query log (plan suche-lesen-web §9): rows, hashing, switches, safety."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from app.services import mcp_query_log as qlog

USER = "11111111-2222-3333-4444-555555555555"
PID = "54152f45-83e1-43eb-8eeb-35e6c8afe671"

RESULT = {
    "hits": [
        {
            "chunk_id": "6c259066-2aae-5ba5-b939-2d3bba7adc0e",
            "chunk_type": "secondary_book",
            "score": 0.0328,
            "title": "Nationalökonomischer Kurs",
            "segment_title": "Vortrag 9",
            "paragraph_id": PID,
            "source_id": "b22e8aa5-9404-5f01-aa82-358f54a8c13d",
            "citation": {
                "paragraph_number": 1,
                "reihe": "Nationalökonomischer Kursus",
                "zitierform": "Nationalökonomischer Kursus, Vortrag 12, Dornach, 4. August 1922, Abs. 1",
                "return_url": "https://api.example/passage/x",
            },
        }
    ],
    "wegweiser": [{"kind": "concept", "ref": "abc", "titel": "Preis", "score": 0.5}],
}


def _build(**over):
    kw = dict(
        args={"query": "Preis", "limit": 10, "types": None, "source_id": None},
        result=RESULT,
        user_id=USER,
        salt="s",
        client="client-1",
        latency_ms=12,
        assistant="philo-von-freisinn",
    )
    kw.update(over)
    return qlog.build_rows(**kw)


def test_user_is_hashed_never_clear():
    query_row, _ = _build()
    assert query_row["user_hash"] == qlog.hash_user(USER, "s")
    assert USER not in str(query_row)
    assert qlog.hash_user(USER, "s") != qlog.hash_user(USER, "t")


def test_rows_for_hits_and_wegweiser():
    query_row, rows = _build()
    assert query_row["tool_name"] == "search_corpus"
    assert query_row["query_text"] == "Preis"
    assert query_row["args"] == {"limit": 10}
    assert query_row["k"] == 10
    assert query_row["model"] is None
    hit, weg = rows
    assert hit["hit_kind"] == "hit" and hit["rank"] == 1
    assert hit["source_id"] == "b22e8aa5-9404-5f01-aa82-358f54a8c13d"
    assert hit["series"] == "Nationalökonomischer Kursus"
    assert hit["paragraph_id"] == PID and hit["paragraph_number"] == 1
    assert hit["zitierform"].startswith("Nationalökonomischer Kursus, Vortrag 12")
    assert weg["hit_kind"] == "wegweiser" and weg["chunk_id"] == "abc" and weg["chunk_type"] == "concept"


def test_query_text_is_truncated():
    query_row, _ = _build(args={"query": "x" * 5000})
    assert len(query_row["query_text"]) == qlog.QUERY_TEXT_MAX


def test_error_results_are_not_logged():
    assert _build(result={"error": "query is required"}) is None


def test_bad_paragraph_id_is_dropped():
    bad = {"hits": [{"chunk_id": "c", "paragraph_id": "not-a-uuid"}]}
    _, rows = _build(result=bad)
    assert rows[0]["paragraph_id"] is None


@pytest.mark.asyncio
async def test_switch_off_writes_nothing():
    with patch.object(qlog.settings, "query_log", False), patch.object(qlog, "write_rows") as write:
        qlog.schedule_corpus_query_log(args={"query": "x"}, result=RESULT, user_id=USER, client=None, latency_ms=1)
        await asyncio.sleep(0.05)
    write.assert_not_called()


@pytest.mark.asyncio
async def test_missing_salt_writes_nothing():
    with patch.object(qlog.settings, "query_log", True), patch.object(qlog.settings, "query_log_salt", ""), patch.object(
        qlog, "write_rows"
    ) as write:
        qlog.schedule_corpus_query_log(args={"query": "x"}, result=RESULT, user_id=USER, client=None, latency_ms=1)
        await asyncio.sleep(0.05)
    write.assert_not_called()


@pytest.mark.asyncio
async def test_switch_on_writes_in_background():
    with patch.object(qlog.settings, "query_log", True), patch.object(qlog.settings, "query_log_salt", "s"), patch.object(
        qlog, "write_rows"
    ) as write:
        qlog.schedule_corpus_query_log(args={"query": "x"}, result=RESULT, user_id=USER, client="c", latency_ms=1)
        await asyncio.gather(*list(qlog._pending))
    write.assert_called_once()
    query_row, rows = write.call_args.args
    assert query_row["user_hash"] == qlog.hash_user(USER, "s")
    assert len(rows) == 2


@pytest.mark.asyncio
async def test_db_failure_never_raises():
    with patch.object(qlog.settings, "query_log", True), patch.object(qlog.settings, "query_log_salt", "s"), patch.object(
        qlog, "write_rows", side_effect=RuntimeError("db down")
    ):
        qlog.schedule_corpus_query_log(args={"query": "x"}, result=RESULT, user_id=USER, client=None, latency_ms=1)
        await asyncio.gather(*list(qlog._pending))  # must not raise


def _structured(result):
    # call_tool returns (content, structured) or a list, depending on SDK version
    if isinstance(result, tuple):
        return result[1]
    return result


@pytest.mark.asyncio
async def test_search_corpus_tool_logs_and_search_ga_does_not():
    from app.mcp_server import server as srv
    from app.mcp_server import tools as tools_mod

    with patch.object(tools_mod, "search_corpus", new=AsyncMock(return_value=RESULT)), patch.object(
        tools_mod, "search_ga", new=AsyncMock(return_value={"hits": []})
    ), patch.object(srv, "_log_corpus_query") as log:
        mcp = srv._build_mcp_server()
        await mcp.call_tool("search_corpus", {"query": "Preis"})
        assert log.call_count == 1
        args, result, _started = log.call_args.args
        assert args["query"] == "Preis" and result == RESULT
        await mcp.call_tool("search_ga", {"query": "Preis"})
        assert log.call_count == 1


@pytest.mark.asyncio
async def test_search_corpus_answer_survives_broken_log():
    from app.mcp_server import server as srv
    from app.mcp_server import tools as tools_mod

    with patch.object(tools_mod, "search_corpus", new=AsyncMock(return_value=RESULT)), patch(
        "app.services.mcp_query_log.schedule_corpus_query_log", side_effect=RuntimeError("boom")
    ):
        mcp = srv._build_mcp_server()
        out = _structured(await mcp.call_tool("search_corpus", {"query": "Preis"}))
    assert "boom" not in str(out)
    assert "Nationalökonomischer" in str(out)
