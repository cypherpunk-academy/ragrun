"""scripts/qdrant_copy_with_bm25.py builds target points like ingest does."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "qdrant_copy_with_bm25", Path(__file__).resolve().parents[2] / "scripts" / "qdrant_copy_with_bm25.py"
)
copy_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(copy_mod)  # type: ignore[union-attr]


def _src(text: str) -> dict:
    return {
        "id": "p1",
        "vector": {"": [0.1, 0.2], "text-sparse": {"indices": [1], "values": [0.5]}},
        "payload": {"text": text, "chunk_id": "c1"},
    }


def test_target_point_normalizes_text_and_keeps_dense_and_payload():
    out = copy_mod.target_point(_src("7| Wieder­erkennung <q>des</q> Ich"), keep_text_sparse=False)
    assert out["id"] == "p1"
    assert out["vector"][""] == [0.1, 0.2]
    assert out["vector"]["bm25"]["text"] == "Wiedererkennung des Ich"
    assert "text-sparse" not in out["vector"]
    assert out["payload"]["text"] == "7| Wieder­erkennung <q>des</q> Ich"


def test_target_point_can_keep_old_sparse_slot():
    out = copy_mod.target_point(_src("Text"), keep_text_sparse=True)
    assert out["vector"]["text-sparse"] == {"indices": [1], "values": [0.5]}


def test_target_point_without_text_has_no_bm25():
    out = copy_mod.target_point(_src(""), keep_text_sparse=False)
    assert "bm25" not in out["vector"]


def test_target_point_reuses_bm25_vector_when_indexed_from_embed_text():
    src = _src("Juristerey")
    src["payload"]["embed_text_hash"] = "abc"
    src["vector"]["bm25"] = {"indices": [7], "values": [1.0]}
    out = copy_mod.target_point(src, keep_text_sparse=False)
    assert out["vector"]["bm25"] == {"indices": [7], "values": [1.0]}
