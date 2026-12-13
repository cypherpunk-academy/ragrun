"""Qdrant server-side BM25 (``qdrant/bm25``) settings shared by ingest and query.

Documents and queries must use the same options, or terms will not match.
German Snowball stemmer, no stopwords: IDF down-weights frequent words, and
words like "Ich" or "Wesen" are key terms in the corpus.
"""
from __future__ import annotations

from typing import Any

BM25_VECTOR = "bm25"
BM25_MODEL = "qdrant/bm25"
# Average chunk length in words (sample of 3000 per collection, 2026-12-13): 166 / 175.
BM25_OPTIONS: dict[str, Any] = {
    "language": "german",
    "stopwords": {"languages": [], "custom": []},
    "avg_len": 170,
}


def bm25_document(text: str) -> dict[str, Any]:
    """Qdrant inference object for one text (document or query side)."""
    return {"text": text, "model": BM25_MODEL, "options": dict(BM25_OPTIONS)}
