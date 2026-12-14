"""Qdrant server-side BM25 (``qdrant/bm25``) settings shared by ingest and query.

Documents and queries must use the same options, or terms will not match.
German Snowball stemmer, no stopwords: IDF down-weights frequent words, and
words like "Ich" or "Wesen" are key terms in the corpus.
"""
from __future__ import annotations

import re
from typing import Any

BM25_VECTOR = "bm25"
BM25_MODEL = "qdrant/bm25"
# Average chunk length in words (sample of 3000 per collection, 2026-12-13): 166 / 175.
BM25_OPTIONS: dict[str, Any] = {
    "language": "german",
    "stopwords": {"languages": [], "custom": []},
    "avg_len": 170,
}


_TAG_STRIP_RE = re.compile(r"</?\s*(q|i)\b[^>]*>", re.IGNORECASE)
_SOFT_HYPHEN_RE = re.compile("\u00ad")
_PARA_MARKER_RE = re.compile(r"(?m)^\d{1,4}\|\s?")


def normalize_index_text(text: str) -> str:
    """Text as embedded and BM25-indexed: no <q>/<i> tags, no "16| " markers, no soft hyphens.

    The stored payload text keeps all of these. A soft hyphen would split a
    word into two BM25 tokens.
    """
    stripped = _TAG_STRIP_RE.sub("", text or "")
    stripped = _PARA_MARKER_RE.sub("", stripped)
    return _SOFT_HYPHEN_RE.sub("", stripped)


def bm25_document(text: str) -> dict[str, Any]:
    """Qdrant inference object for one text (document or query side)."""
    return {"text": text, "model": BM25_MODEL, "options": dict(BM25_OPTIONS)}
