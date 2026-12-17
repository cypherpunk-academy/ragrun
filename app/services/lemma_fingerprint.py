"""Paragraph lemma fingerprint: first and last five normalized words.

Python copy of ragprep ``paragraphLemmaFingerprint`` (src/lib/paragraphChapterMatcher.ts),
which fills ``rag_paragraphs.lemma_fingerprint``. Both must produce the same
result: comment anchors (plan suche-lesen-web §4) compare against the stored
values. "Lemma" means a normalized word form (lower case, no punctuation at the
edges, no soft hyphens), not a real lemma.
"""
from __future__ import annotations

import re
from typing import TypedDict

FINGERPRINT_SIZE = 5

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
# Strip everything but Unicode letters/digits at the edges (\p{L}\p{N} in the TS original).
_EDGE_NON_ALNUM_RE = re.compile(r"^(?:[^\w]|_)+|(?:[^\w]|_)+$")


class LemmaFingerprint(TypedDict):
    head: list[str]
    tail: list[str]


def normalize_for_compare(text: str | None) -> str:
    s = (text or "").replace("­", "")
    s = _TAG_RE.sub("", s)
    s = _WS_RE.sub(" ", s).strip()
    return s.lower()


def normalize_lemma(token: str) -> str:
    return _EDGE_NON_ALNUM_RE.sub("", token.lower())


def lemmas(text: str | None) -> list[str]:
    tokens = [t for t in normalize_for_compare(text).split(" ") if t]
    return [lem for lem in (normalize_lemma(t) for t in tokens) if lem]


def paragraph_lemma_fingerprint(text: str | None) -> LemmaFingerprint:
    lem = lemmas(text)
    return {"head": lem[:FINGERPRINT_SIZE], "tail": lem[-FINGERPRINT_SIZE:]}


def range_anchor(from_fp: LemmaFingerprint, to_fp: LemmaFingerprint) -> LemmaFingerprint:
    """Anchor of a paragraph range: head of the first, tail of the last paragraph."""
    return {"head": list(from_fp.get("head") or []), "tail": list(to_fp.get("tail") or [])}
