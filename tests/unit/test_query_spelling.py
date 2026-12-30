"""Query respelling must match ragprep, which respells the indexed text."""
from __future__ import annotations

import json

import pytest

from app.retrieval.utils import query_spelling as qs

EXAMPLES = json.loads(qs._DATA.read_text(encoding="utf-8"))["examples"]


@pytest.mark.parametrize(("old", "new"), EXAMPLES)
def test_matches_ragprep(old: str, new: str) -> None:
    assert qs.respell(old) == new


def test_modern_query_stays_as_typed() -> None:
    assert qs.with_modern_spelling("Was ist Intuition?") == "Was ist Intuition?"


def test_old_query_gets_the_modern_words_added() -> None:
    assert qs.with_modern_spelling("Theil und Maaß") == "Theil und Maaß Teil Maß"
