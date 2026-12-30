"""Word variants from ragkeep extend BM25 queries."""
from __future__ import annotations

import os

import pytest

from app.retrieval.utils import word_variants as wv


@pytest.fixture
def variants(tmp_path, monkeypatch):
    path = tmp_path / "wortvarianten.yaml"
    monkeypatch.setattr(wv, "variants_path", lambda: path)
    monkeypatch.setattr(wv, "_cache", None)
    path.write_text("- [Gurnemans, Gurnemanz]\n- [Parzival, Parsifal]\n", encoding="utf-8")
    return path


def test_adds_the_other_forms_in_both_directions(variants):
    assert wv.with_word_variants("Lehre des Gurnemanz") == "Lehre des Gurnemanz Gurnemans"
    assert wv.with_word_variants("gurnemans") == "gurnemans Gurnemanz"


def test_genitive_s_is_recognised(variants):
    assert wv.with_word_variants("Parsifals Schweigen") == "Parsifals Schweigen Parzival Parsifal"


def test_other_queries_and_present_forms_stay_unchanged(variants):
    assert wv.with_word_variants("Was ist Freiheit?") == "Was ist Freiheit?"
    assert wv.with_word_variants("Parzival, Parsifal") == "Parzival, Parsifal"


def test_missing_file_changes_nothing(variants):
    variants.unlink()
    assert wv.with_word_variants("Gurnemanz") == "Gurnemanz"


def test_changes_apply_at_once_and_a_broken_file_keeps_the_last_version(variants):
    wv.with_word_variants("x")
    variants.write_text("- [Anfortas, Amfortas]\n", encoding="utf-8")
    os.utime(variants, ns=(1, 1))
    assert wv.with_word_variants("Amfortas") == "Amfortas Anfortas"
    variants.write_text("- [Anfortas, Amfortas\n", encoding="utf-8")
    os.utime(variants, ns=(2, 2))
    assert wv.with_word_variants("Amfortas") == "Amfortas Anfortas"
