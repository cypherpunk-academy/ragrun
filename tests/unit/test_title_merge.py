"""Title hits are a weighted RRF list in search_corpus, capped per chapter (§1b)."""
from __future__ import annotations

from app.services.app_search_service import _merge_title_and_hybrid


def _hit(cid: str, score: float = 0.0, seg: str = "Kap", sid: str = "s1") -> dict:
    return {"chunk_id": cid, "score": score, "segment_title": seg, "source_id": sid}


def test_title_only_chunks_are_capped_per_chapter():
    titles = [_hit(f"t{i}") for i in range(10)]
    out = _merge_title_and_hybrid(titles, [], {}, title_weight=1.0, limit=10)
    assert [h["chunk_id"] for h in out] == ["t0", "t1"]


def test_title_chunk_in_hybrid_pool_adds_both_scores_and_is_not_capped():
    titles = [_hit("t0"), _hit("t1"), _hit("both")]
    hybrid = [_hit("h1", 0.030, seg="Anderes")]
    scores = {"h1": 0.030, "both": 0.025}
    out = _merge_title_and_hybrid(titles, hybrid, scores, title_weight=1.0, limit=10)
    ids = [h["chunk_id"] for h in out]
    assert ids[0] == "both"  # 0.025 + 1/63 beats 0.030 and the title-only chunks
    assert set(ids) == {"both", "h1", "t0", "t1"}
    assert out[0]["title_match"] is True


def test_strong_hybrid_hit_can_outrank_title_hit():
    titles = [_hit("t0")]
    hybrid = [_hit("h1", 0.0328, seg="Anderes")]
    out = _merge_title_and_hybrid(titles, hybrid, {"h1": 0.0328}, title_weight=1.0, limit=10)
    assert [h["chunk_id"] for h in out] == ["h1", "t0"]


def test_zero_weight_keeps_hybrid_order_first():
    titles = [_hit("t0")]
    hybrid = [_hit("h1", 0.02, seg="Anderes")]
    out = _merge_title_and_hybrid(titles, hybrid, {"h1": 0.02}, title_weight=0.0, limit=10)
    assert [h["chunk_id"] for h in out] == ["h1", "t0"]


def test_limit_applies_after_merge():
    titles = [_hit("t0", seg="A"), _hit("t1", seg="B"), _hit("t2", seg="C")]
    out = _merge_title_and_hybrid(titles, [], {}, title_weight=1.0, limit=2)
    assert [h["chunk_id"] for h in out] == ["t0", "t1"]


def test_exact_work_title_outranks_strong_hybrid_hits():
    titles = [_hit("t0", seg="I. Kapitel"), _hit("t1", seg="II. Kapitel")]
    for t in titles:
        t["title"] = "Die Kernpunkte der sozialen Frage"
    hybrid = [_hit("h1", 0.0328, seg="Anderes", sid="s2")]
    out = _merge_title_and_hybrid(
        titles, hybrid, {"h1": 0.0328}, title_weight=1.0, limit=10,
        query="Die Kernpunkte der  sozialen Frage",
    )
    assert [h["chunk_id"] for h in out] == ["t0", "t1", "h1"]


def test_title_without_article_counts_as_exact():
    titles = [_hit("t0", seg="Die Aufgaben der Betriebsräte")]
    hybrid = [_hit("h1", 0.0328, seg="Anderes", sid="s2")]
    out = _merge_title_and_hybrid(
        titles, hybrid, {"h1": 0.0328}, title_weight=1.0, limit=10, query="Aufgaben der Betriebsräte"
    )
    assert out[0]["chunk_id"] == "t0"


def test_short_word_inside_long_title_is_partial():
    titles = [_hit("t0", seg="Die Aufgaben der Betriebsräte in der Gegenwart")]
    hybrid = [_hit("h1", 0.0328, seg="Anderes", sid="s2")]
    out = _merge_title_and_hybrid(
        titles, hybrid, {"h1": 0.0328}, title_weight=1.0, limit=10, query="Betriebsräte"
    )
    assert out[0]["chunk_id"] == "h1"


def test_phrase_share_counts_query_shingles_in_text():
    from app.retrieval.utils.ga_ranking import phrase_share

    text = "Anthroposophie ist ein Erkenntnisweg, der das Geistige im Menschenwesen führen möchte."
    assert phrase_share("Anthroposophie ist ein Erkenntnisweg der das Geistige", text) == 1.0
    assert phrase_share("Anthroposophie ist ein Holzweg der das Geistige", text) < 1.0
    assert phrase_share("Anthroposophie Erkenntnisweg", text) == 0.0  # too short
