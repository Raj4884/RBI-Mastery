import json
from pathlib import Path

import pytest

from rbi_rag.embeddings import HashingEmbedder
from rbi_rag.evaluate import (
    GoldItem,
    bootstrap_ci,
    check_baseline,
    first_relevant_rank,
    is_relevant,
    load_gold,
    run_grid,
    save_baseline,
    score_ranks,
    to_markdown,
)
from rbi_rag.models import Chunk, Hit

from .conftest import DEMO_GOLD


def _hit(doc: str, page: int, rank: int) -> Hit:
    return Hit(Chunk(f"{doc}:p{page}:c0", doc, page, "text"), 1.0 / rank, rank)


def test_relevance_needs_same_doc_and_page():
    gold = GoldItem("q", "?", "a", (2, 3))
    assert is_relevant(_hit("a", 3, 1).chunk, gold)
    assert not is_relevant(_hit("a", 4, 1).chunk, gold)
    assert not is_relevant(_hit("b", 2, 1).chunk, gold)


def test_first_relevant_rank():
    gold = GoldItem("q", "?", "a", (2,))
    hits = [_hit("a", 1, 1), _hit("b", 2, 2), _hit("a", 2, 3)]
    assert first_relevant_rank(hits, gold) == 3
    assert first_relevant_rank(hits[:2], gold) is None


def test_hit_at_k_and_mrr_by_hand():
    # ranks: found at 1, found at 2, found at 5, missed
    scores = score_ranks([1, 2, 5, None], ks=[1, 3, 5])
    assert scores["hit@1"] == pytest.approx(0.25)
    assert scores["hit@3"] == pytest.approx(0.5)
    assert scores["hit@5"] == pytest.approx(0.75)
    assert scores["mrr"] == pytest.approx((1 + 0.5 + 0.2 + 0) / 4)


def test_rank_beyond_largest_k_counts_as_miss():
    scores = score_ranks([6], ks=[1, 3, 5])
    assert scores["hit@5"] == 0.0 and scores["mrr"] == 0.0


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = [1.0] * 30 + [0.0] * 10
    lo, hi = bootstrap_ci(values)
    assert lo < 0.75 < hi
    assert bootstrap_ci(values) == (lo, hi)


def test_load_gold_validates(tmp_path: Path):
    good = tmp_path / "g.jsonl"
    good.write_text(
        json.dumps({"id": "a", "question": "q?", "doc_id": "D1", "pages": [1], "split": "dev"})
        + "\n"
        + json.dumps({"id": "b", "question": "q2?", "doc_id": "d1", "pages": [2]})
        + "\n",
        encoding="utf-8",
    )
    assert len(load_gold(good, "all")) == 2
    assert [g.id for g in load_gold(good, "dev")] == ["a"]
    assert [g.id for g in load_gold(good, "test")] == ["b"]
    assert load_gold(good, "all")[0].doc_id == "d1"

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "question": "q"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_gold(bad)

    dup = tmp_path / "dup.jsonl"
    row = json.dumps({"id": "a", "question": "q", "doc_id": "d", "pages": [1]})
    dup.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_gold(dup)


def test_baseline_regression_detected(tmp_path: Path):
    rows = [{"chunk_words": 60, "retriever": "tfidf", "hit@5": 0.9, "mrr": 0.8}]
    path = tmp_path / "base.json"
    save_baseline(rows, [1, 5], path)
    assert check_baseline(rows, [1, 5], path, 0.02) == []
    worse = [{"chunk_words": 60, "retriever": "tfidf", "hit@5": 0.9, "mrr": 0.7}]
    problems = check_baseline(worse, [1, 5], path, 0.02)
    assert len(problems) == 1 and "mrr" in problems[0]


def test_grid_on_demo_corpus_finds_most_answers(demo_pages):
    """Smoke test on the fictional demo corpus (not a real-world result)."""
    gold = load_gold(DEMO_GOLD)
    rows = run_grid(
        demo_pages, gold, HashingEmbedder(), [60, 120], ["tfidf", "dense", "hybrid"], [1, 3, 5]
    )
    assert len(rows) == 6
    for row in rows:
        assert row["n_questions"] == len(gold)
        assert row["hit@5"] >= 0.75, row
    assert "MRR" in to_markdown(rows, [1, 3, 5], "hash", 3)


def test_unknown_retriever_rejected(demo_pages):
    with pytest.raises(ValueError):
        run_grid(demo_pages, load_gold(DEMO_GOLD), HashingEmbedder(), [60], ["bm25"], [5])
