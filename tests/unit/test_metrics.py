import math

import pytest

from rag_eval_lab.evaluation.metrics import mean, mrr_at_k, ndcg_at_k, recall_at_k


def test_ndcg_perfect() -> None:
    qrels = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b", "x"], qrels, 10) == pytest.approx(1.0)


def test_ndcg_known_value() -> None:
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    value = ndcg_at_k(["a", "b", "c"], {"b": 1, "c": 1}, 3)
    assert value == pytest.approx(expected, abs=1e-4)
    assert value == pytest.approx(0.6934, abs=1e-4)


def test_mrr_first_relevant_at_3() -> None:
    assert mrr_at_k(["x", "y", "a", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(1 / 3)


def test_mrr_none_in_top_k() -> None:
    assert mrr_at_k(["x", "y", "a"], {"a": 1}, 2) == 0.0


def test_recall_partial() -> None:
    assert recall_at_k(["a", "x", "y"], {"a": 1, "b": 1}, 10) == pytest.approx(0.5)


def test_no_relevant_docs_returns_zero() -> None:
    ranking = ["a", "b"]
    assert ndcg_at_k(ranking, {}, 10) == 0.0
    assert mrr_at_k(ranking, {}, 10) == 0.0
    assert recall_at_k(ranking, {}, 10) == 0.0
    # Documents judged non-relevant (rel == 0) do not count as relevant either.
    assert recall_at_k(ranking, {"a": 0}, 10) == 0.0


def test_k_truncates() -> None:
    ranking = ["x", "a"]
    qrels = {"a": 1}
    assert mrr_at_k(ranking, qrels, 1) == 0.0
    assert recall_at_k(ranking, qrels, 1) == 0.0
    assert ndcg_at_k(ranking, qrels, 1) == 0.0
    assert recall_at_k(ranking, qrels, 2) == 1.0


def test_mean() -> None:
    assert mean([1.0, 2.0, 3.0]) == pytest.approx(2.0)
    assert mean([]) == 0.0
