import pytest

from rag_eval_lab.retrieve.fusion import Hit, aggregate_max, linear, rrf


def test_aggregate_max_keeps_best_chunk() -> None:
    hits = aggregate_max([("a", 0.2), ("b", 0.5), ("a", 0.9), ("b", 0.1)])
    assert hits == [Hit("a", 0.9), Hit("b", 0.5)]


def test_aggregate_ties_sorted_by_id() -> None:
    hits = aggregate_max([("c", 1.0), ("a", 1.0), ("b", 1.0)])
    assert [h.doc_id for h in hits] == ["a", "b", "c"]


def test_rrf_known_scores() -> None:
    lists = [[Hit("a", 9.0), Hit("b", 5.0)], [Hit("a", 0.9), Hit("c", 0.1)]]
    hits = {h.doc_id: h.score for h in rrf(lists)}
    assert hits["a"] == pytest.approx(2 / 61)
    assert hits["b"] == pytest.approx(1 / 62)
    assert hits["c"] == pytest.approx(1 / 62)


def test_rrf_with_empty_list_equals_other_order() -> None:
    other = [Hit("x", 3.0), Hit("y", 2.0), Hit("z", 1.0)]
    fused = rrf([other, []])
    assert [h.doc_id for h in fused] == ["x", "y", "z"]


def test_rrf_ties_sorted_by_id() -> None:
    fused = rrf([[Hit("b", 1.0)], [Hit("a", 1.0)]])
    assert [h.doc_id for h in fused] == ["a", "b"]
    assert fused[0].score == fused[1].score


def test_linear_constant_scores_no_div_zero() -> None:
    fused = linear([Hit("a", 2.0), Hit("b", 2.0)], [Hit("a", 7.0)])
    scores = {h.doc_id: h.score for h in fused}
    assert scores["a"] == pytest.approx(1.0)
    assert scores["b"] == pytest.approx(0.5)


def test_linear_missing_doc_counts_zero() -> None:
    lexical = [Hit("a", 10.0), Hit("b", 0.0)]
    dense = [Hit("c", 1.0), Hit("a", 0.0)]
    scores = {h.doc_id: h.score for h in linear(lexical, dense, alpha=0.5)}
    assert scores["a"] == pytest.approx(0.5)
    assert scores["b"] == pytest.approx(0.0)
    assert scores["c"] == pytest.approx(0.5)
    assert [h.doc_id for h in linear(lexical, dense)] == ["a", "c", "b"]


def test_linear_both_empty_returns_empty() -> None:
    assert linear([], []) == []
