import pytest

from rag_eval_lab.retrieve.fusion import Hit, aggregate_max, linear, reorder, rerank_prefix, rrf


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


def test_reorder_sorts_by_new_score_and_replaces_scores() -> None:
    hits = [Hit("a", 0.9), Hit("b", 0.5), Hit("c", 0.1)]
    assert reorder(hits, [0.2, 3.0, 1.0]) == [Hit("b", 3.0), Hit("c", 1.0), Hit("a", 0.2)]


def test_reorder_ties_keep_the_input_order() -> None:
    hits = [Hit("z", 0.9), Hit("m", 0.5), Hit("a", 0.1), Hit("k", 0.05)]
    assert [h.doc_id for h in reorder(hits, [1.0, 2.0, 1.0, 2.0])] == ["m", "k", "z", "a"]


def test_reorder_empty_and_length_mismatch() -> None:
    assert reorder([], []) == []
    with pytest.raises(ValueError, match="2 scores for 1 hits"):
        reorder([Hit("a", 1.0)], [1.0, 2.0])


HYBRID = [Hit("a", 0.9), Hit("b", 0.8), Hit("c", 0.7), Hit("d", 0.6)]


def test_rerank_prefix_depth_zero_is_the_identity() -> None:
    assert rerank_prefix(HYBRID, [], 0) == HYBRID


def test_rerank_prefix_reorders_only_the_first_depth_hits() -> None:
    result = rerank_prefix(HYBRID, [0.1, 0.9], 2)
    assert result == [Hit("b", 0.9), Hit("a", 0.1), Hit("c", 0.7), Hit("d", 0.6)]


@pytest.mark.parametrize("depth", [4, 10])
def test_rerank_prefix_depth_at_or_beyond_the_length_reorders_everything(depth: int) -> None:
    scores = [0.1, 0.2, 0.4, 0.3]
    assert rerank_prefix(HYBRID, scores, depth) == reorder(HYBRID, scores)


def test_rerank_prefix_ties_keep_the_hybrid_order() -> None:
    result = rerank_prefix(HYBRID, [1.0, 1.0, 1.0], 3)
    assert [h.doc_id for h in result] == ["a", "b", "c", "d"]


def test_rerank_prefix_rejects_a_mismatch_and_a_negative_depth() -> None:
    with pytest.raises(ValueError, match="1 scores for 2 hits"):
        rerank_prefix(HYBRID, [1.0], 2)
    with pytest.raises(ValueError, match="negative"):
        rerank_prefix(HYBRID, [], -1)
