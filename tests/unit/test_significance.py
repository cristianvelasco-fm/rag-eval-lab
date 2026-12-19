from dataclasses import replace

import pytest

from rag_eval_lab.evaluation.report import render_markdown
from rag_eval_lab.evaluation.runner import (
    ABLATION_INDEXES,
    ABLATION_STRATEGY,
    ROWS,
    AnswerReport,
    AnswerRow,
    Report,
    RowResult,
)
from rag_eval_lab.evaluation.significance import (
    ABLATION_PAIRS,
    MAIN_PAIRS,
    compare,
    holm_adjust,
    paired_randomisation_test,
)
from rag_eval_lab.retrieve.search import Strategy

QUERIES = [f"q{i:03d}" for i in range(60)]


def _scores(offset: float = 0.0) -> dict[str, float]:
    """Deterministic per-query scores in [0, 1) that vary across queries."""
    return {q: ((i * 7) % 20) / 20 * 0.5 + offset for i, q in enumerate(QUERIES)}


def _report(index_name: str, rows: list[RowResult]) -> Report:
    return Report(
        dataset="scifact",
        index_name=index_name,
        rows=rows,
        n_queries=len(QUERIES),
        embedder="hash-384",
        pg_search_version="0.28.2",
        git_commit=None,
        timestamp="2026-01-02T03:04:05Z",
        duration_s=1.0,
    )


def _row(label: str, strategy: Strategy, scores: dict[str, float]) -> RowResult:
    mean = sum(scores.values()) / len(scores)
    return RowResult(label, strategy, mean, 0.5, 0.9, scores)


def _reports() -> tuple[Report, list[Report]]:
    main = _report(
        "fixed-256",
        [_row(label, strategy, _scores(i * 0.01)) for i, (label, strategy) in enumerate(ROWS)],
    )
    label = next(label for label, strategy in ROWS if strategy == ABLATION_STRATEGY)
    ablation = [
        _report(name, [_row(label, ABLATION_STRATEGY, _scores(-0.02 * (i + 1)))])
        for i, name in enumerate(ABLATION_INDEXES)
    ]
    return main, ablation


def test_identical_rows_give_p_one() -> None:
    scores = _scores()
    delta, p = paired_randomisation_test(scores, dict(scores))
    assert delta == 0.0
    assert p == 1.0


def test_constant_shift_gives_tiny_p() -> None:
    first = _scores()
    second = {q: v + 0.1 for q, v in first.items()}
    delta, p = paired_randomisation_test(first, second, n_permutations=2_000)
    assert delta == pytest.approx(0.1)
    assert p == pytest.approx(1 / 2_001)


def test_test_is_symmetric() -> None:
    first = _scores()
    second = {q: v + (0.05 if i % 3 else -0.02) for i, (q, v) in enumerate(first.items())}
    delta_ab, p_ab = paired_randomisation_test(first, second)
    delta_ba, p_ba = paired_randomisation_test(second, first)
    assert p_ab == p_ba
    assert delta_ab == pytest.approx(-delta_ba)


def test_test_is_deterministic_with_seed() -> None:
    first = _scores()
    second = {q: v + (0.03 if i % 2 else -0.02) for i, (q, v) in enumerate(first.items())}
    assert paired_randomisation_test(first, second) == paired_randomisation_test(first, second)


def test_mismatched_queries_raise() -> None:
    with pytest.raises(ValueError, match="same set of queries"):
        paired_randomisation_test({"a": 0.1, "b": 0.2}, {"a": 0.1, "c": 0.2})


def test_empty_scores_raise() -> None:
    with pytest.raises(ValueError, match="no queries"):
        paired_randomisation_test({}, {})


def test_holm_matches_hand_computed_example() -> None:
    # sorted: 0.01*4 = 0.04, 0.02*3 = 0.06, 0.03*2 = 0.06, 0.04*1 = 0.04 -> running max 0.06, 0.06
    assert holm_adjust([0.04, 0.01, 0.03, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])


def test_holm_is_monotone_and_capped_at_one() -> None:
    p_values = [0.5, 0.001, 0.2, 0.9]
    adjusted = holm_adjust(p_values)
    assert adjusted == pytest.approx([1.0, 0.004, 0.6, 1.0])
    ranked = [adjusted[i] for i in sorted(range(4), key=lambda i: p_values[i])]
    assert ranked == sorted(ranked)
    assert all(a >= p for a, p in zip(adjusted, p_values, strict=True))


def test_holm_of_empty_list() -> None:
    assert holm_adjust([]) == []


def test_compare_covers_every_pair_in_order() -> None:
    main, ablation = _reports()
    comparisons = compare(main, ablation)
    labels = [pair.label for pair in (*MAIN_PAIRS, *ABLATION_PAIRS) if pair.first != "lead"]
    assert [c.label for c in comparisons] == labels
    assert all(c.p_holm >= c.p_value for c in comparisons)


def test_compare_tests_the_reranker_against_hybrid_linear() -> None:
    main, _ = _reports()
    comparison = next(c for c in compare(main) if c.label == "Hybrid linear vs + reranker")
    assert comparison.delta == pytest.approx(0.01)


def test_compare_skips_pairs_without_scores() -> None:
    main, _ = _reports()
    comparisons = compare(main)
    assert [c.label for c in comparisons] == [
        pair.label for pair in MAIN_PAIRS if pair.first != "lead"
    ]
    bare = _report("fixed-256", [RowResult(label, s, 0.5, 0.5, 0.9) for label, s in ROWS])
    assert compare(bare) == []


def test_render_markdown_has_significance_section() -> None:
    main, ablation = _reports()
    markdown = render_markdown(main, ablation)
    assert "## Significance" in markdown
    assert "| Comparison | Δ | p | p (Holm) |" in markdown
    assert "| BM25 vs Dense |" in markdown
    assert "10,000 permutations" in markdown
    assert markdown.index("## Chunking ablation") < markdown.index("## Significance")
    assert markdown.index("## Significance") < markdown.index("## Reproduce")


def test_render_markdown_omits_significance_without_scores() -> None:
    bare = _report("fixed-256", [RowResult(label, s, 0.5, 0.5, 0.9) for label, s in ROWS])
    assert "## Significance" not in render_markdown(bare)


def _answers() -> AnswerReport:
    lead = {q: float(i % 2) * 0.5 for i, q in enumerate(QUERIES[:40])}
    similarity = {q: min(1.0, v + 0.25) for q, v in lead.items()}
    rows = [
        AnswerRow("similarity", 0.5, 0.5, 0.6, 0.7, 1.0, similarity),
        AnswerRow("lead", 0.3, 0.3, 0.3, 0.4, 1.0, lead),
    ]
    return AnswerReport(rows, 40, 0.9)


def test_compare_tests_the_answer_extractors_on_f1() -> None:
    main, ablation = _reports()
    with_answers = replace(main, answers=_answers())
    comparisons = compare(with_answers, ablation)
    assert [c.label for c in comparisons] == [pair.label for pair in (*MAIN_PAIRS, *ABLATION_PAIRS)]
    answer = next(c for c in comparisons if c.label == "Answer: lead vs similarity")
    answers = _answers()
    lead, similarity = (row.per_query_f1 for row in reversed(answers.rows))
    expected = sum(similarity.values()) / 40 - sum(lead.values()) / 40
    assert answer.delta == pytest.approx(expected)
    assert answer.p_holm >= answer.p_value
    assert len(comparisons) == len(compare(main, ablation)) + 1


def test_render_markdown_says_which_scores_the_answer_test_uses() -> None:
    main, ablation = _reports()
    markdown = render_markdown(replace(main, answers=_answers()), ablation)
    assert "| Answer: lead vs similarity |" in markdown
    assert "the answer comparison uses the 40 per-query F1 scores" in markdown
    assert "across the 8 comparisons" in markdown
