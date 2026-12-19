"""Paired significance tests over per-query scores (nDCG@10 and answer F1) for the results page."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from rag_eval_lab.evaluation.runner import ABLATION_STRATEGY, Report, RowResult

N_PERMUTATIONS = 10_000
SEED = 0
ALPHA = 0.05

# Differences below this are float noise, not evidence; it keeps ties from flipping the count.
_EPS = 1e-12
# Permutations are drawn in blocks so the sign matrix stays small.
_BLOCK = 1_000


@dataclass(frozen=True)
class Pair:
    """A comparison between `first` and `second`; the delta is `second - first`."""

    label: str
    first: str
    second: str


@dataclass(frozen=True)
class Comparison:
    """A tested pair: mean score difference with its raw and Holm-adjusted p-value."""

    label: str
    delta: float
    p_value: float
    p_holm: float


# Neighbouring rows of the main table (strategy names), plus ts_rank against BM25, the big gap,
# and the two answer extractors (compared on their per-query F1).
MAIN_PAIRS: tuple[Pair, ...] = (
    Pair("ts_rank vs BM25", "ts_rank", "bm25"),
    Pair("BM25 vs Dense", "bm25", "dense"),
    Pair("Dense vs Hybrid RRF", "dense", "hybrid_rrf"),
    Pair("Hybrid RRF vs Hybrid linear", "hybrid_rrf", "hybrid_linear"),
    Pair("Hybrid linear vs + reranker", "hybrid_linear", "hybrid_linear_rerank"),
    Pair("Answer: lead vs similarity", "lead", "similarity"),
)

# Chunking profiles (index names) compared on `ABLATION_STRATEGY`.
ABLATION_PAIRS: tuple[Pair, ...] = (
    Pair("Chunking: fixed-256 vs fixed-128", "fixed-256", "fixed-128"),
    Pair("Chunking: fixed-256 vs sentence-128", "fixed-256", "sentence-128"),
)


def paired_randomisation_test(
    first: Mapping[str, float],
    second: Mapping[str, float],
    n_permutations: int = N_PERMUTATIONS,
    seed: int = SEED,
) -> tuple[float, float]:
    """Two-sided paired sign-flip randomisation test on per-query scores.

    Under the null hypothesis the sign of each per-query difference is arbitrary, so the
    observed mean difference (`second - first`) is compared with the mean difference under
    `n_permutations` random sign flips. Returns `(mean_difference, p_value)` with
    `p = (count(|permuted mean| >= |observed mean|) + 1) / (n_permutations + 1)`, so p is
    never zero. The same `seed` always gives the same p-value.

    Raises:
        ValueError: if the two score maps do not cover the same, non-empty set of queries.
    """
    if first.keys() != second.keys():
        raise ValueError("the two rows must score the same set of queries")
    if not first:
        raise ValueError("no queries to compare")
    query_ids = sorted(first)
    diffs = np.array([second[q] - first[q] for q in query_ids], dtype=np.float64)
    observed = float(diffs.mean())

    rng = np.random.default_rng(seed)
    extreme = 0
    remaining = n_permutations
    while remaining > 0:
        size = min(_BLOCK, remaining)
        signs = rng.integers(0, 2, size=(size, diffs.size), dtype=np.int8) * 2 - 1
        means = (signs @ diffs) / diffs.size
        extreme += int(np.count_nonzero(np.abs(means) >= abs(observed) - _EPS))
        remaining -= size
    return observed, (extreme + 1) / (n_permutations + 1)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order of `p_values`.

    The i-th smallest of m p-values is multiplied by `m - i`; a running maximum keeps the
    adjusted values monotone and each is capped at 1.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _row(report: Report, strategy: str) -> RowResult | None:
    return next((row for row in report.rows if row.strategy == strategy), None)


def compare(report: Report, ablation: Sequence[Report] = ()) -> list[Comparison]:
    """Test every pair of `MAIN_PAIRS` and `ABLATION_PAIRS` that the reports can answer.

    Main pairs compare strategies on the main index, or answer extractors when the report has
    an answer evaluation; ablation pairs compare `ABLATION_STRATEGY`
    across indexes. A pair is skipped when a row is missing or has no per-query scores. The
    Holm adjustment covers exactly the comparisons returned.
    """
    by_strategy: dict[str, dict[str, float]] = {
        row.strategy: row.per_query_ndcg_at_10 for row in report.rows
    }
    if report.answers is not None:  # extractor names never collide with strategy names
        by_strategy.update({row.extractor: row.per_query_f1 for row in report.answers.rows})
    by_index: dict[str, dict[str, float]] = {}
    main_row = _row(report, ABLATION_STRATEGY)
    if main_row is not None:
        by_index[report.index_name] = main_row.per_query_ndcg_at_10
    for extra in ablation:
        extra_row = _row(extra, ABLATION_STRATEGY)
        if extra_row is not None:
            by_index[extra.index_name] = extra_row.per_query_ndcg_at_10

    tested: list[tuple[str, float, float]] = []
    for pairs, scores in ((MAIN_PAIRS, by_strategy), (ABLATION_PAIRS, by_index)):
        for pair in pairs:
            a, b = scores.get(pair.first), scores.get(pair.second)
            if not a or not b:
                continue
            delta, p_value = paired_randomisation_test(a, b)
            tested.append((pair.label, delta, p_value))
    adjusted = holm_adjust([p for _, _, p in tested])
    return [
        Comparison(label, delta, p, p_holm)
        for (label, delta, p), p_holm in zip(tested, adjusted, strict=True)
    ]
