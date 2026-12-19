# ADR-0008: Paired randomisation test with Holm adjustment

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

Neighbouring rows of the results table differ by 0.01 to 0.03 nDCG@10, and the README could
only call the ordering indicative, because the per-query scores computed by the runner were
averaged and thrown away. [ADR-0007](0007-chunking-ablation.md) had the same gap: it could
say that the chunking profiles were within the gate tolerance, not whether they differ.
Every strategy is scored on the same 300 queries, so the natural comparison is paired.

## Decision

- **Keep the per-query scores.** Each result row carries `per_query_ndcg_at_10` (query id to
  nDCG@10, zero for a query with no relevant document retrieved). They are saved in the JSON
  reports under `evals/reports/`; `baseline.json` is unchanged.
- **A two-sided paired randomisation test.** For two rows scored on the same queries, the
  statistic is the mean of the per-query differences. Under the null hypothesis the sign of
  each difference is arbitrary, so the observed mean is compared with the means obtained by
  random sign flips: `p = (count(|permuted mean| >= |observed mean|) + 1) / (N + 1)` with
  N = 10,000 permutations and a fixed seed, so the results page is deterministic. The two
  rows must cover exactly the same queries, otherwise the test raises `ValueError`.
- **Holm-Bonferroni across the pairs shown.** The page reports six comparisons: `ts_rank`
  vs BM25 and each neighbouring pair of the main table (BM25 vs dense, dense vs hybrid RRF,
  hybrid RRF vs hybrid linear), plus `fixed-256` against `fixed-128` and against
  `sentence-128` on hybrid linear. The pairs are data (`MAIN_PAIRS`, `ABLATION_PAIRS` in
  `evaluation/significance.py`), not choices made in the renderer. The page shows the raw
  and the adjusted p-value; a difference is called significant at p (Holm) < 0.05, a
  convention used for the wording only.
- **Not part of the CI gate.** The section is rendered into `docs/results.md` but is not
  stored in `baseline.json` and does not affect the `--check` exit code.

## Alternatives considered

- **A paired t-test.** Assumes the differences are roughly normal; per-query nDCG@10 is
  bounded, has many exact zeros and ones, and its differences are far from normal.
  Rejected.
- **A bootstrap of the mean difference.** Also assumption-light, but it builds a confidence
  interval around the observed difference rather than an exact test of the null for a
  paired design, and it needs more care with a fixed seed to read as a p-value. Rejected
  in favour of the randomisation test, which is simpler to state and to check.
- **No multiplicity correction.** Six tests at 0.05 each would hand out a spurious
  "significant" about one time in four by chance. Holm is uniformly more powerful than
  Bonferroni and needs no independence assumption. Rejected.
- **Gating on the p-values.** See consequences.

## Consequences

- Result on SciFact: `ts_rank` vs BM25 is significant (+0.311, p (Holm) 0.0006). The
  neighbouring pairs among BM25, dense, hybrid RRF and hybrid linear are not (p (Holm) 0.48,
  0.55 and 1.00), and neither extra chunking profile differs from `fixed-256` (p (Holm) 1.00
  for both). With 300 queries, a gap of 0.01 to 0.03 is not detectable; "not significant"
  means no difference was shown, not that none exists.
- The README states which differences are real instead of calling the ordering indicative.
- The gate stays per-row nDCG@10 with a tolerance ([ADR-0005](0005-per-row-ci-gate.md)). A
  p-value answers a different question: whether two rows differ from each other on this
  sample, not whether a row fell against its own recorded value. Gating on it would also
  make CI depend on the pairs chosen and on the number of comparisons.
- Limits: one dataset and one embedding model, so the p-values say nothing about other
  corpora. Queries are treated as the sampling unit, which assumes they are independent and
  representative; the 300 test queries of SciFact are a sample, not a population. Only the
  listed pairs are tested, so non-neighbouring pairs such as BM25 against hybrid linear make
  no claim.
- `numpy` becomes a direct dependency; it was already installed through `fastembed`.
