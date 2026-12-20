# ADR-0005: Per-row regression gate in CI

- **Status:** Accepted, amended by [ADR-0013](0013-fast-pr-ci-nightly-full-evaluation.md): the SciFact gate runs nightly, on release and baseline pull requests, not on every pull request
- **Date:** 2026-12-17

## Context

The results table is the main artifact of the project. If it can drift silently, it stops
being evidence. A change to chunking, fusion, the embedder or the database image can move
the numbers without any test failing, so CI must recompute them and compare.

## Decision

- **CI rebuilds the full SciFact index and re-runs the evaluation** (`make index`,
  `make eval`, job `evals` in `.github/workflows/ci.yml`).
- **The gate is per strategy.** `check_regression` compares the nDCG@10 of each row
  against `evals/baseline.json` and fails if any row is below `baseline - 0.01`. An
  aggregate or an average would let one strategy regress behind an improvement in another.
- **Tolerance 0.01** absorbs CPU numerical drift in ONNX inference without hiding real
  changes. Two consecutive runs on one machine gave identical results.
- **Improvements never fail.** A row above its baseline passes. A strategy with no
  baseline entry fails.
- **The baseline is pinned to the run it describes.** It stores the dataset and the
  embedder name and version (`BAAI/bge-small-en-v1.5@fastembed-0.10.0`). If either does
  not match the current run, the check fails with an error instead of comparing unlike
  numbers.
- **The baseline changes on purpose.** `make baseline` rewrites `evals/baseline.json` and
  `docs/results.md`; the change goes through a pull request with a justification, so a
  metric movement is always a reviewed diff.
- **Latency is deliberately not gated.** Timings on shared CI runners are
  non-deterministic and would make the gate flaky. The gate covers quality only.
- **Caching.** The dataset is cached by its pinned sha256 and the embedding model by name
  and version, so a cache hit cannot serve a different artifact. The report is uploaded as
  a build artifact.

## Alternatives considered

- **Require `results.md` to be byte-identical.** Brittle against harmless numerical
  noise. Rejected in favour of a tolerance.
- **Gate on a single headline number.** Hides per-strategy regressions. Rejected.
- **Evaluate a fixed subset of queries for speed.** Once the index exists, the 300
  queries evaluate in about 34 s; indexing dominates (7m27s for the full corpus on a CPU
  laptop). A subset would not save the expensive part.

## Consequences

- A change that improves one strategy and degrades another fails CI even if the average
  improves. That is intended.
- Updating the baseline is a small, visible diff, but it relies on review to catch a
  baseline updated to hide a regression.
- The tolerance means regressions smaller than 0.01 nDCG@10 are not detected.
- The check validates `dataset` and `embedder`; the index (chunking profile) is recorded
  in the baseline but is not compared against the run.
