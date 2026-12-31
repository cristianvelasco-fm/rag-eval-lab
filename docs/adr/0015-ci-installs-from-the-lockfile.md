# ADR-0015: CI installs the locked dependencies

- **Status:** Accepted
- **Date:** 2026-12-31
- **Amends:** [ADR-0013](0013-fast-pr-ci-nightly-full-evaluation.md)

## Context

The nightly `evals-full` run of 2026-12-31 failed with `baseline embedder
'BAAI/bge-small-en-v1.5@fastembed-0.10.0' does not match this run ('...@fastembed-0.10.1')`.
`fastembed` 0.10.1 had been released the evening before. CI installed the project with
`pip install -e ".[dev]"` and `pyproject.toml` only says `fastembed>=0.3`, so pip took the newest
release, while `uv.lock` still pinned 0.10.0. The metrics were in fact unchanged (nDCG@10 within
rounding of the baseline), but the guard rejected the run, as it is meant to: the baseline names
the embedder it was recorded with, and a different version may embed differently.

The failure exposed a deeper inconsistency. The Dockerfile installs with `uv sync --frozen`, the
baseline is recorded with the locked versions, and the index cache key of
[ADR-0013](0013-fast-pr-ci-nightly-full-evaluation.md) reads the fastembed version from
`uv.lock`; only CI resolved its own versions. A cached index built with one fastembed version
could therefore be restored and queried with another, and the same commit could give different
numbers on two days.

## Decision

- **CI installs exactly what `uv.lock` pins.** Every job that needs the project uses
  `astral-sh/setup-uv` with the uv version of the Dockerfile (0.14.0), activates the environment
  so `ruff`, `mypy`, `pytest` and `python` keep working as they are, and runs
  `uv sync --locked --extra dev`. `--locked` also fails the job when `uv.lock` is out of date
  with `pyproject.toml`.
- **The model cache key follows the lockfile.** `evals-full` reads the fastembed version from
  `uv.lock` before restoring the embedding model, and uses it in that cache key as well as in the
  index cache key, so a lockfile bump invalidates both.
- **A lockfile change runs the full evaluation.** A pull request that changes `uv.lock` triggers
  `evals-full` like one that changes the baseline, because that is where a different embedder,
  tokenizer or runtime enters. If the embedder changed, the baseline is re-recorded in the same
  pull request.
- **Dependabot updates the lockfile.** The `pip` ecosystem entry becomes `uv`, so dependency
  updates arrive as changes to `uv.lock` (and to `pyproject.toml` only when a release falls
  outside a constraint).

## Alternatives considered

- **Re-record the baseline with fastembed 0.10.1.** It removes the symptom, and fails again on
  the next release of any dependency that touches the numbers.
- **Pin `fastembed==` in `pyproject.toml`.** It narrows the range for people who install the
  package as a library and covers only one dependency; the tokenizer, ONNX runtime and numerics
  libraries can move the numbers just as well.
- **Prefix every step with `uv run` instead of activating the environment.** It works, but
  touches every command in both workflows, including the `make` targets that take
  `PYTHON=python`, for no gain.

## Consequences

- Dependencies reach CI only through a change to `uv.lock`, which runs the full evaluation and,
  when the embedder changed, comes with a re-recorded baseline. The same commit gives the same
  numbers on any day.
- The nightly gate keeps its meaning: it fails when a change on `main` moves the numbers, not
  when an upstream release appears.
- Local development with `pip install -e ".[dev]"` still resolves the latest compatible
  versions and can disagree with CI; `uv sync --extra dev` is the recommended setup.
- The pip cache of `setup-python` is replaced by the cache of `setup-uv`, which is keyed on
  `uv.lock`.
- Tests are not run against the newest compatible versions any more, so incompatibilities with
  an upstream release show up when Dependabot proposes the lockfile update instead of on an
  unrelated pull request.
