# Contributing

Thanks for your interest in rag-eval-lab. This guide covers the local setup, the checks a change must pass, and how changes are proposed.

## Development setup

You need Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/) and Docker (for the database).

```bash
uv sync --extra dev     # installs the versions pinned in uv.lock, the ones CI uses
pre-commit install      # ruff and mypy run on every commit
make db                 # start only the database and wait until it is healthy
```

Without uv, `pip install -e ".[dev]"` also works but resolves the latest compatible versions, which can differ from CI. To update a dependency, run `uv lock --upgrade-package <name>` and commit `uv.lock` ([ADR-0015](docs/adr/0015-ci-installs-from-the-lockfile.md)).

Run `make help` to list every target.

## Running checks

```bash
make lint        # ruff check, ruff format --check, mypy
make test-unit   # tests that need no database
make test        # full suite (needs make db)
```

`make test` runs against a separate throwaway `rag_test` database, created on demand by `make test-db`, so it never touches the evaluation index in `rag`.

## Evaluation changes

Any change that can move retrieval numbers (chunking, tokenization, embeddings, scoring, fusion, ranking, SQL) must be validated against the full index:

```bash
make db
make index && make eval
```

`make eval` checks the result against `evals/baseline.json` and fails on a regression. CI runs the same gate every night and on demand ([ADR-0013](docs/adr/0013-fast-pr-ci-nightly-full-evaluation.md)); every pull request runs only `make eval-mini`, the same evaluation on a synthetic fixture with the offline embedder, which needs the database (`make db`) and no download.

### Requesting the full evaluation on a pull request

The SciFact evaluation takes too long for every pull request. It runs automatically when a pull request changes `evals/baseline.json`, `docs/results.md` or `uv.lock`. For any other change that can move retrieval (chunking, SQL, embeddings, fusion, ranking) and for release pull requests, a maintainer adds the `full-eval` label; the `evals-full` workflow then runs on that pull request and on each new push to it. Maintainers can also start it by hand from the Actions tab (`workflow_dispatch`). If the mini baseline has to change, regenerate it with the same flow as the SciFact one:

```bash
RAG_EMBEDDER=hash python -m rag_eval_lab.evaluation --dataset-path tests/fixtures/mini_beir --ingest --update-baseline evals/baseline-mini.json
```

- Update `evals/baseline.json` and `docs/results.md` with `make baseline` only intentionally, and explain the change in the pull request.
- Never commit the dataset or anything derived from it (corpus, queries, chunks, embeddings). SciFact is licensed CC BY-NC 2.0 and is downloaded at run time; see [ADR-0002](docs/adr/0002-scifact-download-only.md). Tests use the synthetic fixtures in `tests/fixtures/`.

## Workflow

1. Branch from `main` using a descriptive prefix: `feat/...`, `fix/...`, `docs/...`, `chore/...`.
2. Make small, atomic commits that follow [Conventional Commits](https://www.conventionalcommits.org/), for example `fix(retrieval): handle empty query`.
3. Add or update tests for the behavior you change.
4. Open a pull request and fill in the template: context, decision, and how it was tested.
5. Wait for CI to be green (lint, mypy, unit tests on 3.11 and 3.12, integration, mini evaluation, Docker smoke test), plus the `evals-full` workflow when the pull request is labelled `full-eval` or changes the baseline.

## Architecture decisions

A change that alters the architecture or a trade-off recorded earlier needs a new ADR in [docs/adr/](docs/adr/). Copy the format of an existing one (Status, Context, Decision, Alternatives considered, Consequences), use the next number, and add it to the table in [docs/adr/README.md](docs/adr/README.md).

## Changelog

Add a line under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for every user-visible change, following Keep a Changelog.

## Security

Do not report vulnerabilities in public issues or pull requests. Follow [SECURITY.md](SECURITY.md) instead.
