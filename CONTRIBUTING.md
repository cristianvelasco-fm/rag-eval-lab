# Contributing

Thanks for your interest in rag-eval-lab. This guide covers the local setup, the checks a change must pass, and how changes are proposed.

## Development setup

You need Python 3.11 or 3.12 and Docker (for the database).

```bash
pip install -e ".[dev]"
pre-commit install      # ruff and mypy run on every commit
make db                 # start only the database and wait until it is healthy
```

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

`make eval` checks the result against `evals/baseline.json` and fails on a regression. CI runs the same gate.

- Update `evals/baseline.json` and `docs/results.md` with `make baseline` only intentionally, and explain the change in the pull request.
- Never commit the dataset or anything derived from it (corpus, queries, chunks, embeddings). SciFact is licensed CC BY-NC 2.0 and is downloaded at run time; see [ADR-0002](docs/adr/0002-scifact-download-only.md). Tests use the synthetic fixtures in `tests/fixtures/`.

## Workflow

1. Branch from `main` using a descriptive prefix: `feat/...`, `fix/...`, `docs/...`, `chore/...`.
2. Make small, atomic commits that follow [Conventional Commits](https://www.conventionalcommits.org/), for example `fix(retrieval): handle empty query`.
3. Add or update tests for the behavior you change.
4. Open a pull request and fill in the template: context, decision, and how it was tested.
5. Wait for CI to be green (lint, mypy, unit tests on 3.11 and 3.12, integration, evaluation gate, Docker smoke test).

## Architecture decisions

A change that alters the architecture or a trade-off recorded earlier needs a new ADR in [docs/adr/](docs/adr/). Copy the format of an existing one (Status, Context, Decision, Alternatives considered, Consequences), use the next number, and add it to the table in [docs/adr/README.md](docs/adr/README.md).

## Changelog

Add a line under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for every user-visible change, following Keep a Changelog.

## Security

Do not report vulnerabilities in public issues or pull requests. Follow [SECURITY.md](SECURITY.md) instead.
