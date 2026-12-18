# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Baseline checks reject a different index (chunking profile), alongside dataset and embedder
  mismatches.
- Dataset download retries transient network errors (connection failures, timeouts,
  HTTP 429 and 5xx) up to 3 attempts with exponential backoff; checksum mismatches and
  other HTTP errors still fail immediately.

### Changed

- Dependabot no longer proposes Python minor or major bumps of the Docker base image;
  patch updates are still proposed.

## [0.1.0] - 2026-12-18

### Added

- Retrieval strategies over a single PostgreSQL store: BM25 (`pg_search`), `ts_rank_cd`
  (native full-text search), dense (pgvector HNSW, cosine), and hybrid retrieval with
  Reciprocal Rank Fusion (k = 60) or linear min-max fusion (alpha = 0.5).
- Max aggregation of chunk scores into document scores, with deterministic tie-breaking.
- Idempotent ingestion keyed by a content hash of title, text, chunking profile and
  embedder; fixed-size chunking profile `fixed-256`; embedding with `BAAI/bge-small-en-v1.5`
  through fastembed.
- Download of BEIR SciFact with a pinned sha256; the dataset is never redistributed.
- HTTP API: `POST /documents`, `POST /search`, `GET /healthz`, `GET /readyz`.
- Evaluation suite: nDCG@10, MRR@10 and Recall@100 per strategy, generated
  `docs/results.md`, and a per-strategy regression gate against `evals/baseline.json`
  (tolerance 0.01).
- Docker Compose stack (`db`, `migrate`, `seed`, `api`) with a 500-document demo seed and a
  multi-stage image.
- Alembic migration `0001` with `documents`, `chunks` and the HNSW, GIN and BM25 indexes.
- Example client and `Makefile` targets (`up`, `index`, `eval`, `baseline`, `test`).
- CI: lint, type check, unit tests on Python 3.11 and 3.12, integration tests against a
  pinned ParadeDB service, the full SciFact evaluation gate with dataset and model
  caching, and a compose smoke test.
- Architecture decision records and an architecture document under `docs/`.

[Unreleased]: https://github.com/cristianvelasco-fm/rag-eval-lab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/cristianvelasco-fm/rag-eval-lab/releases/tag/v0.1.0
