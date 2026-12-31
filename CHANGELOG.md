# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `make eval-mini` and `evals/baseline-mini.json`: the whole evaluation (strategies, ablation,
  answers and significance) on `tests/fixtures/mini_beir` with the offline `hash` embedder,
  checked against its own baseline and written to `evals/reports/results-mini.md`, never to
  `docs/results.md`.
- `evals-full.yml`: the SciFact evaluation as a nightly, manual, baseline-change and
  `full-eval` label workflow, with a cached `pg_dump` of the index restored instead of
  reindexing when nothing that builds it has changed
  ([ADR-0013](docs/adr/0013-fast-pr-ci-nightly-full-evaluation.md)).

- `make rerank-sweep`: a sweep of the reranker's input length (512, 256 and 128 tokens) and
  depth (100 to 10) for quality, and of threads and batch size for latency, with resumable
  checkpoints, written to `docs/reranker-sweep.md`
  ([ADR-0014](docs/adr/0014-reranker-configuration.md)).
- Settings `RAG_RERANK_DEPTH`, `RAG_RERANKER_MAX_LENGTH`, `RAG_RERANKER_THREADS` and
  `RAG_RERANKER_BATCH_SIZE`; the reranker rescores only the first `RAG_RERANK_DEPTH` hybrid
  linear documents and keeps the rest in hybrid order.

### Changed

- Dataset downloads make 5 attempts instead of 3, with a backoff of 2, 4, 8 and 16 seconds and a
  120 second socket timeout; checksum mismatches and non-transient HTTP errors still fail at once.
- The `evals` CI job is replaced by `evals-mini`, which runs in seconds, so a pull request's CI
  takes about 10 minutes instead of 30 to 60. The SciFact gate no longer runs on every pull
  request ([ADR-0013](docs/adr/0013-fast-pr-ci-nightly-full-evaluation.md), amending
  [ADR-0005](docs/adr/0005-per-row-ci-gate.md)).
- The reranker defaults to the top 10 candidates on at most 256 tokens, chosen by the sweep
  with a stated rule. The reranked row moves from 0.687 to 0.715 nDCG@10 (MRR@10 0.654 to
  0.677; Recall@100 unchanged), still below hybrid linear (0.744, p (Holm) 0.028). The
  cross-encoder time falls from about 3.4 s to about 190 ms per query, `POST /search` with the
  reranked strategy from a p50 of 3.6 s to 237 ms, and the full evaluation from about 20 to
  about 4 minutes. The row label states the depth and the input length
  ([ADR-0014](docs/adr/0014-reranker-configuration.md)).
- CI installs the versions pinned in `uv.lock` with uv instead of resolving the latest
  compatible ones with pip, so a new upstream release can no longer change the numbers between
  two runs of the same commit; a pull request that changes `uv.lock` runs the full evaluation,
  and Dependabot updates the lockfile
  ([ADR-0015](docs/adr/0015-ci-installs-from-the-lockfile.md), amending
  [ADR-0013](docs/adr/0013-fast-pr-ci-nightly-full-evaluation.md)).
- fastembed 0.10.0 to 0.10.1 in `uv.lock`. The baseline and the results page were re-recorded
  with an index built by the new version, as [ADR-0015](docs/adr/0015-ci-installs-from-the-lockfile.md)
  requires; only the embedder and reranker version strings changed, every metric is identical.

### Fixed

- The `docker` CI job restores the SciFact cache shared with `evals-full` and mounts it into
  `seed` through `docker-compose.ci.yml`, so a warm cache needs no download from the BEIR host
  ([ADR-0013](docs/adr/0013-fast-pr-ci-nightly-full-evaluation.md)).
- `evals-full` restores the cached index: the database service gets 1 GB of shared memory and
  the restore runs without parallel index builds, which exhausted the default 64 MB
  ([ADR-0013](docs/adr/0013-fast-pr-ci-nightly-full-evaluation.md)).

## [0.4.0] - 2026-12-19

### Added

- `POST /answer`: an extractive answer made of sentences of the top retrieved documents, each
  followed by a `[n]` marker and backed by a citation with its document id and character
  offsets into that document's text. The `similarity` extractor (default) ranks sentences by
  the cosine of their embeddings with the query; `lead` takes the first sentences and is the
  baseline. A search with no hits returns an empty answer, and an index without stored text
  returns `409` ([ADR-0010](docs/adr/0010-extractive-answers-from-document-text.md)).
- Migration `0003` adds `documents.text`, and ingestion stores the original document text.
  Re-ingesting an existing index fills it without re-embedding; the result and the
  `POST /documents` response report it as `backfilled`.
- `sentence_spans` in `rag_eval_lab.ingest.chunking`: sentence boundaries as character
  offsets, now the base of `split_sentences` (the chunks are unchanged).
- Download and loading of the sentence boundaries and evidence of the original SciFact
  corpus (`rag_eval_lab.datasets.scifact_rationales`), verified by sha256 like BEIR and never
  versioned. Every sentence aligns with the BEIR text of its document.
- Answer evaluation (`rag_eval_lab.evaluation.answers`, `evaluate_answers`): the sentences cited
  by each extractor are scored against the evidence annotated in SciFact (precision, recall, F1
  and evidence hit; a citation hits a sentence when they overlap by at least 50% of the shorter
  one), next to the retrieval ceiling and the citation validity. `docs/results.md` gains an
  "Answer evidence" section, `lead` against `similarity` joins the significance tests, and
  `evals/baseline.json` gains an `answer` block that `--check` gates with the same 0.01
  tolerance ([ADR-0011](docs/adr/0011-answer-evaluation-against-scifact-rationales.md)). On the
  full index `similarity` reaches F1 0.348 and `lead` 0.096; the evaluation adds about 95 s.
- `--no-answers` skips the answer evaluation; like `--no-ablation` it cannot be combined with
  `--write-results` or `--update-baseline`.
- Per-stage tracing: `POST /search` and `POST /answer` return a `Server-Timing` header with the
  duration of each stage (`bm25` or `ts_rank`, `embed`, `dense`, `fuse`, `rerank`, `load_text`,
  `extract`), also with the exporter off. With `RAG_TRACING=console` or `otlp`
  (`RAG_OTLP_ENDPOINT`) each request is exported as an OpenTelemetry trace with a span per
  stage; the default is `none`. The root span comes from a small middleware, not from the ASGI
  instrumentation package ([ADR-0012](docs/adr/0012-opentelemetry-tracing.md)).
- Optional `tracing` profile in `docker-compose.yml` with a pinned Jaeger all-in-one:
  `docker compose --profile tracing up`.

### Changed

- The significance table has eight comparisons, so the Holm-adjusted p-values of the existing
  ones rise slightly (for example 0.0007 to 0.0008); no nDCG@10 or ablation value changes.
- The evaluation needs the original SciFact corpus: `--dataset scifact` downloads it, and with
  `--dataset-path` it is read from `rationales/corpus.jsonl` inside the directory.
- `rag_eval_lab.datasets.beir` can extract `.tar.gz` archives and exposes the qrels and query
  metadata readers.

## [0.3.0] - 2026-12-19

### Added

- Headless load test of the HTTP API, `python -m rag_eval_lab.bench` (`make bench`): it times
  `POST /search` per strategy and writes p50, p95, mean, maximum and throughput to
  `docs/benchmarks.md`, with the hardware declared. On the full SciFact index at concurrency 1
  the strategies answer in 8 to 33 ms (p50) and the reranker in about 3.6 s. It is run by hand
  and is not part of the CI gate.
- `hybrid_linear_rerank` strategy: the top 100 hybrid linear documents rescored by a small
  CPU cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2` through fastembed, loaded on first use)
  on their best chunk text, available in the API and as the last row of the results table. On
  SciFact it lowers nDCG@10 from 0.744 to 0.687 (p (Holm) 0.0007); the evaluation stores
  the reranking latency in its JSON report, outside the CI gate
  ([ADR-0009](docs/adr/0009-cross-encoder-reranker.md)).
- `RAG_RERANKER_MODEL` setting; `RAG_EMBEDDER=hash` also selects an offline token-overlap
  reranker for tests.
- Paired sign-flip randomisation test over per-query nDCG@10 with a Holm adjustment, and a
  "Significance" section in `docs/results.md` that reports which differences between
  neighbouring rows and chunking profiles are real. Result rows now keep their per-query
  nDCG@10 scores. The section is informational, not part of the CI gate
  ([ADR-0008](docs/adr/0008-paired-significance-test.md)).

## [0.2.0] - 2026-12-18

### Added

- Chunking profiles `fixed-128` (128-word windows, 16 words of overlap) and `sentence-128`
  (whole sentences packed up to 128 words, regex splitter, no overlap), and a chunking
  ablation: hybrid linear on every profile, reported in `docs/results.md`, recorded in
  `evals/baseline.json` and gated by `make eval`
  ([ADR-0007](docs/adr/0007-chunking-ablation.md)).
- `--no-ablation` flag of the evaluation CLI to skip the ablation for fast local runs.

### Fixed

- BM25 statistics are computed per chunking profile instead of over every profile: `chunks`
  is now LIST-partitioned by `index_name` (migration `0002`,
  [ADR-0006](docs/adr/0006-bm25-stats-per-profile.md)), so ingesting another profile no
  longer changes the BM25 scores of existing ones. Existing rows and embeddings are
  preserved and the single-profile SciFact scores are unchanged.
- Baseline checks reject a different index (chunking profile), alongside dataset and embedder
  mismatches.
- Dataset download retries transient network errors (connection failures, timeouts,
  HTTP 429 and 5xx) up to 3 attempts with exponential backoff; checksum mismatches and
  other HTTP errors still fail immediately.

### Changed

- Ingestion creates the partition of a profile on first use. Profile names must be
  lowercase letters, digits and hyphens, and the primary key of `chunks` is now
  `(index_name, id)`.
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

[Unreleased]: https://github.com/cristianvelasco-fm/rag-eval-lab/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/cristianvelasco-fm/rag-eval-lab/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/cristianvelasco-fm/rag-eval-lab/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/cristianvelasco-fm/rag-eval-lab/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/cristianvelasco-fm/rag-eval-lab/releases/tag/v0.1.0
