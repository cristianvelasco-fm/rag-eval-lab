# ADR-0001: Own retrieval pipeline on Postgres

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

The goal of this project is to measure retrieval decisions (lexical vs. dense vs.
hybrid, chunk aggregation, fusion) and to justify each one with reproducible numbers.
That only works if the code under test is the code that serves requests. A second,
evaluation-only implementation would produce numbers that describe something other than
the service.

## Decision

Build the pipeline directly on PostgreSQL 17:

- **pgvector** for dense retrieval (HNSW index, cosine distance).
- **pg_search** (ParadeDB) for BM25, and the built-in full-text search for the `ts_rank`
  baseline (see [ADR-0003](0003-bm25-with-pg-search.md)).
- Chunking, max aggregation, Reciprocal Rank Fusion and linear fusion are plain Python
  functions in this repository ([ADR-0004](0004-max-aggregation-and-fusion.md)).
- **One store for everything.** The HTTP API and the evaluation runner call the same
  `search()` entry point (`src/rag_eval_lab/retrieve/search.py`) against the same
  tables. The numbers in [results.md](../results.md) are therefore the numbers of the
  service, not of a parallel harness.

## Alternatives considered

- **A framework (LangChain, LlamaIndex).** Fast to start, but chunking, scoring and
  fusion happen inside the framework, which hides precisely the engineering being
  measured and makes an ablation hard to attribute. Rejected.
- **A dedicated search engine (OpenSearch, Qdrant) with built-in hybrid search.** A
  realistic production choice, but the fusion arrives already implemented, so there is
  little left to measure, and the compose stack is heavier. Rejected for this project.
- **A separate vector store plus a separate lexical engine.** Two stores to keep
  consistent and two failure modes in the demo stack, for no gain at this corpus size.

## Consequences

- Every retrieval step is readable, unit-testable without a database (fusion and
  chunking are pure functions) and replaceable.
- Quality and operational behaviour (idempotent ingestion, migrations, readiness) live in
  one codebase and one `docker compose up`.
- The project depends on the PostgreSQL extensions staying compatible; the database image
  is pinned for that reason.
- Throughput and scale are not goals. Nothing here claims to match a purpose-built engine
  on large corpora; the claim is limited to measured relevance on the benchmark used.
