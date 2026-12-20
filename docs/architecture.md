# Architecture

rag-eval-lab is a retrieval pipeline on PostgreSQL that is measured by the same code that
serves it. Decisions and their trade-offs are in [docs/adr](adr/README.md); measured
results are in [results.md](results.md).

## Ingest and query

```mermaid
flowchart LR
    subgraph ingest["Ingest"]
        corpus["Corpus (BEIR SciFact, downloaded)"] --> chunk["Chunking per profile: fixed-256, fixed-128 or sentence-128"]
        chunk --> embed["Embeddings bge-small, 384 dim"]
        embed --> store[("Postgres: documents, chunks")]
    end

    subgraph indexes["Indexes on chunks"]
        hnsw["HNSW cosine"]
        gin["GIN tsvector"]
        bm25["BM25 pg_search"]
    end
    store --- hnsw
    store --- gin
    store --- bm25

    subgraph query["Query"]
        q["Query"] --> lex_bm25["bm25"]
        q --> lex_ts["ts_rank"]
        q --> dense["dense"]
        lex_bm25 --> agg["Max aggregation: top 100 chunks to documents"]
        lex_ts --> agg
        dense --> agg
        agg --> fusion["Fusion: RRF k=60 or linear alpha=0.5"]
        fusion --> rerank["Cross-encoder rescoring of the top 10 of the 100 hybrid linear documents"]
        fusion --> results["Top k documents with snippet"]
        rerank --> results
    end
    hnsw --> dense
    gin --> lex_ts
    bm25 --> lex_bm25

    subgraph answer["Answer"]
        results --> load["Read documents.text of the top k_docs"]
        load --> extract["Extractor: similarity or lead"]
        extract --> cited["Sentences with citations (doc_id, start, end)"]
    end
    store --- load
```

A request names one strategy: `bm25`, `ts_rank`, `dense`, `hybrid_rrf`, `hybrid_linear` or
`hybrid_linear_rerank`. Single-retriever strategies skip fusion; the hybrids fuse BM25 with
the dense list. `hybrid_linear_rerank` takes the 100 documents of `hybrid_linear`, scores
the first `RAG_RERANK_DEPTH` of them (default 10) as (query, best chunk text) pairs, cut at
`RAG_RERANKER_MAX_LENGTH` tokens (default 256), with a small cross-encoder and reorders those by
that score; the rest keep their hybrid order ([ADR-0009](adr/0009-cross-encoder-reranker.md),
[ADR-0014](adr/0014-reranker-configuration.md)). It reorders the same 100 documents, so its
recall is that of `hybrid_linear`; the cost is the extra scoring time per query.

`POST /answer` runs the chosen strategy, reads the stored text of the top `k_docs` documents
and lets an extractor pick up to `max_sentences` of their sentences. The `similarity`
extractor scores each sentence by the cosine between its embedding and the query embedding;
`lead` takes the first sentences of the best documents. Every sentence becomes a citation
whose offsets index the document text, so it can be verified by slicing that text
([ADR-0010](adr/0010-extractive-answers-from-document-text.md)).

Ingestion is idempotent: a document is keyed by a content hash covering its
title, text, chunking profile and embedder name, so unchanged documents are skipped and
changed ones are re-chunked and re-embedded. A document with the same hash whose stored
text is missing (an index made before migration `0003`) only has its text filled in.

A chunking profile is a named index. `fixed-256` (256-word windows, 32 words of overlap) is
the main one; `fixed-128` (128 words, 16 overlap) and `sentence-128` (whole sentences packed
up to 128 words, no overlap) exist for the chunking ablation
([ADR-0007](adr/0007-chunking-ablation.md)). `make index` ingests all three, each into its own
partition of `chunks`, and every profile is chunked and embedded separately.

## Tracing

`search()` and `answer()` run each step inside `stage(name)`: `bm25` or `ts_rank`, `embed`,
`dense`, `fuse` and `rerank` in the search, then `load_text` and `extract` in the answer. A
small ASGI middleware opens a root span per request and keeps the stage durations of that
request in a context variable; it writes them as a `Server-Timing` header, so the header does
not depend on any exporter. Outside a request, such as when the evaluation runner calls
`search()`, `stage` does nothing.

```mermaid
flowchart LR
    req["Request"] --> mw["Middleware: root span, stage timings"]
    mw --> steps["stage(): bm25, embed, dense, fuse, rerank, load_text, extract"]
    steps --> header["Server-Timing header"]
    steps --> exp{"RAG_TRACING"}
    exp -->|"none (default)"| off["nothing exported"]
    exp -->|"console"| out["spans printed"]
    exp -->|"otlp"| jaeger["OTLP/HTTP: Jaeger, optional"]
```

The `tracing` compose profile adds Jaeger all-in-one (UI on port 16686, OTLP/HTTP on 4318)
([ADR-0012](adr/0012-opentelemetry-tracing.md)).

## Evaluation loop

```mermaid
flowchart LR
    queries["Queries and qrels (SciFact test)"] --> runner["Runner: search() per strategy, plus hybrid linear per ablation profile"]
    runner --> metrics["Metrics: nDCG@10, MRR@10, Recall@100"]
    metrics --> table["docs/results.md"]
    metrics --> gate{"Compare with evals/baseline.json"}
    gate -->|"every row within 0.01"| pass["CI passes"]
    gate -->|"a row regressed"| fail["CI fails"]
```

The runner calls the same `search()` function as the API, against the same tables.

## Compose stack

```mermaid
flowchart LR
    db["db: paradedb 0.28.2, pg17"] --> migrate["migrate: alembic upgrade head"]
    migrate --> seed["seed: first 500 SciFact documents"]
    seed --> api["api: FastAPI on port 8000"]
```

Each step waits for the previous one (`service_healthy`, then `service_completed_successfully`).
The `migrate`, `seed` and `api` services share one image; only `migrate` has a build
section. The embedding model is cached in a named volume, so the second start does not
download it again.

## Components

| Component | Path | Responsibility |
|-----------|------|----------------|
| Dataset loader | `src/rag_eval_lab/datasets/beir.py` | Download with pinned sha256, read corpus, queries and qrels |
| Rationales | `src/rag_eval_lab/datasets/scifact_rationales.py` | Original SciFact sentence boundaries aligned with the BEIR text, and the evidence of each query |
| Chunking | `src/rag_eval_lab/ingest/chunking.py` | Profiles `fixed-256`, `fixed-128` (word windows) and `sentence-128` (packed sentences, regex splitter); `sentence_spans` gives sentence offsets |
| Answers | `src/rag_eval_lab/answer/` | `Extractor` protocol, `similarity` and `lead` extractors, the `answer` service |
| Ingestion | `src/rag_eval_lab/ingest/service.py` | Idempotent, batched, keyed by content hash |
| Rerankers | `src/rag_eval_lab/rerank/` | `Reranker` protocol, fastembed cross-encoder (loaded on first use), token-overlap backend for tests |
| Embedders | `src/rag_eval_lab/embed/` | `Embedder` protocol, fastembed backend, hashing backend for tests |
| Lexical retrieval | `src/rag_eval_lab/retrieve/lexical.py` | BM25 (`pg_search`) and `ts_rank_cd` |
| Dense retrieval | `src/rag_eval_lab/retrieve/dense.py` | pgvector HNSW, cosine |
| Fusion | `src/rag_eval_lab/retrieve/fusion.py` | Max aggregation, RRF, linear fusion |
| Search | `src/rag_eval_lab/retrieve/search.py` | One entry point over all strategies |
| Tracing | `src/rag_eval_lab/tracing.py` | `stage()` timings, OpenTelemetry setup, the middleware that writes `Server-Timing` |
| API | `src/rag_eval_lab/api/` | `POST /documents`, `POST /search`, `POST /answer`, `GET /healthz`, `GET /readyz` |
| Evaluation | `src/rag_eval_lab/evaluation/` | Metrics, runner, report, baseline gate, chunking ablation, significance tests, reranker latency |
| Seed | `src/rag_eval_lab/seed.py` | Demo corpus for the compose stack |
| Migrations | `migrations/versions/` | Schema and indexes (`0001`), chunk partitions (`0002`), document text (`0003`) |

## Data model

Defined in `migrations/versions/0001_initial.py`; `0002_partition_chunks.py` partitions `chunks` and `0003_document_text.py` adds `documents.text`. Extensions: `vector` and `pg_search`.

`documents`

| Column | Type | Notes |
|--------|------|-------|
| `index_name` | text | Chunking profile name; part of the primary key |
| `doc_id` | text | Part of the primary key |
| `title` | text | Defaults to empty |
| `content_hash` | text | SHA-256 used for idempotent ingestion |
| `text` | text, nullable | Original document text without the title; null until an index made before migration `0003` is re-ingested |

`chunks`

| Column | Type | Notes |
|--------|------|-------|
| `id` | bigserial | Primary key together with `index_name` (the partition key) |
| `index_name`, `doc_id` | text | Foreign key to `documents`, `ON DELETE CASCADE` |
| `ordinal` | integer | Unique with `(index_name, doc_id)` |
| `text` | text | Chunk text |
| `embedding` | vector(384) | bge-small output |
| `tsv` | tsvector | Generated: `to_tsvector('english', text)` |

Indexes on `chunks`:

| Index | Type | Used by |
|-------|------|---------|
| `chunks_embedding_hnsw_idx` | HNSW, `vector_cosine_ops`, `m = 16`, `ef_construction = 64` | `dense` |
| `chunks_tsv_gin_idx` | GIN on `tsv` | `ts_rank` |
| `chunks_text_bm25_idx` | `pg_search` BM25 on `text` (English stemmer and stopwords), with `index_name` as a literal field | `bm25` |

`chunks` is LIST-partitioned by `index_name` (one partition per profile, created on
ingest), so each profile has its own BM25 statistics; see
[ADR-0006](adr/0006-bm25-stats-per-profile.md). The indexes are defined once on the parent
and created on every partition.
