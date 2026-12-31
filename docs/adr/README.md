# Architecture Decision Records

Decisions are recorded in the style of Michael Nygard: Status, Context, Decision, Alternatives considered, Consequences.

| ADR | Title | Status |
|-----|-------|--------|
| [0001](0001-own-pipeline-on-postgres.md) | Own retrieval pipeline on Postgres | Accepted |
| [0002](0002-scifact-download-only.md) | SciFact as the benchmark, download only | Accepted |
| [0003](0003-bm25-with-pg-search.md) | BM25 with pg_search, ts_rank as a baseline | Accepted |
| [0004](0004-max-aggregation-and-fusion.md) | Max aggregation of chunks and two fusion strategies | Accepted |
| [0005](0005-per-row-ci-gate.md) | Per-row regression gate in CI | Accepted, amended by 0013 |
| [0006](0006-bm25-stats-per-profile.md) | BM25 statistics per profile through LIST partitioning | Accepted |
| [0007](0007-chunking-ablation.md) | Chunking ablation on the best strategy | Accepted |
| [0008](0008-paired-significance-test.md) | Paired randomisation test with Holm adjustment | Accepted |
| [0009](0009-cross-encoder-reranker.md) | Cross-encoder reranker over the hybrid linear candidates | Accepted, amended by 0014 |
| [0010](0010-extractive-answers-from-document-text.md) | Extractive answers from stored document text | Accepted |
| [0011](0011-answer-evaluation-against-scifact-rationales.md) | Answer evaluation against SciFact rationales | Accepted |
| [0012](0012-opentelemetry-tracing.md) | Per-stage tracing with OpenTelemetry and Server-Timing | Accepted |
| [0013](0013-fast-pr-ci-nightly-full-evaluation.md) | Fast PR CI with a nightly full evaluation | Accepted, amended by 0015 |
| [0014](0014-reranker-configuration.md) | Reranker depth and input length chosen by a sweep | Accepted |
| [0015](0015-ci-installs-from-the-lockfile.md) | CI installs the locked dependencies | Accepted |

See also [architecture.md](../architecture.md) and the measured [results](../results.md).
