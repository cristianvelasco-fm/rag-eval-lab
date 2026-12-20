# ADR-0012: Per-stage tracing with OpenTelemetry and Server-Timing

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

A search or an answer is several steps in one request: the lexical query, the embedding, the
dense query, the fusion, optionally the cross-encoder, and for `/answer` the read of the
document text and the extraction. The benchmark gives one number per request
([docs/benchmarks.md](../benchmarks.md)), so it cannot say which step a slow request spent its
time in; for example, the reranker takes about 3.6 s per query and the rest of the pipeline
about 23 ms, and only a per-stage view shows it on a real request.

The constraints of the project still apply ([ADR-0001](0001-own-pipeline-on-postgres.md)): no
keys, no cost, and nothing mandatory beyond Postgres. The evaluation runner calls the same
`search()` as the API, so whatever times the stages must not get in its way or change a score.

## Decision

- **OpenTelemetry for the spans.** `search()` and `answer()` run their steps inside
  `stage(name)`, with the names `embed`, `bm25` or `ts_rank`, `dense`, `fuse`, `rerank`,
  `load_text` and `extract`. When an exporter is configured, each stage is a span under a root
  span for the request (`POST /answer`, for example).
- **`Server-Timing` is independent of the exporter.** Each request keeps the durations of its
  stages in a context variable and the middleware writes them as a `Server-Timing` header
  (`bm25;dur=3.46, embed;dur=5.21, ...`), so the header works with `RAG_TRACING=none`, the
  default. A response with no stages, such as `/healthz`, has no header.
- **The exporter is off by default.** `RAG_TRACING` is `none`, `console` or `otlp`; with `otlp`,
  `RAG_OTLP_ENDPOINT` is the base URL of an OTLP/HTTP receiver. With `none` nothing is
  exported and no span is created.
- **The root span comes from a small middleware of ours** (about 30 lines of ASGI), not from
  `opentelemetry-instrumentation-asgi`. It would add a dependency, and its own spans for each
  ASGI message, for what the project needs: one span per request and the header. The tracer
  provider is held by the module instead of being registered process-wide, so tests can swap it.
- **`stage` is free outside a request.** With no request in progress and no exporter, it only
  yields. The evaluation runner therefore calls `search()` as before, with no header and no
  state to clean up, and the scores do not change.
- **Jaeger is optional.** `docker compose --profile tracing up` adds a pinned
  `jaegertracing/all-in-one` that receives OTLP/HTTP on port 4318 and shows the traces on port
  16686. It is not part of the default stack or of CI.

## Alternatives considered

- **Our own timers and a custom header.** Enough for `Server-Timing`, but the durations could
  not be sent to any trace viewer, and the formats would be ours to maintain. Here the timers
  are kept for the header and OpenTelemetry for export, so the header does not depend on the
  SDK being configured.
- **`opentelemetry-instrumentation-asgi` or the FastAPI instrumentation.** Less code to write,
  but another dependency and more spans than the project reads. Rejected for the reason above.
- **Export on by default.** An exporter without a receiver logs errors and retries. Opting in
  keeps the default stack, the tests and the evaluation free of that.
- **Hosted tracing backend.** Costs money or needs keys, against the project rules.

## Consequences

- Three packages are added (`opentelemetry-api`, `opentelemetry-sdk` and
  `opentelemetry-exporter-otlp-proto-http`) with their transitive dependencies, which are
  pinned in `uv.lock`.
- Each stage costs two `perf_counter` calls and a list append per request. On the full SciFact
  index with `RAG_TRACING=none`, the p50 of `hybrid_linear` at concurrency 1 was 22.5 ms in a
  run of 100 requests, against 23.4 ms in the benchmark page; the difference is within the
  noise of one desktop CPU, not a speed-up.
- The stages are the unit of the trace, not the SQL statements or the model calls inside them.
  A finer view would need instrumentation of SQLAlchemy and the embedder.
