# ADR-0009: Cross-encoder reranker over the hybrid linear candidates

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

Recall@100 of hybrid linear is already 0.962, so a second stage cannot find many more
relevant documents; the headroom is in the order of the top 10 (nDCG@10 0.744). A cross-encoder
reads the query and a candidate together and is the usual second stage for that. The project
runs without keys or cost ([ADR-0001](0001-own-pipeline-on-postgres.md)), so the model has to
run on a CPU, and CI has to stay able to run without downloading anything for its tests.

## Decision

- **A small ONNX cross-encoder through the existing dependency.** `fastembed` already ships
  `TextCrossEncoder`; the default is `Xenova/ms-marco-MiniLM-L-6-v2` (6 layers, about 80 MB),
  the smallest English model in its supported list, so there is no new dependency. The model
  id is a setting (`RAG_RERANKER_MODEL`).
- **Rerank only the hybrid linear top 100, on best-chunk text.** The strategy
  `hybrid_linear_rerank` takes the top 100 documents of the hybrid linear ranking, scores
  `(query, text)` for each, where the text is the document's best chunk (the same text the
  search already returns as the snippet), and reorders them by that score. Ties keep the
  hybrid linear order. Results stay a top-k of documents. The candidate set is the same, so
  Recall@100 equals hybrid linear by construction.
- **Same pattern as the embedder.** A `Reranker` protocol with a `name`, a fastembed
  implementation that loads the model on first use, a deterministic token-overlap fake and
  `make_reranker(settings)`. `RAG_EMBEDDER=hash` also selects the fake, so API and integration
  tests and the CI smoke test never download a model. The API creates the reranker once per
  app, and the evaluation receives it like the embedder.
- **Latency is measured, reported and never gated.** The evaluation times only the
  cross-encoder call per query (after one untimed call that loads the model) and stores
  mean, p50 and p95 in the JSON report. `docs/results.md` stays deterministic, so it carries
  no timings. The row is gated on nDCG@10 like every other row
  ([ADR-0005](0005-per-row-ci-gate.md)); its time is not. The baseline records the reranker
  name, so a baseline made with another reranker is rejected.
- **One more significance pair.** "Hybrid linear vs + reranker" joins `MAIN_PAIRS`
  ([ADR-0008](0008-paired-significance-test.md)); the Holm adjustment now covers seven
  comparisons.

## Alternatives considered

- **A larger cross-encoder** (`bge-reranker-base`, 1 GB, or `MiniLM-L-12`). Slower per query on
  a CPU with no evidence on this dataset that it would help; the small model is the cheap
  first experiment. Left as a setting.
- **Reranking fewer candidates** (top 20 to 50). Cheaper, but the point of the issue is the
  top 100 that recall already covers. Depth is a constant (`RERANK_DEPTH`) if it needs tuning.
- **Reranking whole documents.** SciFact abstracts are short, but the cross-encoder input is
  limited to 512 tokens and the pipeline already tracks a best chunk per document.
- **A hosted reranking API.** Needs a key and costs money; rejected by the project rules.
- **Putting latency in the gate or in `results.md`.** Wall time varies with the machine and
  would make the page non-deterministic and CI flaky.

## Consequences

- Result on SciFact: the reranker lowers the ranking quality. nDCG@10 goes from 0.744 to
  0.687 (delta -0.057, p (Holm) 0.0007, significant) and MRR@10 from 0.714 to 0.654;
  Recall@100 is unchanged at 0.962. The row falls below every other row except `ts_rank`, including BM25 and dense.
- This is a negative result for this model on this dataset, and it is kept in the table. It
  is consistent with the published figure: the BEIR paper (Thakur et al., 2021, Table 2)
  reports SciFact nDCG@10 of 0.665 for BM25 and 0.688 for BM25 reranked by a cross-encoder
  based on `ms-marco-MiniLM-L-6-v2`, and our 0.687 matches that number. We did not rerun
  BEIR's BM25 plus cross-encoder setup ourselves. Read that way, the cross-encoder's own
  ceiling on SciFact is about 0.69: it lifts a weak first stage (+0.023 in BEIR) but pulls
  down a stronger one such as hybrid linear (0.744). A domain mismatch (the MS MARCO model
  matches a question to a passage that answers it, while SciFact queries are claims) is a
  further hypothesis, not tested here. Other models, input including the title, or a score
  interpolated with the hybrid score were not tried. The result says nothing about
  rerankers in general.
- Cost: about 3.7 s per query for 100 candidates (two runs over 300 queries: mean 3.8 and 3.7 s,
  p50 3.8 and 3.7 s, p95 4.5 and 4.4 s) on a CPU of the development machine, which was also
  short on memory; expect a different number on
  other hardware. Evaluating the full table went from about 48 s to about 19 to 20 min on that
  machine. The API creates the reranker lazily, so the first reranked request also pays the
  model load.
- The CI evals job caches the model directory with a key that names both models. Its time
  grows by the reranking time; the job timeout is unchanged.
- Latency of every strategy will be benchmarked separately; only the reranking step is timed
  here.
- Superseded in part by [ADR-0014](0014-reranker-configuration.md): depth, input length,
  threads and batch size are now settings, and the default rescores only the top 10 candidates
  on at most 256 tokens. The figures above describe the original configuration (all 100
  candidates, 512 tokens); with the new default nDCG@10 is 0.715 and the cost about 190 ms.
