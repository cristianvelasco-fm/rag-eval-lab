# ADR-0014: Reranker depth and input length chosen by a sweep

- **Status:** Accepted
- **Date:** 2026-12-20
- **Amends:** [ADR-0009](0009-cross-encoder-reranker.md)

## Context

[ADR-0009](0009-cross-encoder-reranker.md) reranked all 100 hybrid linear candidates on up to
512 tokens. That lowered nDCG@10 from 0.744 to 0.687 and cost about 3.7 s per query, which made
the full evaluation take about 20 minutes and the reranked strategy about 150 times slower than
hybrid linear. Both numbers came from fixed choices nobody had varied: how many candidates to
rescore (the depth), how many tokens of the best chunk to read, and how the model runs on a CPU
(threads, batch size). The question for this change is how much of the cost and of the loss is
due to those choices, and which setting to ship.

## Decision

- **The four choices become settings.** `RAG_RERANK_DEPTH`, `RAG_RERANKER_MAX_LENGTH`,
  `RAG_RERANKER_THREADS` and `RAG_RERANKER_BATCH_SIZE`. The cross-encoder rescores only the first
  `depth` hybrid linear documents and the rest keep their hybrid order after them, so Recall@100
  still equals hybrid linear. `fastembed` has no input-length option, so the cap is set on the
  model's tokenizer after loading it; a capped reranker's name carries `+max_length=N`, so a
  baseline recorded with another cap is rejected like one recorded with another model.
- **A sweep measures the choices** (`make rerank-sweep`, page
  [docs/reranker-sweep.md](../reranker-sweep.md)):
  - *Quality.* The hybrid linear top 100 of the 300 test queries is retrieved once, scored once
    per input length (512, 256, 128 tokens), and nDCG@10 and MRR@10 are derived for depths 100,
    50, 30, 20 and 10 from the same scores, next to the hybrid linear ranking as depth 0. Scoring
    once per length and slicing is exact, because a document's score does not depend on the other
    documents in the batch.
  - *Latency.* Only the cross-encoder call is timed, with a warm-up, on a sample of queries, over
    a small grid of threads (the runtime's default, 6, 4) and batch sizes (32, 64) at 512 and 256
    tokens, then at each depth for the best cell of each length. The grid is small because
    every cell costs minutes of CPU time and a latency number is only worth reading on an idle
    machine: a first attempt while the machine was short on memory measured the same
    configuration almost twice as slow and was discarded. Each pass is checkpointed, so an
    interrupted sweep resumes.
- **A mechanical selection rule.** Among the reranked rows (depth 1 or more; the hybrid reference
  is not a reranker setting), keep those whose nDCG@10 is within 0.005 of the best one, and take
  the one with the lowest cross-encoder p50; a tie goes to the higher nDCG@10. Threads and batch
  size come from the best grid cell of the chosen length. The rule is written in the code
  (`pick_default`), tested on synthetic numbers, and printed on the page.
- **The chosen default** is 256 tokens, depth 10, the runtime's thread choice and batch size 64.

## Alternatives considered

- **Keep depth 100 and 512 tokens.** Simple, and it is the configuration the published
  comparison in ADR-0009 refers to, but it is the worst row in quality and the slowest in time.
- **Pick the best nDCG@10 without a tolerance.** The two best rows differ by 0.003 (256 tokens
  against 512 at depth 10) while the second costs about twice as much; a difference that small
  is not a reason to pay for it, and the 0.005 tolerance says so up front.
- **128 tokens.** About 80 ms at depth 10, but nDCG@10 falls to 0.676 at that depth and to
  0.621 at depth 100: the cut removes evidence the model needs. It is outside the tolerance.
- **A wider grid of threads and batch sizes.** The first wide attempt could not be trusted (see
  above), and the small grid already shows that these two settings matter little here.
- **Interpolating the reranker score with the hybrid score**, other models, or the title in the
  input. Not tried; they would be separate experiments.

## Consequences

- **Result on SciFact.** With the new default the reranked row has nDCG@10 0.715 and MRR@10 0.677
  (Recall@100 0.962 as before), against 0.687 and 0.654 for the old setting: +0.028 nDCG@10.
  Truncating to 256 tokens loses nothing (0.688 against 0.687 at depth 100), and shallower
  reranking is better at every length (512 tokens: 0.687 at depth 100, 0.712 at depth 10; 256
  tokens: 0.688 and 0.715), because most of the hybrid order, which is better than the
  cross-encoder's own, is kept.
- **The reranker still lowers nDCG@10 against hybrid linear.** 0.715 against 0.744 is -0.029,
  p 0.0047 and p (Holm) 0.0282 over seven comparisons: significant, so the row stays below hybrid
  linear and dense in the table and the sweep found no setting where it helps. Read it as in
  ADR-0009: this model on this dataset is a worse ranker than the hybrid first stage, and a
  smaller dose hurts less. It says nothing about rerankers in general. The default is the
  least harmful and the cheapest one of the tested settings, not a recommendation to rerank
  SciFact.
- **Cost.** Cross-encoder time for the default is about 190 ms per query (p50; p95 about 270 ms),
  against about 3.4 s for 100 candidates on 512 tokens on the same machine: about 18 times less.
  Over HTTP the strategy's p50 goes from 3,612 ms to 237 ms, and the full evaluation from about
  20 minutes to about 4, so the reranked row is cheap enough to stay in the nightly gate. Threads
  and batch size mattered little on an idle machine: at 256 tokens the runtime's own thread choice
  (1.9 s for 100 candidates) was the fastest cell, 6 threads was 3% slower and 4 threads 12%
  slower, so the default stays.
- **A deliberate look at what the numbers cannot say.** Latencies come from one 6-core desktop CPU
  and 20 queries per cell; the quality numbers come from one dataset. The page and the
  benchmark are not part of the CI gate. The `hybrid_linear_rerank` row is renamed to state its
  depth and input length, and the baseline was re-recorded; every other row, the ablation and
  the answers are unchanged.
- **The sweep is rerunnable, not final.** It writes `docs/reranker-sweep.md`, and a later model or
  dataset can go through the same rule.
