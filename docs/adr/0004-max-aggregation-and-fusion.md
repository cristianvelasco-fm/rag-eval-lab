# ADR-0004: Max aggregation of chunks and two fusion strategies

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Retrieval operates on chunks, but relevance judgements (qrels) are per document. Chunk
scores must become document scores, and the lexical and dense rankings must be combined
for the hybrid strategies. These choices change the metrics, so they are explicit and
tested as pure functions (`src/rag_eval_lab/retrieve/fusion.py`).

## Decision

- **Max aggregation.** `score(d) = max over chunks of d`. Each retriever returns its top
  100 chunks (`candidates=100`), collapsed to documents before any fusion.
- **Reciprocal Rank Fusion, k = 60.** `score(d) = sum 1 / (k + rank)` over the lists
  containing `d`, with 1-based ranks. It uses ranks only, so it needs no score
  normalisation and is robust to the very different scales of BM25 and cosine
  similarity.
- **Linear fusion with min-max normalisation.** Each list is normalised to [0, 1]
  (a list whose scores are all equal normalises to 1.0), then
  `score(d) = alpha * dense + (1 - alpha) * lexical` with `alpha = 0.5`. A document missing
  from a list contributes 0 for it. It uses score magnitudes, which RRF discards.
- **Both are kept and measured** rather than one being assumed better. On SciFact,
  nDCG@10 is 0.744 for linear and 0.737 for RRF. The difference is small and this
  project does not claim that one fusion is better than the other; `alpha` was not tuned.
  Both beat the best single retriever (dense, 0.719), and Recall@100 is 0.962 for both.
- **Deterministic ordering.** Every ranking sorts by score descending and breaks ties by
  document id ascending, so runs are reproducible and do not depend on hash order.
- **Dense retrieval fills `k`.** The HNSW query runs with
  `hnsw.iterative_scan = relaxed_order` and `hnsw.ef_search` between 100 and 1000
  (pgvector's maximum), so a filtered query still returns the requested number of rows.
  Because `relaxed_order` can return rows slightly out of order, the inner result is
  re-sorted by distance.

## Alternatives considered

- **Mean or sum of chunk scores.** Rewards documents for being long (more chunks) rather
  than for containing one relevant passage. Max matches the per-document qrels with the
  least assumption.
- **Learned fusion or a reranker.** Possible later work; out of scope for v0.1.0.
- **Only one fusion.** Would hide whether the choice matters.

## Consequences

- Max ignores relevant evidence spread across several chunks. SciFact abstracts are
  short, so the effect is probably small here and may be larger on longer documents.
- Linear fusion depends on the candidate list: min-max uses the minimum and maximum of the
  retrieved 100, so fused scores are relative to that list and not comparable across
  queries.
- Fusion operates on the top 100 documents of each retriever, so a relevant document
  ranked lower by both never enters the hybrid result.
