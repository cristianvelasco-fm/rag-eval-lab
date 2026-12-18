# ADR-0002: SciFact as the benchmark, download only

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Retrieval numbers mean little without a reference. The evaluation needs a public benchmark
with relevance judgements and published baselines, small enough to index on a laptop CPU
and in CI. Its licence also decides what the repository may contain.

## Decision

- **Dataset:** BEIR SciFact (5,183 abstracts, 300 test queries with qrels). It has
  published baselines to compare against (BEIR reports BM25 nDCG@10 of about 0.665), so a
  sanity check against the literature is possible.
- **Download only.** SciFact is licensed CC BY-NC 2.0. The repository never versions or
  redistributes the corpus, the queries, or anything derived from it, including chunks and
  embeddings. `make index` and the compose `seed` job download it.
- **Pinned and verified.** `src/rag_eval_lab/datasets/beir.py` pins the archive URL and
  its sha256. The archive is downloaded to a temporary file, verified, and only then
  extracted; a mismatch raises `ChecksumError`. A `.sha256` marker lets later runs reuse a
  valid copy without downloading again.
- **Attribution.** SciFact (Wadden et al., 2020), distributed through BEIR (Thakur et al.,
  2021). The attribution is repeated in the README and in the generated `results.md`.
- **Tests use synthetic data.** Unit and integration tests use a small synthetic corpus
  that is safe to version.

## Alternatives considered

- **Vendor a subset in the repository.** Simpler, but it redistributes non-commercial
  data. Rejected.
- **Publish precomputed embeddings to speed up setup.** Embeddings of the corpus are
  derived data and carry the same restriction. Rejected; the cost is paying the indexing
  time on first use (7m27s for the full corpus on a CPU laptop).
- **A larger or different benchmark (for example MS MARCO).** More representative of web
  search, but too heavy for CPU indexing in CI, and not what a first release needs.

## Consequences

- Reproducing the results needs network access on first run and several minutes of CPU
  indexing.
- The licence limits the repository to non-commercial demonstration use of the data. The
  code itself is MIT.
- SciFact abstracts are short and the corpus is small, so conclusions about chunking
  and scale do not transfer automatically to other corpora.
- Other BEIR datasets can be added to the `DATASETS` registry, each with its own pinned
  checksum, without changing the pipeline.
