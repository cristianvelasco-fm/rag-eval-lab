# ADR-0007: Chunking ablation on the best strategy

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

v0.1.0 measured one chunking profile, `fixed-256`. Whether chunk boundaries matter was
unmeasured, and [ADR-0006](0006-bm25-stats-per-profile.md) made comparing profiles safe:
each one has its own partition of `chunks`, so its BM25 statistics do not depend on the
others. SciFact abstracts are short, so the effect may be small; the point is to measure it
instead of assuming it.

## Decision

- **Two extra profiles, `fixed-128` and `sentence-128`.** `fixed-128` is 128-word windows
  with 16 words of overlap, the same overlap ratio as `fixed-256`. `sentence-128` splits the
  title-prefixed text into sentences and packs whole consecutive sentences into chunks of at
  most 128 words, with no overlap; a sentence longer than 128 words falls back to word
  windows. Both share the same 128-word budget, so the chunk boundaries (fixed windows
  versus sentence edges) are the only variable between them. A profile now names its split
  method (`words` or `sentences`) explicitly.
- **One strategy, the best one.** The ablation scores hybrid linear, the best strategy in
  v0.1.0, on each extra profile, not all five strategies. If chunking changes anything it
  should show there, and the results page and the baseline stay readable. The main report
  is unchanged: all five strategies on `fixed-256`.
- **A regex sentence splitter.** A sentence ends after `.`, `!` or `?` followed by
  whitespace and an uppercase letter, a digit, a quote or an opening bracket, except after
  a short list of abbreviations (`e.g.`, `i.e.`, `et al.`, `vs.`, `Fig.`, `approx.`, `cf.`).
  It uses only the standard library and is deterministic, so chunks, content hashes and
  results are reproducible. Its limits are documented in the code.
- **The ablation is gated.** `evals/baseline.json` gains an `ablation` entry per extra
  index, checked with the same 0.01 tolerance as the main rows; a missing entry fails.
  `make index` ingests the three profiles and `make eval` evaluates them. `--no-ablation`
  skips both for fast local runs; it cannot be combined with the flags that write the
  results page or the baseline, which always include the ablation.

## Alternatives considered

- **NLTK or spaCy sentence splitting.** More accurate on unusual text, but each is a heavy
  dependency (models or data to download) that makes the build less reproducible, for what
  is two rows of an ablation. Rejected.
- **Ablate all five strategies on every profile.** Fifteen rows instead of five plus two,
  with no sign that the other strategies react differently. Rejected for now; the runner
  takes a subset of strategies, so widening it is a small change.
- **Only `fixed-128`.** Shows the effect of size but not of sentence-aligned boundaries.
  Rejected.
- **A corpus with long documents.** The fairer test of chunking, but out of scope here;
  recorded as a limitation.

## Consequences

- Result: on SciFact, hybrid linear scores 0.744 nDCG@10 on `fixed-256`, 0.740 on
  `fixed-128` and 0.742 on `sentence-128`; Recall@100 is 0.962, 0.962 and 0.957. The
  differences are within the gate tolerance and no significance test was run, so the data
  do not show that either extra profile is better or worse. Abstracts are short, so most
  documents give one or two chunks under any of the profiles.
- Indexing costs about three times as much: about 21 minutes on a laptop CPU instead of
  7.5, and more storage (11,933 and 11,893 chunks for the new profiles against 6,639).
  The CI `evals` job timeout goes from 60 to 90 minutes.
- Ingesting a profile never re-embeds another one: word-window profiles hash exactly as
  before, so an existing `fixed-256` index is reused.
- The ablation says nothing about long documents, other strategies, other embedding models
  or other sizes; the README states this next to the table.
- The splitter errs in known ways: it misses sentences that start in lowercase and splits
  after abbreviations that are not in its list. For short abstracts this moves a few
  boundaries.
