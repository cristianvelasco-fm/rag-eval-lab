# ADR-0003: BM25 with pg_search, ts_rank as a baseline

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Published retrieval baselines use BM25. PostgreSQL full-text search ranks with
`ts_rank` / `ts_rank_cd`, which is not BM25. To compare against the literature and to
learn how much the ranking function matters, both are needed.

## Decision

- **BM25 through ParadeDB `pg_search`.** The database image is pinned to
  `paradedb/paradedb:0.28.2-pg17` in `docker-compose.yml` and in CI, so BM25 behaviour is
  reproducible. The index (migration `0001`) uses the `simple` tokenizer with
  `stemmer=english` and `stopwords_language=english`, to approximate the English analyzer
  of the BEIR reference setup. The query uses the `|||` operator (match any term) and
  scores with `pdb.score`.
- **`ts_rank_cd` stays as a second lexical strategy** over a generated
  `to_tsvector('english', text)` column with a GIN index. The query terms are OR-ed, so
  recall is not limited by an AND of all lexemes.
- **Both are rows of the experiment.** On SciFact (300 queries), nDCG@10 is 0.692 for BM25
  and 0.380 for `ts_rank` ([results](../results.md)). The gap is expected: `ts_rank_cd`
  has no inverse document frequency and no term-frequency saturation or length
  normalisation, so common words weigh as much as rare ones. It is a baseline, not a
  competitor.
- **User input is always bound as a parameter.** Query text never reaches SQL by string
  formatting, and it is passed to `|||` as plain text rather than as query-language
  syntax. NUL bytes are replaced by spaces before searching.

## Alternatives considered

- **Application-side BM25 (for example a Python library).** Keeps the store simple, but
  the index would live outside the database the service already operates and could not
  be filtered in SQL. Rejected.
- **A dedicated engine (OpenSearch).** See [ADR-0001](0001-own-pipeline-on-postgres.md).
- **Only `ts_rank`.** Not comparable with published numbers. Rejected.

## Consequences

- `pg_search` is AGPL-3.0. Only the unmodified published image is used, as a separate
  service; this project's code is MIT and does not link or embed the extension.
  Redistributing or offering a modified build would need its own licence review.
- The measured BM25 nDCG@10 (0.692) is above the published 0.665. The title is part of
  the indexed text and the analyzer differs slightly, so the setups are close but not
  identical; no parity is claimed.
- **Known limitation (resolved by [ADR-0006](0006-bm25-stats-per-profile.md)): the BM25
  index was shared across `index_name` values.** In v0.1.0 there was a single index on
  `chunks`, so document frequencies (and therefore IDF) were computed over all rows of
  all profiles. That was harmless with a single profile (`fixed-256`), but it would have
  leaked statistics between profiles. `chunks` is now partitioned by `index_name`, so each
  profile has its own statistics.
