# ADR-0006: BM25 statistics per profile through LIST partitioning

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

[ADR-0003](0003-bm25-with-pg-search.md) recorded a known limitation: there is a single
`pg_search` index on `chunks`, and BM25 statistics (document frequencies, hence IDF, and the
average document length) are computed over every row of the table, whatever its
`index_name`. With one profile that is correct. With two it is a leak: adding a profile in
which a term is very frequent lowers that term's IDF for the first profile, so its BM25
scores and rankings move even though none of its rows changed. The `make eval` row of an
existing profile would then depend on which other profiles happen to be ingested.

Filtering by `index_name` in the query does not help. The filter selects rows, but the
statistics used to score them still come from the whole index.

## Decision

- **`chunks` is LIST-partitioned by `index_name`, one partition per chunking profile.**
  Each partition has its own BM25 statistics, so a profile is scored only against its own
  rows. Migration `0002` converts the table in place, copying rows, ids and embeddings
  (nothing is re-embedded) and keeping the id sequence in step.
- **The three indexes stay defined once, on the parent**, with the same names and
  definitions as in `0001`. PostgreSQL creates them on every partition, including
  partitions created later. The BM25 index keeps `index_name` as a literal field, so a
  single-profile index scores exactly as before: the SciFact `bm25` row does not move.
- **Partitions are created on ingest.** `ingest` runs an idempotent
  `CREATE TABLE ... PARTITION OF chunks FOR VALUES IN (...)` for the profile before
  inserting. `PROFILES` remains the single source of truth. DDL cannot bind parameters, so
  profile names are validated (`^[a-z0-9][a-z0-9-]*$`, at most 56 characters) when a
  `ChunkingProfile` is built, the partition name is derived from them
  (`fixed-256` -> `chunks_fixed_256`) and quoted as an identifier.
- **Queries do not change.** Querying the parent with `index_name = :index_name` prunes to
  one partition at run time and still uses the BM25 scan with `pdb.score`.

## Alternatives considered

- **Partial BM25 indexes, one per profile (`... WHERE index_name = 'x'`).** Would isolate
  the statistics without restructuring the table, but ParadeDB allows only one BM25 index
  per relation. Rejected.
- **One table per profile.** Isolates everything, but duplicates the schema, the indexes,
  the foreign keys and every query, and the retrieval code would have to pick a table by
  string. Rejected.
- **Do nothing and document the limitation.** Acceptable for v0.1.0 only; it makes any
  comparison between profiles unreliable. Rejected.

## Consequences

- BM25 scores of a profile are independent of the other profiles. This is covered by an
  integration test that floods a second profile with the query term and asserts the first
  profile's hits and scores are unchanged.
- A single-profile index scores as it did before: the measured SciFact BM25 nDCG@10
  (0.692) is unchanged.
- The primary key becomes `(index_name, id)`, because the primary key of a partitioned
  table must include the partition key. The `(index_name, doc_id, ordinal)` unique
  constraint and the foreign key to `documents` are unaffected.
- The dense (HNSW) and `ts_rank` (GIN) indexes also become per-partition. For dense search
  this means one smaller graph per profile instead of one shared graph; for `ts_rank` the
  scores never depended on corpus statistics.
- Each profile adds a table and three indexes. The partition is created on first ingest, so
  a new profile needs no migration, but removing a profile does not remove its partition.
- The migration rebuilds all three indexes, which takes about as long as the original
  index build for a large corpus. Downgrading reverses it and keeps the data.
