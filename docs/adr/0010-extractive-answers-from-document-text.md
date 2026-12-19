# ADR-0010: Extractive answers from stored document text

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

The pipeline stops at a ranked list of documents. The next step of a RAG pipeline is an answer
with citations, and the project rules still apply: no keys, no cost, and every claim measured
([ADR-0001](0001-own-pipeline-on-postgres.md)). An answer that cannot be checked against its
source would also be the one part of the system that the evaluation cannot cover.

The database does not keep the text of a document. `documents` holds a title and a hash, and
the chunks are a lossy copy: words are rejoined with single spaces, the first chunk starts with
the title, and the word windows of `fixed-256` overlap by 32 words. About 27 % of SciFact
(1387 of 5183 documents) spans several chunks, so the best chunk of a document often misses the
sentence that holds the evidence.

## Decision

- **The answer is extractive.** `POST /answer` retrieves the top `k_docs` documents with any
  search strategy (default `hybrid_linear`), picks at most `max_sentences` of their sentences
  and returns them in the order of document rank and position. Each sentence is followed by a
  marker (`... [1] ... [2]`) and comes with a citation `{n, doc_id, start, end, text}`. The
  offsets index the text of the cited document, so a citation is checked by slicing that text.
  Nothing is generated, so nothing can be invented; the endpoint can only quote what was
  retrieved.
- **The full text lives in `documents.text`.** Migration `0003` adds a nullable `text` column,
  and ingestion stores the original text of each document, without the title. The extractor
  works on that text, not on the chunks, so the offsets refer to the same string as the
  corpus.
- **Backfill without re-embedding.** The content hash already covers the text. When a stored
  document has the same hash and a null `text`, ingestion only fills the text and counts it as
  `backfilled`; its chunks and embeddings are untouched. `documents` is keyed by
  `(index_name, doc_id)`, so every index needs its own pass. On the full SciFact index (5183
  documents) a pass takes about 5 s per index: 4.8 s for `fixed-256`, 3.7 s for `fixed-128` and
  4.6 s for `sentence-128`, measured as the whole command, process start included.
- **A missing text is an error, not an empty answer.** If a retrieved document has no stored
  text (an index migrated and not re-ingested), `/answer` returns `409` and asks to run
  `make index`. A search that retrieves nothing is not an error: the answer is empty, with no
  citations, and the status is `200`.
- **One sentence splitter.** `sentence_spans` returns the `[start, end)` offsets of the
  sentences found by the regex splitter, and `split_sentences` is built on it, so the
  chunker and the extractor cannot disagree about where a sentence ends. The chunk output
  of every profile is unchanged (the golden tests pass byte for byte).
- **Two extractors behind a protocol.** `similarity` (default) scores each sentence by the
  cosine between its embedding and the query embedding, with the model already in use and one
  batch per request; `lead` takes the first sentences of the best document and is the
  baseline. Both break ties by (rank, position) and skip a sentence that repeats, ignoring case
  and spacing, so the same input gives the same answer.
- **The title is not cited.** The title is not part of the abstract, it has no sentence in the
  corpus the answer is later evaluated against, and quoting it would add a citation with
  nothing to verify it.

## Alternatives considered

- **Rebuild the text from the chunks.** Needs no migration, but the overlap has to be detected
  and removed, the title prefix stripped and the original spacing is gone, so the offsets would
  point into a reconstruction and not into the source text. Rejected.
- **Extract only from the best chunk of each document.** Cheaper, but the evidence is often in
  the last sentences of an abstract (results and conclusions), which a best chunk of a long
  document may not contain.
- **Generate the answer with a local LLM.** Fluent text, but it brings a model, a runtime and
  the possibility of unsupported statements, and the metrics would then have to judge faithfulness.
  Left for a later version, behind the same interface.
- **Score sentences with the cross-encoder.** Already available, but it costs about 3.6 s per
  100 pairs and it ranked documents worse than the hybrid on SciFact
  ([ADR-0009](0009-cross-encoder-reranker.md)).
- **Make `text` required.** It would force every deployment to re-ingest before the migration
  could run. A nullable column lets the migration apply to an existing index at once.

## Consequences

- The database grows by the text of each document once per index (documents are repeated for
  every chunking profile). The text is small next to the embeddings.
- `IngestResult`, the `POST /documents` response and the ingest command line report a new
  count, `backfilled`.
- The regex splitter is a heuristic. It can split after an abbreviation it does not know and
  it misses sentences that start in lowercase, so a citation can be a fragment of a sentence.
  Comparing the extracted sentences with the evidence annotated by people, using the sentence
  boundaries of the original SciFact corpus, is the next step and is not part of this change.
- Citations are verifiable by construction: every `doc_id` is a retrieved document and every
  offset range exists in its text. That is a structural property, and it says nothing about
  whether the sentences answer the question.
