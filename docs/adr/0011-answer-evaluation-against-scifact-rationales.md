# ADR-0011: Answer evaluation against SciFact rationales

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

`POST /answer` returns sentences of the retrieved documents with citations
([ADR-0010](0010-extractive-answers-from-document-text.md)). That a citation points into a
retrieved document is true by construction, so it cannot be the measure of an answer: an
extractor that quotes the first sentence of every document would pass it. The answers need the
same treatment as the retrieval, a number that can fall and a gate in CI.

SciFact annotates, for each claim, the sentences of the cited abstracts that support or
contradict it (the rationales). Those annotations are the reference: an answer is good when it
quotes the sentences that people marked as evidence.

Two things stand in the way. The annotations index the sentences of the original abstract, which
SciFact stores as a list, while BEIR joins each abstract into a single text. And the sentences of
the API come from a regex splitter that does not agree with the original ones: in a pilot only 64 %
of the documents with evidence were split exactly the same way.

## Decision

- **The unit of evidence is the sentence.** A piece of evidence is a pair `(doc_id, sentence
  index)`, taken from the `metadata` of the BEIR `queries.jsonl` that is already downloaded. A query
  can have several; a set of sentences that must be read together is flattened into its sentences.
- **The sentence boundaries come from the original corpus.** The release of SciFact by its authors
  (`data.tar.gz`, 3 MB, same licence) is downloaded with a pinned sha256 like BEIR and never
  versioned. Each of its sentences is located, in order, inside the BEIR text of its document after
  collapsing whitespace, and kept as `[start, end)` offsets over `documents.text`. Every document
  aligns; if one did not, the evaluation would stop with an error naming the document and the
  sentence, instead of dropping it.
- **A citation hits a sentence by overlap.** A cited sentence hits an evidence sentence of the same
  document when their intervals overlap by at least 50 % of the shorter of the two. Using the
  shorter interval means a citation that is a part of an annotated sentence, or one that contains
  it, both count; 50 % is a convention and has a unit test at 50 % and at 49 %. A citation that
  hits several evidence sentences counts once for the precision and each of them for the recall.
- **Per query:** precision is the cited sentences that hit evidence over the cited sentences,
  recall the evidence sentences hit over the evidence sentences, F1 their harmonic mean, and
  evidence hit is 1 when at least one is hit. An empty answer scores zero. The aggregate is the
  mean over the queries.
- **Queries without evidence are left out.** In the test split 188 of 300 queries have evidence
  (the other 112 are claims with no rationale), and only those are scored. The results page says
  so.
- **The recall is capped and reported as it is.** An answer holds at most 3 sentences and the
  queries have 1.95 evidence sentences on average, 20 of them more than 3, so those 20 can never
  reach a recall of 1. The recall is not adapted per query, because that would use the answer to
  choose the size of the answer; F1 and evidence hit are read next to it.
- **Retrieval ceiling.** The page also gives the share of the scored queries that have an evidence
  sentence in some document of the top 5. No extractor can score an evidence hit above it, so it
  separates the failures that come from retrieval from the ones that come from the selection of
  sentences.
- **Citation validity is a check, not the metric.** The share of answers whose citations all point
  into a retrieved document and spell out the quoted text is computed and shown, and it has to be
  1. If it is not, the extractor has a bug and the evaluation exits with an error before writing
  anything; the check is not relaxed with a tolerance.
- **It is gated like the retrieval.** `evals/baseline.json` records the F1 of each extractor and
  `--check` fails when one drops by more than 0.01, the tolerance of the retrieval rows
  ([ADR-0005](0005-per-row-ci-gate.md)). The run is deterministic.
- **`lead` against `similarity` is tested.** The comparison of their per-query F1 joins the
  paired randomisation test, and the Holm adjustment covers all the comparisons on the page
  ([ADR-0008](0008-paired-significance-test.md)).
- **The setting is fixed.** The evaluation uses `hybrid_linear` on `fixed-256`, the best retrieval
  without a reranker, with the defaults of the API: 5 documents and 3 sentences. `--no-answers`
  skips it, and like `--no-ablation` it cannot be combined with writing the results or the
  baseline, so a partial run never overwrites them.

## Alternatives considered

- **Use the regex sentences as the reference.** No download and no alignment, but the reference
  would be our own splitter, so an extractor could only be as good as the splitter agrees with
  itself, and the numbers would not be comparable with the annotations.
- **Match by sentence index.** It requires that the extractor and the annotation split a document
  alike, which they do not (64 % in the pilot). Overlap makes the metric independent of the
  splitter.
- **Require an exact match of the intervals.** Strict, but it counts as a miss a citation that is
  the right sentence cut one word earlier, and it would punish the splitter more than the
  selection.
- **Score the verdict (supports or contradicts).** That is a different task, a classification of
  the evidence, and it needs a model. The evaluation only asks whether the right sentences were
  found.
- **Judge the answers with an LLM.** It brings cost, a model to pin and a judge that cannot be
  reproduced in CI.
- **Evaluate the answers with every strategy.** Multiplies the rows by the number of strategies
  and the answer evaluation would depend on a reranker that takes minutes; the best strategy
  without it is enough to compare the extractors.

## Consequences

- The evaluation needs a second download (3 MB, checksum pinned) next to SciFact, and the
  `rationales/` directory has to sit inside a local dataset directory. SciFact and its derived
  data are not redistributed.
- The numbers measure agreement with the sentences people annotated, in a corpus of scientific
  abstracts and for claims; they say nothing about the quality of an answer for another kind of
  question, and one claim can have valid evidence that was not annotated.
- The evaluation reads the abstracts of the documents retrieved, and embeds their sentences, for
  every query and every extractor. It adds little to a run that is dominated by the reranker.
- Overlap at 50 % is a choice. A higher threshold would lower every score, and the same one is
  used for all extractors, so the comparison between them holds; the absolute value does not
  transfer to another threshold.
- Answers are extractive and the evidence sentences are few, so an F1 close to 1 is not
  expected. The retrieval ceiling and the recall cap are shown to read it honestly.
