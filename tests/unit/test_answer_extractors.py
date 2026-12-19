from collections.abc import Sequence

import pytest

from rag_eval_lab.answer import (
    EXTRACTORS,
    Answer,
    LeadExtractor,
    SimilarityExtractor,
    SourceDocument,
    make_extractor,
)
from rag_eval_lab.embed import HashEmbedder

DOCS = [
    SourceDocument("a", 0, "Alpha one is first. Alpha two follows. Alpha three ends."),
    SourceDocument("b", 1, "Beta one opens. Beta two closes."),
    SourceDocument("c", 2, "Gamma one only."),
]
BY_ID = {d.doc_id: d for d in DOCS}


class TargetEmbedder:
    """Gives cosine 1 to sentences containing TARGET and 0 to the rest."""

    name = "target"
    dim = 2

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "TARGET" in t else [0.0, 1.0] for t in texts]


def test_lead_takes_first_sentences_of_top_doc_then_next() -> None:
    answer = LeadExtractor().extract("anything", DOCS, max_sentences=4)
    assert [c.text for c in answer.citations] == [
        "Alpha one is first.",
        "Alpha two follows.",
        "Alpha three ends.",
        "Beta one opens.",
    ]
    assert answer.text == (
        "Alpha one is first. [1] Alpha two follows. [2] Alpha three ends. [3] Beta one opens. [4]"
    )


def test_similarity_picks_highest_cosine_sentences() -> None:
    docs = [
        SourceDocument("a", 0, "Alpha one is first. Alpha two follows."),
        SourceDocument("b", 1, "Beta one opens. The TARGET sentence is here. Beta three."),
    ]
    answer = SimilarityExtractor(TargetEmbedder()).extract("q", docs, max_sentences=1)
    assert [c.text for c in answer.citations] == ["The TARGET sentence is here."]
    assert answer.citations[0].doc_id == "b"


@pytest.mark.parametrize("extractor", [LeadExtractor(), SimilarityExtractor(HashEmbedder())])
def test_citations_point_into_document_text(extractor: LeadExtractor | SimilarityExtractor) -> None:
    answer = extractor.extract("alpha beta gamma", DOCS, max_sentences=5)
    assert answer.citations
    for citation in answer.citations:
        assert BY_ID[citation.doc_id].text[citation.start : citation.end] == citation.text


def test_answer_orders_sentences_by_doc_rank_then_position() -> None:
    docs = [
        SourceDocument("a", 0, "First TARGET one. Plain filler. Last TARGET two."),
        SourceDocument("b", 1, "Another TARGET three."),
    ]
    answer = SimilarityExtractor(TargetEmbedder()).extract("q", docs, max_sentences=3)
    assert [(c.n, c.doc_id, c.text) for c in answer.citations] == [
        (1, "a", "First TARGET one."),
        (2, "a", "Last TARGET two."),
        (3, "b", "Another TARGET three."),
    ]


@pytest.mark.parametrize("extractor", [LeadExtractor(), SimilarityExtractor(TargetEmbedder())])
def test_duplicate_sentence_cited_once(extractor: LeadExtractor | SimilarityExtractor) -> None:
    docs = [
        SourceDocument("a", 0, "TARGET shared sentence."),
        SourceDocument("b", 1, "TARGET  shared   sentence. Something else."),
    ]
    answer = extractor.extract("q", docs, max_sentences=2)
    assert [c.text for c in answer.citations] == ["TARGET shared sentence.", "Something else."]
    assert [c.doc_id for c in answer.citations] == ["a", "b"]


@pytest.mark.parametrize("extractor", [LeadExtractor(), SimilarityExtractor(HashEmbedder())])
def test_empty_and_one_sentence_docs(extractor: LeadExtractor | SimilarityExtractor) -> None:
    docs = [
        SourceDocument("a", 0, ""),
        SourceDocument("b", 1, "Just one sentence."),
        SourceDocument("c", 2, "   "),
    ]
    answer = extractor.extract("sentence", docs, max_sentences=3)
    assert [c.text for c in answer.citations] == ["Just one sentence."]
    assert extractor.extract("sentence", [], max_sentences=3) == Answer("", [])
    assert extractor.extract("sentence", [docs[0]], max_sentences=3) == Answer("", [])


def test_never_exceeds_max_sentences() -> None:
    for extractor in (LeadExtractor(), SimilarityExtractor(HashEmbedder())):
        assert len(extractor.extract("alpha", DOCS, max_sentences=2).citations) == 2


@pytest.mark.parametrize("extractor", [LeadExtractor(), SimilarityExtractor(HashEmbedder())])
def test_deterministic(extractor: LeadExtractor | SimilarityExtractor) -> None:
    first = extractor.extract("alpha beta", DOCS, max_sentences=3)
    assert extractor.extract("alpha beta", DOCS, max_sentences=3) == first


def test_make_extractor_builds_each_name() -> None:
    assert [make_extractor(name, HashEmbedder()).name for name in EXTRACTORS] == list(EXTRACTORS)


def test_unknown_extractor_raises() -> None:
    with pytest.raises(ValueError, match="unknown extractor"):
        make_extractor("nope", HashEmbedder())
