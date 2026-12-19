import pytest

from rag_eval_lab.rerank import FastReranker, OverlapReranker, Reranker, make_reranker
from rag_eval_lab.settings import Settings


def test_overlap_reranker_scores_share_of_query_tokens() -> None:
    reranker = OverlapReranker()
    scores = reranker.rerank(
        "Protein folding in cells",
        ["protein folding happens in cells", "stock market report", "Folding laundry"],
    )
    assert scores == [1.0, 0.0, 0.25]
    assert reranker.name == "token-overlap"


def test_overlap_reranker_is_deterministic_and_handles_edge_cases() -> None:
    reranker = OverlapReranker()
    assert reranker.rerank("a b", ["a", "b"]) == reranker.rerank("a b", ["a", "b"])
    assert reranker.rerank("anything", []) == []
    assert reranker.rerank("?!", ["text"]) == [0.0]
    assert reranker.rerank("cat", [""]) == [0.0]


def test_overlap_reranker_satisfies_protocol() -> None:
    reranker: Reranker = OverlapReranker()
    assert reranker.name


def test_make_reranker_follows_the_embedder_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDER", "hash")
    assert isinstance(make_reranker(Settings()), OverlapReranker)
    monkeypatch.setenv("RAG_EMBEDDER", "fastembed")
    reranker = make_reranker(Settings())
    assert isinstance(reranker, FastReranker)
    assert reranker.name.startswith("Xenova/ms-marco-MiniLM-L-6-v2@fastembed-")


def test_fast_reranker_is_lazy_and_empty_input_loads_nothing() -> None:
    reranker = FastReranker("Xenova/ms-marco-MiniLM-L-6-v2")
    assert reranker.rerank("query", []) == []
    assert reranker._model is None


@pytest.mark.slow
def test_fast_reranker_prefers_the_relevant_text() -> None:
    reranker = FastReranker("Xenova/ms-marco-MiniLM-L-6-v2")
    scores = reranker.rerank(
        "What produces ATP?", ["Mitochondria produce ATP.", "Stocks fell today."]
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]
