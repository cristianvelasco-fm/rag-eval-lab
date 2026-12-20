from typing import Any, ClassVar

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


class _StubTokenizer:
    def __init__(self) -> None:
        self.truncation: dict[str, Any] | None = {"max_length": 512, "direction": "left"}
        self.calls: list[dict[str, Any]] = []

    def enable_truncation(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


class _StubEncoder:
    """Stands in for fastembed's `TextCrossEncoder` and records how it is used."""

    instances: ClassVar[list["_StubEncoder"]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.rerank_calls: list[tuple[str, list[str], int]] = []
        self.model = type("Inner", (), {"tokenizer": _StubTokenizer()})()
        _StubEncoder.instances.append(self)

    def rerank(self, query: str, documents: list[str], batch_size: int = 64) -> list[float]:
        self.rerank_calls.append((query, documents, batch_size))
        return [float(len(d)) for d in documents]


@pytest.fixture
def stub_encoder(monkeypatch: pytest.MonkeyPatch) -> type[_StubEncoder]:
    _StubEncoder.instances = []
    monkeypatch.setattr("rag_eval_lab.rerank.fastembed.TextCrossEncoder", _StubEncoder)
    return _StubEncoder


def test_fast_reranker_passes_threads_batch_size_and_max_length(
    stub_encoder: type[_StubEncoder],
) -> None:
    reranker = FastReranker("some/model", threads=3, batch_size=16, max_length=128)
    assert reranker.rerank("q", ["aa", "b"]) == [2.0, 1.0]
    (encoder,) = stub_encoder.instances
    assert encoder.kwargs["model_name"] == "some/model"
    assert encoder.kwargs["threads"] == 3
    assert encoder.rerank_calls == [("q", ["aa", "b"], 16)]
    # The truncation side the tokenizer already had is kept.
    assert encoder.model.tokenizer.calls == [{"max_length": 128, "direction": "left"}]
    assert reranker.name.endswith("+max_length=128")


def test_fast_reranker_defaults_leave_the_model_limits_alone(
    stub_encoder: type[_StubEncoder],
) -> None:
    reranker = FastReranker("some/model")
    reranker.rerank("q", ["a"])
    (encoder,) = stub_encoder.instances
    assert encoder.kwargs["threads"] is None
    assert encoder.rerank_calls == [("q", ["a"], 64)]
    assert encoder.model.tokenizer.calls == []
    assert "max_length" not in reranker.name


def test_make_reranker_passes_the_reranker_settings(
    monkeypatch: pytest.MonkeyPatch, stub_encoder: type[_StubEncoder]
) -> None:
    monkeypatch.setenv("RAG_EMBEDDER", "fastembed")
    monkeypatch.setenv("RAG_RERANKER_THREADS", "2")
    monkeypatch.setenv("RAG_RERANKER_BATCH_SIZE", "32")
    monkeypatch.setenv("RAG_RERANKER_MAX_LENGTH", "256")
    make_reranker(Settings()).rerank("q", ["a"])
    (encoder,) = stub_encoder.instances
    assert encoder.kwargs["threads"] == 2
    assert encoder.rerank_calls[0][2] == 32
    assert encoder.model.tokenizer.calls[0]["max_length"] == 256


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
