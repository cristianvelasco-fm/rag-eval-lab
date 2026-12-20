from collections.abc import Iterator

import pytest

from rag_eval_lab.settings import Settings, get_settings

DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_LENGTH = None
DEFAULT_DEPTH = 100


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CANDIDATES", "50")
    assert Settings().candidates == 50
    assert get_settings().candidates == 50


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RAG_CANDIDATES", "RAG_EMBEDDING_DIM", "RAG_EMBEDDING_MODEL"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings()
    assert settings.embedding_dim == 384
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.candidates == 100


def test_embedder_defaults_to_fastembed_and_accepts_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_EMBEDDER", raising=False)
    assert Settings().embedder == "fastembed"
    monkeypatch.setenv("RAG_EMBEDDER", "hash")
    assert Settings().embedder == "hash"


def test_embedder_rejects_unknown_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDER", "openai")
    with pytest.raises(ValueError):
        Settings()


def test_reranker_model_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_RERANKER_MODEL", raising=False)
    assert Settings().reranker_model == "Xenova/ms-marco-MiniLM-L-6-v2"
    monkeypatch.setenv("RAG_RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2")
    assert Settings().reranker_model == "Xenova/ms-marco-MiniLM-L-12-v2"


def test_reranker_defaults_keep_the_model_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "RAG_RERANKER_THREADS",
        "RAG_RERANKER_BATCH_SIZE",
        "RAG_RERANKER_MAX_LENGTH",
        "RAG_RERANK_DEPTH",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings()
    assert settings.reranker_threads is None
    assert settings.reranker_batch_size == DEFAULT_BATCH_SIZE
    assert settings.reranker_max_length == DEFAULT_MAX_LENGTH
    assert settings.rerank_depth == DEFAULT_DEPTH


def test_reranker_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_RERANKER_THREADS", "4")
    monkeypatch.setenv("RAG_RERANKER_BATCH_SIZE", "16")
    monkeypatch.setenv("RAG_RERANKER_MAX_LENGTH", "256")
    monkeypatch.setenv("RAG_RERANK_DEPTH", "30")
    settings = Settings()
    assert (settings.reranker_threads, settings.reranker_batch_size) == (4, 16)
    assert (settings.reranker_max_length, settings.rerank_depth) == (256, 30)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RAG_RERANKER_THREADS", "0"),
        ("RAG_RERANKER_BATCH_SIZE", "0"),
        ("RAG_RERANKER_MAX_LENGTH", "0"),
        ("RAG_RERANK_DEPTH", "0"),
        ("RAG_RERANK_DEPTH", "101"),
    ],
)
def test_reranker_settings_reject_out_of_range_values(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        Settings()
