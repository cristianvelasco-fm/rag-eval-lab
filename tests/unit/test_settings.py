from collections.abc import Iterator

import pytest

from rag_eval_lab.settings import Settings, get_settings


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
