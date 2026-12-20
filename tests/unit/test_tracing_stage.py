import pytest

from rag_eval_lab import tracing
from rag_eval_lab.settings import Settings


def test_stage_outside_a_request_is_a_no_op() -> None:
    with tracing.stage("embed"):
        pass


def test_stage_propagates_exceptions() -> None:
    with pytest.raises(RuntimeError, match="boom"), tracing.stage("fuse"):
        raise RuntimeError("boom")


def test_tracing_defaults_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_TRACING", raising=False)
    monkeypatch.delenv("RAG_OTLP_ENDPOINT", raising=False)
    settings = Settings()
    assert settings.tracing == "none"
    assert settings.otlp_endpoint is None


def test_tracing_rejects_unknown_exporter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_TRACING", "zipkin")
    with pytest.raises(ValueError, match="tracing"):
        Settings()
