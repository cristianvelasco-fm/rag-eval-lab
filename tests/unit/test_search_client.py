import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "search_client.py"


@pytest.fixture
def client() -> ModuleType:
    spec = importlib.util.spec_from_file_location("search_client", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prints_hits_and_exits_zero(
    client: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hits = [{"doc_id": "42", "score": 0.5, "snippet": "line one\nline two"}]
    monkeypatch.setattr(client, "search", lambda *args, **kwargs: hits)
    assert client.main(["--base-url", "http://x"]) == 0
    out = capsys.readouterr().out
    assert "42" in out and "line one line two" in out


def test_custom_queries_replace_defaults(
    client: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake_search(base_url: str, query: str, strategy: str, k: int) -> list[dict[str, Any]]:
        seen.append(query)
        return [{"doc_id": "1", "score": 1.0, "snippet": "s"}]

    monkeypatch.setattr(client, "search", fake_search)
    assert client.main(["--query", "first", "--query", "second"]) == 0
    assert set(seen) == {"first", "second"}


def test_empty_results_exit_non_zero(
    client: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty: list[dict[str, Any]] = []
    monkeypatch.setattr(client, "search", lambda *args, **kwargs: empty)
    assert client.main([]) == 1
    assert "error: " in capsys.readouterr().err


def test_http_failure_exits_non_zero(
    client: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*args: object, **kwargs: object) -> list[dict[str, Any]]:
        raise OSError("connection refused")

    monkeypatch.setattr(client, "search", boom)
    assert client.main([]) == 1
    assert "connection refused" in capsys.readouterr().err


def test_search_posts_json_and_returns_results(
    client: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read(self, *args: object) -> bytes:
            return json.dumps({"results": [{"doc_id": "1"}]}).encode()

    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        return FakeResponse()

    monkeypatch.setattr(client.urllib.request, "urlopen", fake_urlopen)
    assert client.search("http://h:1/", "q", "bm25", 2) == [{"doc_id": "1"}]
    assert captured["url"] == "http://h:1/search"
    assert captured["body"] == {"query": "q", "strategy": "bm25", "k": 2}
