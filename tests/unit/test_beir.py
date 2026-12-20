import hashlib
import io
import time
import urllib.error
import zipfile
from pathlib import Path

import pytest

from rag_eval_lab.datasets import beir
from rag_eval_lab.datasets.beir import (
    ChecksumError,
    DatasetSpec,
    download_dataset,
    load_beir,
)

FIXTURE = Path(__file__).parent.parent / "fixtures" / "mini_beir"


def _build_zip(name: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for rel in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"):
            zf.write(FIXTURE / rel, f"{name}/{rel}")
    return buf.getvalue()


def _patch_fetch(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    calls: list[str] = []

    def fake_fetch(url: str, dest_file: Path) -> str:
        calls.append(url)
        dest_file.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    monkeypatch.setattr(beir, "_fetch", fake_fetch)
    return calls


def _register(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    spec = DatasetSpec(url="http://x/mini.zip", sha256=hashlib.sha256(payload).hexdigest())
    monkeypatch.setitem(beir.DATASETS, "mini", spec)


def test_load_mini_beir() -> None:
    ds = load_beir(FIXTURE)
    assert len(ds.corpus) == 6
    assert set(ds.queries) == {"q1", "q2", "q3"}  # q4 has no qrels
    assert ds.qrels["q1"] == {"d1": 2, "d5": 1}
    assert ds.qrels["q3"]["d4"] == 0
    assert all(isinstance(v, int) for rels in ds.qrels.values() for v in rels.values())


def test_load_tolerates_missing_title(tmp_path: Path) -> None:
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text('{"_id": "a", "text": "hello"}\n', encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text('{"_id": "q", "text": "hi"}\n', encoding="utf-8")
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq\ta\t1\n")
    ds = load_beir(tmp_path)
    assert ds.corpus[0].title == ""
    assert ds.corpus[0].text == "hello"


def test_document_with_empty_text_loads() -> None:
    ds = load_beir(FIXTURE)
    empty = next(d for d in ds.corpus if d.id == "d6")
    assert empty.text == ""
    assert empty.title == "Empty placeholder"


def test_checksum_mismatch_raises_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fetch(monkeypatch, b"truncated download")
    spec = DatasetSpec(url="http://x/mini.zip", sha256="0" * 64)
    monkeypatch.setitem(beir.DATASETS, "mini", spec)
    with pytest.raises(ChecksumError):
        download_dataset("mini", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_extracts_and_marks_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _build_zip("mini")
    _patch_fetch(monkeypatch, payload)
    _register(monkeypatch, payload)
    path = download_dataset("mini", tmp_path)
    assert path == tmp_path / "mini"
    assert len(load_beir(path).corpus) == 6
    assert [p.name for p in tmp_path.iterdir()] == ["mini"]


def test_existing_valid_dataset_skips_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _build_zip("mini")
    calls = _patch_fetch(monkeypatch, payload)
    _register(monkeypatch, payload)
    download_dataset("mini", tmp_path)
    download_dataset("mini", tmp_path)
    assert len(calls) == 1


def test_dataset_without_marker_is_downloaded_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _build_zip("mini")
    calls = _patch_fetch(monkeypatch, payload)
    _register(monkeypatch, payload)
    (tmp_path / "mini").mkdir()
    (tmp_path / "mini" / "corpus.jsonl").write_text("")
    download_dataset("mini", tmp_path)
    assert len(calls) == 1
    assert (tmp_path / "mini" / "qrels" / "test.tsv").is_file()


def test_unknown_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown dataset"):
        download_dataset("nope", tmp_path)


def test_fetch_streams_and_hashes_local_file(tmp_path: Path) -> None:
    payload = b"synthetic payload " * 1000
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    dest = tmp_path / "copy.bin"
    digest = beir._fetch(source.as_uri(), dest)
    assert dest.read_bytes() == payload
    assert digest == hashlib.sha256(payload).hexdigest()


def test_loader_skips_blank_lines(tmp_path: Path) -> None:
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        '\n{"_id": "a", "title": "t", "text": "hello"}\n   \n', encoding="utf-8"
    )
    (tmp_path / "queries.jsonl").write_text('\n{"_id": "q", "text": "hi"}\n\n', encoding="utf-8")
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n\nq\ta\t1\n\n")
    ds = load_beir(tmp_path)
    assert [d.id for d in ds.corpus] == ["a"]
    assert ds.queries == {"q": "hi"}
    assert ds.qrels == {"q": {"a": 1}}


def test_archive_without_dataset_directory_raises_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("other/corpus.jsonl", "")
    payload = buf.getvalue()
    _patch_fetch(monkeypatch, payload)
    _register(monkeypatch, payload)
    with pytest.raises(ValueError, match="does not contain a 'mini/' directory"):
        download_dataset("mini", tmp_path)
    assert list(tmp_path.iterdir()) == []


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x/mini.zip", code, "error", None, None)  # type: ignore[arg-type]


def _fail_then_succeed(
    monkeypatch: pytest.MonkeyPatch, errors: list[Exception], payload: bytes
) -> list[str]:
    """Fake `_fetch` that raises `errors` in order (leaving a partial file), then succeeds."""
    calls: list[str] = []

    def fake_fetch(url: str, dest_file: Path) -> str:
        calls.append(url)
        if len(calls) <= len(errors):
            dest_file.write_bytes(b"partial")
            raise errors[len(calls) - 1]
        dest_file.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    monkeypatch.setattr(beir, "_fetch", fake_fetch)
    return calls


def test_download_retries_transient_error_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _build_zip("mini")
    _register(monkeypatch, payload)
    errors: list[Exception] = [
        urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")),
        TimeoutError("timed out"),
    ]
    calls = _fail_then_succeed(monkeypatch, errors, payload)
    path = download_dataset("mini", tmp_path, backoff_s=0)
    assert len(calls) == 3
    assert len(load_beir(path).corpus) == 6
    assert [p.name for p in tmp_path.iterdir()] == ["mini"]
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("download failed (attempt 1/5): ")
    assert "Connection refused" in lines[0]
    assert lines[0].endswith("; retrying in 0s")


@pytest.mark.parametrize("code", [429, 500, 503])
def test_download_retries_http_429_and_5xx(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _build_zip("mini")
    _register(monkeypatch, payload)
    calls = _fail_then_succeed(monkeypatch, [_http_error(code)], payload)
    download_dataset("mini", tmp_path, backoff_s=0)
    assert len(calls) == 2


def test_download_backoff_doubles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _build_zip("mini")
    _register(monkeypatch, payload)
    errors: list[Exception] = [ConnectionResetError("reset"), ConnectionResetError("reset")]
    _fail_then_succeed(monkeypatch, errors, payload)
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    download_dataset("mini", tmp_path, backoff_s=2.0)
    assert sleeps == [2.0, 4.0]


def test_download_defaults_to_five_attempts_with_growing_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _build_zip("mini")
    _register(monkeypatch, payload)
    errors: list[Exception] = [urllib.error.URLError("refused") for _ in range(10)]
    calls = _fail_then_succeed(monkeypatch, errors, payload)
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    with pytest.raises(urllib.error.URLError, match="refused"):
        download_dataset("mini", tmp_path)
    assert len(calls) == 5
    assert sleeps == [2.0, 4.0, 8.0, 16.0]


def test_download_reuses_valid_local_copy_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _build_zip("mini")
    _register(monkeypatch, payload)
    calls = _patch_fetch(monkeypatch, payload)
    first = download_dataset("mini", tmp_path, backoff_s=0)
    assert len(calls) == 1
    again = download_dataset("mini", tmp_path, backoff_s=0)
    assert again == first
    assert len(calls) == 1
    marker = (first / ".sha256").read_text(encoding="utf-8").strip()
    assert marker == hashlib.sha256(payload).hexdigest()


def test_download_refetches_when_marker_checksum_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _build_zip("mini")
    _register(monkeypatch, payload)
    calls = _patch_fetch(monkeypatch, payload)
    path = download_dataset("mini", tmp_path, backoff_s=0)
    (path / ".sha256").write_text("stale", encoding="utf-8")
    download_dataset("mini", tmp_path, backoff_s=0)
    assert len(calls) == 2


def test_download_gives_up_after_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _build_zip("mini")
    _register(monkeypatch, payload)
    errors: list[Exception] = [urllib.error.URLError("refused") for _ in range(5)]
    calls = _fail_then_succeed(monkeypatch, errors, payload)
    with pytest.raises(urllib.error.URLError, match="refused"):
        download_dataset("mini", tmp_path, attempts=3, backoff_s=0)
    assert len(calls) == 3
    assert list(tmp_path.iterdir()) == []


def test_download_does_not_retry_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _build_zip("mini")
    _register(monkeypatch, payload)
    calls = _fail_then_succeed(monkeypatch, [_http_error(404)], payload)
    with pytest.raises(urllib.error.HTTPError):
        download_dataset("mini", tmp_path, backoff_s=0)
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == []


def test_download_does_not_retry_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _patch_fetch(monkeypatch, b"corrupted")
    spec = DatasetSpec(url="http://x/mini.zip", sha256="0" * 64)
    monkeypatch.setitem(beir.DATASETS, "mini", spec)
    with pytest.raises(ChecksumError):
        download_dataset("mini", tmp_path, backoff_s=0)
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == []


def test_download_rejects_invalid_attempts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="attempts"):
        download_dataset("scifact", tmp_path, attempts=0)
