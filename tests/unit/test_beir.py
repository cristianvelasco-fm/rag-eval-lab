import hashlib
import io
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
