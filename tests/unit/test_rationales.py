import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from rag_eval_lab.datasets import beir, scifact_rationales
from rag_eval_lab.datasets.beir import ChecksumError, DatasetSpec, Document, load_beir
from rag_eval_lab.datasets.scifact_rationales import (
    RATIONALES_SPEC,
    AlignmentError,
    fetch_rationales,
    load_evidence,
    load_sentence_spans,
)

MINI = Path(__file__).parent.parent / "fixtures" / "mini_beir"
RATIONALES = MINI / "rationales" / "corpus.jsonl"


def _norm(text: str) -> str:
    return " ".join(text.split())


def _write_rationales(path: Path, rows: dict[int, list[str]]) -> Path:
    lines = [
        json.dumps({"doc_id": doc_id, "title": "t", "abstract": sentences, "structured": False})
        for doc_id, sentences in rows.items()
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_alignment_maps_every_sentence() -> None:
    corpus = load_beir(MINI).corpus
    spans = load_sentence_spans(RATIONALES, corpus)
    original = {
        str(row["doc_id"]): row["abstract"]
        for row in map(json.loads, RATIONALES.read_text(encoding="utf-8").splitlines())
        if row
    }

    assert set(spans) == {d.id for d in corpus}
    for doc in corpus:
        sentences = original[doc.id]
        assert len(spans[doc.id]) == len(sentences)
        for (start, end), sentence in zip(spans[doc.id], sentences, strict=True):
            assert _norm(doc.text[start:end]) == _norm(sentence)


def test_alignment_handles_extra_whitespace_and_unicode(tmp_path: Path) -> None:
    alpha, e_upper, e_lower = chr(0x3B1), chr(0xC9), chr(0xE9)
    first = f"{alpha}-synuclein   aggregates\nin neurons."
    second = f"{e_upper}tudes show\tit."
    third = f"Caf{e_lower} data agree."
    text = f"  {first}  {second}   {third} "
    sentences = [_norm(first), _norm(second), _norm(third)]
    rationales = _write_rationales(tmp_path / "corpus.jsonl", {7: sentences})

    spans = load_sentence_spans(rationales, [Document("7", "t", text)])["7"]

    assert [text[s:e] for s, e in spans] == [first, second, third]


def test_alignment_repeated_sentence_advances_in_order(tmp_path: Path) -> None:
    text = "Same words here. Same words here."
    rationales = _write_rationales(tmp_path / "corpus.jsonl", {1: ["Same words here."] * 2})

    spans = load_sentence_spans(rationales, [Document("1", "t", text)])["1"]

    assert spans == [(0, 16), (17, 33)]


def test_alignment_error_names_doc_and_sentence(tmp_path: Path) -> None:
    rationales = _write_rationales(tmp_path / "corpus.jsonl", {3: ["First one.", "Not in text."]})

    with pytest.raises(AlignmentError, match="sentence 1 of document 3") as raised:
        load_sentence_spans(rationales, [Document("3", "t", "First one. Something else.")])

    assert (raised.value.doc_id, raised.value.sentence_index) == ("3", 1)


def test_alignment_skips_documents_without_an_original_abstract(tmp_path: Path) -> None:
    rationales = _write_rationales(tmp_path / "corpus.jsonl", {1: ["Only one."]})
    corpus = [Document("1", "t", "Only one."), Document("2", "t", "No abstract for me.")]

    assert set(load_sentence_spans(rationales, corpus)) == {"1"}


def test_load_evidence_skips_queries_without_metadata() -> None:
    assert load_evidence(MINI) == {"q1": {("d1", 0)}, "q2": {("d2", 1)}}


def test_load_evidence_keeps_only_the_split_and_unions_evidence_sets(tmp_path: Path) -> None:
    (tmp_path / "qrels").mkdir()
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\n", encoding="utf-8"
    )
    queries = [
        {
            "_id": "q1",
            "text": "a",
            "metadata": {
                "d1": [
                    {"sentences": [0, 2], "label": "SUPPORT"},
                    {"sentences": [2], "label": "CONTRADICT"},
                ],
                "d9": [{"sentences": [4], "label": "SUPPORT"}],
            },
        },
        {"_id": "q2", "text": "b"},
        {"_id": "q3", "text": "c", "metadata": {"d1": [{"sentences": [1], "label": "SUPPORT"}]}},
    ]
    (tmp_path / "queries.jsonl").write_text(
        "\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8"
    )

    assert load_evidence(tmp_path) == {"q1": {("d1", 0), ("d1", 2), ("d9", 4)}}


def test_rationales_checksum_pinned() -> None:
    assert RATIONALES_SPEC.sha256 == (
        "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
    )
    assert RATIONALES_SPEC.url.endswith("/release/latest/data.tar.gz")


def _tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, body in (("data/corpus.jsonl", b'{"doc_id": 1}\n'), ("data/claims.jsonl", b"{}")):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def _serve(monkeypatch: pytest.MonkeyPatch, payload: bytes, sha256: str) -> list[str]:
    calls: list[str] = []

    def fake_fetch(url: str, dest_file: Path) -> str:
        calls.append(url)
        dest_file.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    monkeypatch.setattr(beir, "_fetch", fake_fetch)
    monkeypatch.setattr(
        scifact_rationales, "RATIONALES_SPEC", DatasetSpec("http://x/data.tar.gz", sha256)
    )
    return calls


def test_fetch_rationales_keeps_only_the_corpus_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _tarball()
    calls = _serve(monkeypatch, payload, hashlib.sha256(payload).hexdigest())

    corpus = fetch_rationales(tmp_path)

    assert corpus == tmp_path / "scifact" / "rationales" / "corpus.jsonl"
    assert corpus.read_text(encoding="utf-8") == '{"doc_id": 1}\n'
    assert sorted(p.name for p in corpus.parent.iterdir()) == [".sha256", "corpus.jsonl"]
    assert [p.name for p in (tmp_path / "scifact").iterdir()] == ["rationales"]
    assert fetch_rationales(tmp_path) == corpus
    assert len(calls) == 1


def test_fetch_rationales_rejects_a_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _tarball(), "0" * 64)

    with pytest.raises(ChecksumError):
        fetch_rationales(tmp_path)

    assert list((tmp_path / "scifact").iterdir()) == []
