"""SciFact sentence boundaries and evidence, aligned with the BEIR corpus.

BEIR joins each abstract into one text, but SciFact's evidence refers to the sentences of the
original abstract list. The original corpus (AI2, `data.tar.gz`) is downloaded with a pinned
checksum, like BEIR, and never versioned. Its sentences are located inside the BEIR text, so
the evidence can be compared with character offsets.
"""

import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from rag_eval_lab.datasets.beir import (
    DEFAULT_ATTEMPTS,
    DEFAULT_BACKOFF_S,
    DatasetSpec,
    Document,
    download_verified,
    extract_archive,
    is_valid,
    load_qrels,
    load_query_metadata,
)

RATIONALES_SPEC = DatasetSpec(
    url="https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
    sha256="11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be",
)

_MARKER = ".sha256"
_CORPUS = "corpus.jsonl"


class AlignmentError(Exception):
    """Raised when a sentence of the original abstract cannot be found in the BEIR text."""

    def __init__(self, doc_id: str, sentence_index: int) -> None:
        super().__init__(
            f"sentence {sentence_index} of document {doc_id} was not found in its BEIR text"
        )
        self.doc_id = doc_id
        self.sentence_index = sentence_index


def fetch_rationales(
    data_dir: Path,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_S,
) -> Path:
    """Download the original SciFact corpus into `data_dir/scifact/rationales`.

    Returns the path of its `corpus.jsonl`. Only that file is kept. The archive is verified
    against `RATIONALES_SPEC` before anything is stored, and a valid copy is reused. Download
    the BEIR dataset first: refreshing it replaces the `scifact` directory.
    """
    target = data_dir / "scifact" / "rationales"
    if is_valid(target, RATIONALES_SPEC, (_CORPUS,)):
        return target / _CORPUS

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".rationales-", dir=target.parent))
    try:
        archive = staging / "data.tar.gz"
        download_verified(RATIONALES_SPEC, archive, attempts=attempts, backoff_s=backoff_s)
        extracted = staging / "extracted"
        extract_archive(archive, extracted)
        source = extracted / "data" / _CORPUS
        if not source.is_file():
            raise ValueError(f"archive does not contain data/{_CORPUS}")
        ready = staging / "ready"
        ready.mkdir()
        source.replace(ready / _CORPUS)
        (ready / _MARKER).write_text(RATIONALES_SPEC.sha256 + "\n", encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        ready.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target / _CORPUS


def _normalize(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space and trim, mapping each kept character back.

    Returns the normalized text and, for each of its characters, the offset in `text`.
    """
    chars: list[str] = []
    offsets: list[int] = []
    gap: int | None = None  # offset of the first whitespace character of a pending run
    for index, char in enumerate(text):
        if char.isspace():
            if chars and gap is None:
                gap = index
            continue
        if gap is not None:
            chars.append(" ")
            offsets.append(gap)
            gap = None
        chars.append(char)
        offsets.append(index)
    return "".join(chars), offsets


def _align(doc_id: str, text: str, sentences: Sequence[str]) -> list[tuple[int, int]]:
    normalized, offsets = _normalize(text)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for index, sentence in enumerate(sentences):
        wanted = " ".join(sentence.split())
        if not wanted:
            spans.append((offsets[cursor] if cursor < len(offsets) else len(text),) * 2)
            continue
        found = normalized.find(wanted, cursor)
        if found < 0:
            raise AlignmentError(doc_id, index)
        end = found + len(wanted)
        spans.append((offsets[found], offsets[end - 1] + 1))
        cursor = end
    return spans


def load_sentence_spans(
    rationale_corpus: Path, corpus: Sequence[Document]
) -> dict[str, list[tuple[int, int]]]:
    """Locate each sentence of the original abstracts inside the BEIR text of `corpus`.

    `rationale_corpus` is the `corpus.jsonl` of the original SciFact release. Returns, for
    each document of `corpus` that has an original abstract, the `[start, end)` offsets over
    `Document.text` of its sentences, indexed like the evidence. Sentences are searched in
    order after collapsing whitespace, so extra spaces and non-ASCII text do not matter.
    Documents without an original abstract are left out.

    Raises:
        AlignmentError: if a sentence is not found in the BEIR text of its document.
    """
    abstracts: dict[str, list[str]] = {}
    with rationale_corpus.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            abstracts[str(row["doc_id"])] = [str(s) for s in row["abstract"]]
    return {
        doc.id: _align(doc.id, doc.text, abstracts[doc.id]) for doc in corpus if doc.id in abstracts
    }


def load_evidence(path: Path, split: str = "test") -> dict[str, set[tuple[str, int]]]:
    """Read the evidence of the queries of `split` from a BEIR dataset directory.

    Returns `query_id -> {(doc_id, sentence_index)}`, taken from the `metadata` of
    `queries.jsonl`. Queries of the split without evidence are left out.
    """
    in_split = load_qrels(path, split)
    evidence: dict[str, set[tuple[str, int]]] = {}
    for query_id, metadata in load_query_metadata(path).items():
        if query_id not in in_split:
            continue
        pairs = {
            (str(doc_id), int(index))
            for doc_id, entries in metadata.items()
            for entry in entries
            for index in entry["sentences"]
        }
        if pairs:
            evidence[query_id] = pairs
    return evidence
