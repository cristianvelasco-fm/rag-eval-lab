"""Download, verify and read BEIR datasets."""

import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CHUNK_SIZE = 1 << 20
_MARKER = ".sha256"
_TIMEOUT_S = 120.0
DEFAULT_ATTEMPTS = 5
DEFAULT_BACKOFF_S = 2.0
_REQUIRED_FILES = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")


class ChecksumError(Exception):
    """Raised when a downloaded archive does not match its pinned sha256."""


@dataclass(frozen=True)
class DatasetSpec:
    url: str
    sha256: str


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class BeirDataset:
    corpus: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


DATASETS: dict[str, DatasetSpec] = {
    "scifact": DatasetSpec(
        url="https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        sha256="536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    ),
}


def load_beir(path: Path, split: str = "test") -> BeirDataset:
    """Read a BEIR dataset directory.

    `queries` only keeps the queries that have judgements in the split's qrels.
    """
    corpus: list[Document] = []
    with (path / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            corpus.append(
                Document(
                    id=str(row["_id"]),
                    title=row.get("title") or "",
                    text=row.get("text") or "",
                )
            )

    qrels = load_qrels(path, split)
    queries = {
        query_id: row["text"] for query_id, row in _read_queries(path).items() if query_id in qrels
    }
    return BeirDataset(corpus=corpus, queries=queries, qrels=qrels)


def load_qrels(path: Path, split: str = "test") -> dict[str, dict[str, int]]:
    """Read the relevance judgements `qrels/<split>.tsv` of a BEIR dataset directory."""
    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as fh:
        next(fh, None)  # header: query-id, corpus-id, score
        for line in fh:
            if not line.strip():
                continue
            query_id, doc_id, score = line.rstrip("\r\n").split("\t")
            qrels.setdefault(query_id, {})[doc_id] = int(score)
    return qrels


def _read_queries(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with (path / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["_id"])] = row
    return rows


def load_query_metadata(path: Path) -> dict[str, dict[str, Any]]:
    """Read the `metadata` object of every query in `queries.jsonl` (`{}` when absent).

    SciFact stores the evidence of a query there, as
    `{doc_id: [{"sentences": [index, ...], "label": ...}]}`.
    """
    return {query_id: row.get("metadata") or {} for query_id, row in _read_queries(path).items()}


def _fetch(url: str, dest_file: Path, timeout: float = _TIMEOUT_S) -> str:
    """Stream `url` into `dest_file` and return the sha256 hex digest of the bytes written.

    `timeout` (seconds) applies to the connection and to each socket read.
    """
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=timeout) as response, dest_file.open("wb") as out:
        while chunk := response.read(_CHUNK_SIZE):
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def _is_transient(exc: Exception) -> bool:
    """Whether a download error is worth retrying.

    Connection-level failures, timeouts, HTTP 429 and HTTP 5xx are transient; any other
    HTTP status (e.g. 404) is not.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or exc.code >= 500
    return isinstance(exc, urllib.error.URLError | TimeoutError | ConnectionError)


def _fetch_with_retries(url: str, dest_file: Path, attempts: int, backoff_s: float) -> str:
    """Call `_fetch`, retrying transient network errors with exponential backoff.

    Waits `backoff_s`, then twice that, and so on between attempts. A partial file left by a
    failed attempt is removed before retrying. The last error is re-raised once `attempts`
    are exhausted; non-transient errors are raised immediately.
    """
    for attempt in range(1, attempts + 1):
        try:
            return _fetch(url, dest_file)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            dest_file.unlink(missing_ok=True)
            if attempt == attempts or not _is_transient(exc):
                raise
            delay = backoff_s * 2 ** (attempt - 1)
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            print(
                f"download failed (attempt {attempt}/{attempts}): {reason}; retrying in {delay:g}s",
                file=sys.stderr,
            )
            time.sleep(delay)
    raise AssertionError("unreachable: attempts must be >= 1")  # pragma: no cover


def is_valid(target: Path, spec: DatasetSpec, required: tuple[str, ...] = _REQUIRED_FILES) -> bool:
    """A dataset is valid when its `required` files exist and its marker holds the spec's sha256.

    The `.sha256` marker is written only after a verified download of the pinned archive.
    """
    marker = target / _MARKER
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != spec.sha256:
        return False
    return all((target / name).is_file() for name in required)


def download_verified(spec: DatasetSpec, archive: Path, *, attempts: int, backoff_s: float) -> None:
    """Download `spec.url` to `archive` (with retries) and check its sha256.

    Raises:
        ChecksumError: if the downloaded bytes do not match `spec.sha256`.
    """
    actual = _fetch_with_retries(spec.url, archive, attempts, backoff_s)
    if actual != spec.sha256:
        raise ChecksumError(f"sha256 mismatch for {spec.url}: expected {spec.sha256}, got {actual}")


def extract_archive(archive: Path, dest: Path) -> None:
    """Extract a `.zip` or `.tar.gz` archive into `dest`, chosen by the file name."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    elif archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest, filter="data")
    else:
        raise ValueError(f"unsupported archive format: {archive.name}")


def download_dataset(
    name: str,
    dest: Path,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_S,
) -> Path:
    """Download dataset `name` into `dest/<name>` and return that directory.

    The archive goes to a temporary file, its sha256 is verified, and only then it is
    extracted. On any failure nothing is left behind. An existing valid dataset (its files and a
    `.sha256` marker equal to the pinned checksum) is reused without any network request.

    Transient network errors (connection failures, timeouts, HTTP 429 and 5xx) are retried
    up to `attempts` times in total (5 by default), waiting `backoff_s` seconds and doubling each
    time (2, 4, 8 and 16 s by default). Other
    errors, including a checksum mismatch, fail immediately; the last error is re-raised.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    try:
        spec = DATASETS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(DATASETS)}") from None

    target = dest / name
    if is_valid(target, spec):
        return target

    dest.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=dest))
    try:
        archive = staging / f"{name}.zip"
        download_verified(spec, archive, attempts=attempts, backoff_s=backoff_s)
        extracted = staging / "extracted"
        extract_archive(archive, extracted)
        source = extracted / name
        if not source.is_dir():
            raise ValueError(f"archive for {name} does not contain a '{name}/' directory")
        (source / _MARKER).write_text(spec.sha256 + "\n", encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        source.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target
