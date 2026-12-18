"""Download, verify and read BEIR datasets."""

import hashlib
import json
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1 << 20
_MARKER = ".sha256"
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

    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as fh:
        next(fh, None)  # header: query-id, corpus-id, score
        for line in fh:
            if not line.strip():
                continue
            query_id, doc_id, score = line.rstrip("\r\n").split("\t")
            qrels.setdefault(query_id, {})[doc_id] = int(score)

    queries: dict[str, str] = {}
    with (path / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row["_id"]) in qrels:
                queries[str(row["_id"])] = row["text"]

    return BeirDataset(corpus=corpus, queries=queries, qrels=qrels)


def _fetch(url: str, dest_file: Path, timeout: float = 60.0) -> str:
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


def _is_valid(target: Path, spec: DatasetSpec) -> bool:
    """A dataset is valid when its files exist and its marker holds the spec's sha256.

    The `.sha256` marker is written only after a verified download of the pinned archive.
    """
    marker = target / _MARKER
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != spec.sha256:
        return False
    return all((target / name).is_file() for name in _REQUIRED_FILES)


def download_dataset(name: str, dest: Path, *, attempts: int = 3, backoff_s: float = 2.0) -> Path:
    """Download dataset `name` into `dest/<name>` and return that directory.

    The archive goes to a temporary file, its sha256 is verified, and only then it is
    extracted. On any failure nothing is left behind. An existing valid dataset is reused.

    Transient network errors (connection failures, timeouts, HTTP 429 and 5xx) are retried
    up to `attempts` times in total, waiting `backoff_s` seconds and doubling each time. Other
    errors, including a checksum mismatch, fail immediately; the last error is re-raised.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    try:
        spec = DATASETS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(DATASETS)}") from None

    target = dest / name
    if _is_valid(target, spec):
        return target

    dest.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=dest))
    try:
        archive = staging / f"{name}.zip"
        actual = _fetch_with_retries(spec.url, archive, attempts, backoff_s)
        if actual != spec.sha256:
            raise ChecksumError(f"sha256 mismatch for {name}: expected {spec.sha256}, got {actual}")
        extracted = staging / "extracted"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extracted)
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
