"""Seed the index with the first documents of SciFact: ``python -m rag_eval_lab.seed``."""

import argparse
import asyncio
import sys
from collections.abc import Sequence

from rag_eval_lab.datasets.beir import ChecksumError, Document, download_dataset, load_beir
from rag_eval_lab.db.session import make_engine, session_factory
from rag_eval_lab.embed import make_embedder
from rag_eval_lab.ingest import IngestResult, ingest
from rag_eval_lab.settings import get_settings

DEFAULT_N = 500


def first_n_documents(corpus: Sequence[Document], n: int) -> list[Document]:
    """The first `n` documents of `corpus`, in file order.

    Raises:
        ValueError: if `n` is below 1.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    return list(corpus[:n])


async def seed(n: int = DEFAULT_N, *, index_name: str = "fixed-256") -> IngestResult:
    """Download SciFact if missing and ingest its first `n` documents into `index_name`.

    Idempotent: the download is reused when its checksum matches and ingestion skips
    documents that are already stored, so a second run reports ``ingested=0``.

    Raises:
        ChecksumError: if the downloaded archive does not match the pinned checksum.
        ValueError: if `n` is below 1.
    """
    settings = get_settings()
    path = download_dataset("scifact", settings.data_dir)
    docs = first_n_documents(load_beir(path).corpus, n)
    embedder = make_embedder(settings)
    engine = make_engine(settings.database_url)
    try:
        async with session_factory(engine)() as session:
            return await ingest(session, index_name, docs, embedder)
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_lab.seed")
    parser.add_argument(
        "--n", type=int, default=DEFAULT_N, help="number of documents (default: %(default)s)"
    )
    args = parser.parse_args(argv)

    try:
        result = asyncio.run(seed(args.n))
    except (ChecksumError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"ingested={result.ingested} skipped={result.skipped} replaced={result.replaced} "
        f"backfilled={result.backfilled}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
