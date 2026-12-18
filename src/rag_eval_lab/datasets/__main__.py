"""Command line entry point: ``python -m rag_eval_lab.datasets download <name>``."""

import argparse
import sys
from collections.abc import Sequence

from rag_eval_lab.datasets.beir import DATASETS, ChecksumError, download_dataset
from rag_eval_lab.settings import get_settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_lab.datasets")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="download and verify a BEIR dataset")
    download.add_argument("name", choices=sorted(DATASETS))
    args = parser.parse_args(argv)

    try:
        path = download_dataset(args.name, get_settings().data_dir)
    except (ChecksumError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
