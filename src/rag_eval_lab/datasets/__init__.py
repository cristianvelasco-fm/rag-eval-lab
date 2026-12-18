"""BEIR dataset download and loading."""

from rag_eval_lab.datasets.beir import (
    DATASETS,
    BeirDataset,
    ChecksumError,
    DatasetSpec,
    Document,
    download_dataset,
    load_beir,
)

__all__ = [
    "DATASETS",
    "BeirDataset",
    "ChecksumError",
    "DatasetSpec",
    "Document",
    "download_dataset",
    "load_beir",
]
