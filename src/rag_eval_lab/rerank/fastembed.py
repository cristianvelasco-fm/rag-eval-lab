from __future__ import annotations

import threading
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder


class FastReranker:
    """ONNX cross-encoder backed by the `fastembed` library (CPU only, no API key).

    The model is loaded on the first call to `rerank`, so building the reranker is cheap
    and a process that never reranks never pays for it.
    """

    def __init__(self, model: str, cache_dir: Path | None = None) -> None:
        self._model_name = model
        self._cache_dir = cache_dir
        self._model: TextCrossEncoder | None = None
        self._lock = threading.Lock()
        self.name = f"{model}@fastembed-{version('fastembed')}"

    def _load(self) -> TextCrossEncoder:
        with self._lock:
            if self._model is None:
                self._model = TextCrossEncoder(
                    model_name=self._model_name,
                    cache_dir=str(self._cache_dir) if self._cache_dir is not None else None,
                )
            return self._model

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [float(score) for score in self._load().rerank(query, list(texts))]
