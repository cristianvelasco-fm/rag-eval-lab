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

    `threads` bounds the ONNX Runtime threads (None lets the runtime choose), `batch_size` is
    the number of (query, text) pairs scored per model call, and `max_length` caps the tokens
    of a pair (None keeps the model's own limit); longer pairs are truncated.
    """

    def __init__(
        self,
        model: str,
        cache_dir: Path | None = None,
        threads: int | None = None,
        batch_size: int = 64,
        max_length: int | None = None,
    ) -> None:
        self._model_name = model
        self._cache_dir = cache_dir
        self._threads = threads
        self._batch_size = batch_size
        self._max_length = max_length
        self._model: TextCrossEncoder | None = None
        self._lock = threading.Lock()
        self.name = f"{model}@fastembed-{version('fastembed')}"
        if (
            max_length is not None
        ):  # a different input changes the scores, so it is part of the name
            self.name += f"+max_length={max_length}"

    def _load(self) -> TextCrossEncoder:
        with self._lock:
            if self._model is None:
                self._model = TextCrossEncoder(
                    model_name=self._model_name,
                    cache_dir=str(self._cache_dir) if self._cache_dir is not None else None,
                    threads=self._threads,
                )
                if self._max_length is not None:
                    self._limit_tokens(self._model, self._max_length)
            return self._model

    @staticmethod
    def _limit_tokens(encoder: TextCrossEncoder, max_length: int) -> None:
        """Set the tokenizer's truncation limit, keeping its truncation side."""
        tokenizer = encoder.model.tokenizer  # type: ignore[attr-defined]
        side = (tokenizer.truncation or {}).get("direction", "right")
        tokenizer.enable_truncation(max_length=max_length, direction=side)

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._load().rerank(query, list(texts), batch_size=self._batch_size)
        return [float(score) for score in scores]
