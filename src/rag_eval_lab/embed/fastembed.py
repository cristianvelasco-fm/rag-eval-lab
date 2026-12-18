from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

from fastembed import TextEmbedding


class FastEmbedder:
    """ONNX embedder backed by the `fastembed` library (CPU only, no API key).

    Uses `passage_embed` and `query_embed` so models such as bge get their query
    instruction prefix applied by the library.
    """

    def __init__(self, model: str, cache_dir: Path | None = None) -> None:
        self._model = TextEmbedding(
            model_name=model,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        self.name = f"{model}@fastembed-{version('fastembed')}"
        self.dim = int(self._model.embedding_size)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [[float(x) for x in vec] for vec in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        vec = next(iter(self._model.query_embed(text)))
        return [float(x) for x in vec]
