import math
import os
import time
from pathlib import Path

import pytest

from rag_eval_lab.embed import Embedder, FastEmbedder, HashEmbedder


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hash_embedder_deterministic_and_normalized() -> None:
    embedder = HashEmbedder()
    first = embedder.embed_query("Gene expression in mouse liver")
    second = embedder.embed_query("Gene expression in mouse liver")
    assert first == second
    assert len(first) == embedder.dim == 384
    assert math.isclose(math.sqrt(_dot(first, first)), 1.0, rel_tol=1e-9)
    assert embedder.name == "hash-384"


def test_hash_embedder_similar_texts_closer() -> None:
    embedder = HashEmbedder()
    query = embedder.embed_query("protein folding in cells")
    near = embedder.embed_passages(["protein folding happens in cells"])[0]
    far = embedder.embed_passages(["stock market quarterly earnings report"])[0]
    assert _dot(query, near) > _dot(query, far)


def test_hash_embedder_empty_text_is_zero_vector() -> None:
    embedder = HashEmbedder(dim=16)
    for text in ["", "   ", "?!., --"]:
        vector = embedder.embed_query(text)
        assert vector == [0.0] * 16
        assert not any(math.isnan(x) for x in vector)


def test_hash_embedder_is_case_insensitive_and_batches() -> None:
    embedder = HashEmbedder(dim=64)
    batch = embedder.embed_passages(["Hello, World", "hello world"])
    assert batch[0] == batch[1]
    assert embedder.embed_passages([]) == []


def test_embedders_satisfy_protocol() -> None:
    e: Embedder = HashEmbedder()
    assert e.dim == 384


def test_fastembed_module_does_not_shadow_library() -> None:
    import fastembed

    from rag_eval_lab.embed import fastembed as wrapper

    assert fastembed.__name__ == "fastembed"
    assert hasattr(fastembed, "TextEmbedding")
    assert wrapper.FastEmbedder is FastEmbedder


@pytest.mark.slow
def test_fastembed_dim_and_name() -> None:
    cache = os.environ.get("FASTEMBED_CACHE_PATH")
    model = "BAAI/bge-small-en-v1.5"
    started = time.perf_counter()
    embedder = FastEmbedder(model, cache_dir=Path(cache) if cache else None)
    passages = embedder.embed_passages(["Mitochondria produce ATP.", "Stocks fell today."])
    query = embedder.embed_query("What produces ATP?")
    elapsed = time.perf_counter() - started
    print(f"fastembed: dim={len(query)} name={embedder.name} t={elapsed:.2f}s")
    assert embedder.dim == 384
    assert len(query) == 384
    assert [len(v) for v in passages] == [384, 384]
    assert model in embedder.name
    assert "@fastembed-" in embedder.name
    assert embedder.embed_passages([]) == []
    assert _dot(query, passages[0]) > _dot(query, passages[1])
