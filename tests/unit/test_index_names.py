import pytest

from rag_eval_lab.db.partitions import MAX_INDEX_NAME_LENGTH, partition_name, validate_index_name
from rag_eval_lab.ingest.chunking import ChunkingProfile


@pytest.mark.parametrize(
    ("index_name", "expected"),
    [
        ("fixed-256", "chunks_fixed_256"),
        ("semantic", "chunks_semantic"),
        ("a-b-c-1", "chunks_a_b_c_1"),
        ("9lives", "chunks_9lives"),
    ],
)
def test_partition_name_is_derived_from_index_name(index_name: str, expected: str) -> None:
    assert partition_name(index_name) == expected


@pytest.mark.parametrize(
    "index_name",
    [
        "",
        "-leading",
        "Upper",
        "under_score",
        "has space",
        "quote'",
        'dq"',
        "semi;colon",
        "x" * (MAX_INDEX_NAME_LENGTH + 1),
    ],
)
def test_invalid_index_names_are_rejected(index_name: str) -> None:
    with pytest.raises(ValueError, match="invalid index name"):
        validate_index_name(index_name)
    with pytest.raises(ValueError, match="invalid index name"):
        partition_name(index_name)


def test_longest_valid_name_fits_an_identifier() -> None:
    assert len(partition_name("x" * MAX_INDEX_NAME_LENGTH)) == 63


def test_partition_names_are_unique_per_index_name() -> None:
    # Underscores are not valid in index names, so "-" -> "_" can never collide.
    assert partition_name("a-b") != partition_name("ab")


def test_profile_name_is_validated_on_construction() -> None:
    assert ChunkingProfile("fixed-512", 512, 64).name == "fixed-512"
    with pytest.raises(ValueError, match="invalid index name"):
        ChunkingProfile("Fixed_512", 512, 64)
