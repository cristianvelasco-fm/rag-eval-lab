import pytest

from rag_eval_lab.datasets.beir import Document
from rag_eval_lab.ingest.chunking import PROFILES, Chunk, ChunkingProfile, chunk_document

PROFILE = PROFILES["fixed-256"]


def _doc(n_words: int, title: str = "Title", doc_id: str = "d1") -> Document:
    return Document(id=doc_id, title=title, text=" ".join(f"w{i}" for i in range(n_words)))


def test_short_doc_single_chunk() -> None:
    chunks = chunk_document(Document(id="d1", title="Cells", text="one two three"), PROFILE)
    assert chunks == [Chunk(doc_id="d1", ordinal=0, text="Cells. one two three")]


def test_long_doc_windows_and_overlap() -> None:
    chunks = chunk_document(_doc(600), PROFILE)
    assert len(chunks) == 3
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-32:] == second[:32]


def test_empty_text_yields_title_chunk() -> None:
    chunks = chunk_document(Document(id="d1", title="Cells", text=""), PROFILE)
    assert chunks == [Chunk(doc_id="d1", ordinal=0, text="Cells.")]


def test_empty_title_has_no_prefix() -> None:
    chunks = chunk_document(Document(id="d1", title="", text="one two"), PROFILE)
    assert chunks[0].text == "one two"
    blank = chunk_document(Document(id="d1", title="   ", text="one two"), PROFILE)
    assert blank[0].text == "one two"


def test_empty_title_and_text_yields_single_empty_chunk() -> None:
    chunks = chunk_document(Document(id="d1", title="", text=""), PROFILE)
    assert chunks == [Chunk(doc_id="d1", ordinal=0, text="")]


def test_ordinals_contiguous() -> None:
    chunks = chunk_document(_doc(1000), PROFILE)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert {c.doc_id for c in chunks} == {"d1"}


def test_no_chunk_exceeds_size() -> None:
    for n in (0, 1, 255, 256, 257, 600, 1000):
        for chunk in chunk_document(_doc(n), PROFILE):
            assert len(chunk.text.split()) <= PROFILE.size


def test_exact_size_is_single_chunk() -> None:
    # Title counts toward the size: 1 title word + 255 text words = 256.
    assert len(chunk_document(_doc(255), PROFILE)) == 1
    # 256 words with no title: still one chunk, no tail inside the overlap.
    assert len(chunk_document(_doc(256, title=""), PROFILE)) == 1


def test_last_window_always_adds_new_words() -> None:
    chunks = chunk_document(_doc(257, title=""), PROFILE)
    assert len(chunks) == 2
    assert chunks[1].text.split()[-1] == "w256"


def test_title_counts_toward_size_and_only_in_first_chunk() -> None:
    chunks = chunk_document(_doc(256), PROFILE)  # 257 words in total
    assert len(chunks) == 2
    assert chunks[0].text.startswith("Title. ")
    assert "Title" not in chunks[1].text


@pytest.mark.parametrize(("size", "overlap"), [(10, 10), (10, 11), (10, -1), (0, 0)])
def test_invalid_profile_raises(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(_doc(5), ChunkingProfile("bad", size, overlap))
