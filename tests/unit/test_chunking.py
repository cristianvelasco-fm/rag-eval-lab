import hashlib
import json
from itertools import pairwise

import pytest

from rag_eval_lab.datasets.beir import Document
from rag_eval_lab.ingest.chunking import (
    PROFILES,
    Chunk,
    ChunkingProfile,
    chunk_document,
    sentence_spans,
    split_sentences,
)
from rag_eval_lab.ingest.service import content_hash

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


FIXED_128 = PROFILES["fixed-128"]
SENTENCE_128 = PROFILES["sentence-128"]


def _sentence(n_words: int, tag: str) -> str:
    return " ".join(f"{tag}{i}" for i in range(n_words)).capitalize() + "."


def test_fixed_256_output_is_unchanged() -> None:
    doc = Document(id="d1", title="Cells", text=" ".join(f"w{i}" for i in range(300)))
    chunks = chunk_document(doc, PROFILE)
    assert [len(c.text.split()) for c in chunks] == [256, 77]
    assert chunks[0].text.startswith("Cells. w0 w1 w2 ")
    assert chunks[0].text.endswith(" w253 w254")
    assert chunks[1].text.startswith("w223 w224 ")
    assert chunks[1].text.endswith(" w298 w299")


def test_fixed_128_windows_and_overlap() -> None:
    assert (FIXED_128.size, FIXED_128.overlap, FIXED_128.split) == (128, 16, "words")
    chunks = chunk_document(_doc(300), FIXED_128)
    assert [len(c.text.split()) for c in chunks] == [128, 128, 77]
    assert chunks[0].text.split()[-16:] == chunks[1].text.split()[:16]


def test_sentence_profile_definition() -> None:
    assert (SENTENCE_128.size, SENTENCE_128.overlap, SENTENCE_128.split) == (128, 0, "sentences")


def test_sentences_pack_whole_sentences_without_overlap() -> None:
    text = " ".join([_sentence(60, "a"), _sentence(60, "b"), _sentence(60, "c")])
    chunks = chunk_document(Document(id="d1", title="", text=text), SENTENCE_128)
    assert [len(c.text.split()) for c in chunks] == [120, 60]
    assert chunks[0].text.endswith("b59.")
    assert chunks[1].text.startswith("C0 ")


def test_sentences_short_doc_single_chunk_with_title() -> None:
    doc = Document(id="d1", title="Cells", text="First one. Second one! Third? Yes.")
    assert chunk_document(doc, SENTENCE_128) == [
        Chunk("d1", 0, "Cells. First one. Second one! Third? Yes.")
    ]


def test_sentence_split_ignores_lowercase_and_abbreviations() -> None:
    text = (
        "We tested drugs, e.g. Aspirin, in mice. Results by Smith et al. Show a gain "
        "vs. Controls (see Fig. 2). Dose was approx. 5 mg. Next 3 trials followed."
    )
    assert split_sentences(text) == [
        "We tested drugs, e.g. Aspirin, in mice.",
        "Results by Smith et al. Show a gain vs. Controls (see Fig. 2).",
        "Dose was approx. 5 mg.",
        "Next 3 trials followed.",
    ]


def test_sentence_split_boundary_characters() -> None:
    assert split_sentences('One. "Two" ends. (Three) 4 five.') == [
        "One.",
        '"Two" ends.',
        "(Three) 4 five.",
    ]
    assert split_sentences("  \n ") == []


def test_long_sentence_falls_back_to_word_windows() -> None:
    long_sentence = _sentence(300, "x")
    text = f"{_sentence(10, 'a')} {long_sentence} {_sentence(20, 'b')}"
    chunks = chunk_document(Document(id="d1", title="", text=text), SENTENCE_128)
    assert [len(c.text.split()) for c in chunks] == [10, 128, 128, 64]
    assert chunks[1].text.startswith("X0 ")
    assert chunks[2].text.startswith("x128 ")
    assert chunks[3].text.startswith("x256 ")
    assert chunks[3].text.endswith("b19.")


@pytest.mark.parametrize("profile", [FIXED_128, SENTENCE_128])
def test_new_profiles_keep_invariants(profile: ChunkingProfile) -> None:
    for n in (0, 1, 127, 128, 129, 300, 900):
        text = " ".join(_sentence(7, f"s{i}_") for i in range(n // 7)) + " tail words"
        doc = Document(id="d1", title="Title", text=text if n else "")
        chunks = chunk_document(doc, profile)
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))
        assert all(len(c.text.split()) <= profile.size for c in chunks)
        assert chunks[0].text.startswith("Title.")
        assert all("Title" not in c.text for c in chunks[1:])


def test_sentence_chunk_edge_cases() -> None:
    empty = Document(id="d1", title="", text="")
    assert chunk_document(empty, SENTENCE_128) == [Chunk("d1", 0, "")]
    title_only = Document(id="d1", title="Cells", text="")
    assert chunk_document(title_only, SENTENCE_128) == [Chunk("d1", 0, "Cells.")]


def test_unknown_split_raises() -> None:
    with pytest.raises(ValueError, match="split"):
        ChunkingProfile("bad", 10, 0, split="paragraphs")  # type: ignore[arg-type]


def test_sentence_profile_with_overlap_raises() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(_doc(5), ChunkingProfile("bad", 10, 2, split="sentences"))


def test_content_hash_of_word_profiles_ignores_split() -> None:
    doc = Document(id="d1", title="Cells", text="one two")
    payload = {
        "title": "Cells",
        "text": "one two",
        "profile": {"name": "fixed-256", "size": 256, "overlap": 32},
        "embedder": "hash-384",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert content_hash(doc, PROFILE, "hash-384") == expected
    assert content_hash(doc, SENTENCE_128, "hash-384") != content_hash(
        doc, ChunkingProfile("sentence-128", 128, 0), "hash-384"
    )


@pytest.mark.parametrize(
    "text",
    [
        "One. Two! Three? Four.",
        "Smith et al. Reported a result. It held. See Fig. 2 for details. The end.",
        "Double  spaces.  Between   sentences.   Here.",
        "  Leading and trailing whitespace. Around the text.  \n",
        "\u03b1-synuclein aggregates in neurons. Études show it. Café s\u2019 data (n=3) agree.",
        "Compare e.g.  the first,  i.e.  the second. Then stop.",
        "No terminal punctuation",
        'One. "Two" ends. (Three) 4 five.',
    ],
)
def test_sentence_spans_match_split_sentences(text: str) -> None:
    spans = sentence_spans(text)
    assert [text[start:end] for start, end in spans] == split_sentences(text)
    assert all(0 <= start < end <= len(text) for start, end in spans)
    assert all(a[1] <= b[0] for a, b in pairwise(spans))


def test_sentence_spans_empty() -> None:
    assert sentence_spans("") == []
    assert sentence_spans("  \n ") == []
