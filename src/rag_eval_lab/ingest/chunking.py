import re
from dataclasses import dataclass
from typing import Literal

from rag_eval_lab.datasets.beir import Document
from rag_eval_lab.db.partitions import validate_index_name


@dataclass(frozen=True)
class ChunkingProfile:
    """How a document is split: at most `size` words per chunk.

    With `split="words"` the chunks are word windows sharing `overlap` words. With
    `split="sentences"` whole sentences are packed into each chunk and `overlap` must be 0.

    The name doubles as the index name and names the profile's table partition, so it must be
    lowercase letters, digits and hyphens (`ValueError` otherwise). `split` must be one of
    the two methods above.
    """

    name: str
    size: int
    overlap: int
    split: Literal["words", "sentences"] = "words"

    def __post_init__(self) -> None:
        validate_index_name(self.name)
        if self.split not in ("words", "sentences"):
            raise ValueError(
                f"invalid chunking profile {self.name!r}: split must be 'words' or 'sentences'"
            )

    def describe(self) -> str:
        """One-line description of the chunking method, for reports."""
        if self.split == "sentences":
            return f"whole sentences packed up to {self.size} words, no overlap"
        return f"{self.size}-word windows, {self.overlap}-word overlap"


@dataclass(frozen=True)
class Chunk:
    """A contiguous window of a document."""

    doc_id: str
    ordinal: int
    text: str


PROFILES: dict[str, ChunkingProfile] = {
    "fixed-256": ChunkingProfile("fixed-256", 256, 32),
    "fixed-128": ChunkingProfile("fixed-128", 128, 16),
    "sentence-128": ChunkingProfile("sentence-128", 128, 0, split="sentences"),
}

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
# Abbreviations that end in a period but do not end a sentence; matched at the end of a piece.
_ABBREVIATION_END = re.compile(
    r"(?:^|[\s(\[])(?:e\.g\.|i\.e\.|et al\.|vs\.|fig\.|figs\.|approx\.|cf\.)$", re.IGNORECASE
)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Locate the sentences of `text` as `[start, end)` character offsets.

    The offsets index `text` itself, are in order, never overlap and exclude the whitespace
    around each sentence, so `text[start:end]` is the sentence. A boundary is whitespace after
    `.`, `!` or `?` that is followed by an uppercase letter, a digit, a quote or an opening
    bracket. Pieces ending in a common abbreviation (`e.g.`, `i.e.`, `et al.`, `vs.`, `Fig.`,
    `approx.`, `cf.`) are joined with the next one. The heuristic is not a language model: it
    misses sentences that start in lowercase, splits after unlisted abbreviations or initials
    (`Dr. Smith`), and keeps `et al.` attached to the next sentence even when it really ended
    one. Whitespace-only input yields no sentences.
    """
    offset = len(text) - len(text.lstrip())
    body = text.strip()
    pieces: list[tuple[int, int]] = []
    piece_start = 0
    for boundary in _SENTENCE_BOUNDARY.finditer(body):
        pieces.append((piece_start, boundary.start()))
        piece_start = boundary.end()
    pieces.append((piece_start, len(body)))

    spans: list[tuple[int, int]] = []
    carry_start: int | None = None
    for start, end in pieces:
        if carry_start is not None:
            start = carry_start
        if _ABBREVIATION_END.search(body[start:end]):
            carry_start = start
        else:
            spans.append((offset + start, offset + end))
            carry_start = None
    if carry_start is not None:
        spans.append((offset + carry_start, offset + len(body)))
    return [(start, end) for start, end in spans if end > start]


def split_sentences(text: str) -> list[str]:
    """Split `text` into sentences with the heuristic of `sentence_spans`.

    Whitespace-only input yields no sentences.
    """
    return [text[start:end] for start, end in sentence_spans(text)]


def _pack_sentences(text: str, size: int) -> list[list[str]]:
    """Greedily pack whole sentences into word lists of at most `size` words.

    A sentence longer than `size` is cut into consecutive windows of `size` words without
    overlap; the shorter remainder stays open so the next sentence can still join it.
    """
    packed: list[list[str]] = []
    current: list[str] = []
    for sentence in split_sentences(text):
        words = sentence.split()
        if current and len(current) + len(words) > size:
            packed.append(current)
            current = []
        while len(words) > size:
            if current:
                packed.append(current)
                current = []
            packed.append(words[:size])
            words = words[size:]
        current = [*current, *words]
    if current:
        packed.append(current)
    return packed


def chunk_document(doc: Document, profile: ChunkingProfile) -> list[Chunk]:
    """Split a document into chunks of at most `profile.size` words.

    The sequence is `"{title}. "` followed by the text (no prefix when the title is
    blank), split on whitespace, so the title counts toward the size and appears only
    in the first chunk. With `split="words"`, windows hold `profile.size` words and
    advance by `size - overlap`. The last window is the first one that reaches the end of
    the sequence, so it is never a tail fully contained in the previous window. With
    `split="sentences"`, whole sentences are packed greedily into each chunk without
    overlap (see `split_sentences`), and a sentence longer than `size` falls back to
    word windows. At least one chunk is always returned: an empty document yields a
    single empty chunk and a title-only document yields the title.

    Raises:
        ValueError: if the profile does not satisfy `0 <= overlap < size`, or has
            `overlap != 0` with `split="sentences"`.
    """
    size, overlap = profile.size, profile.overlap
    if not 0 <= overlap < size:
        raise ValueError(f"invalid chunking profile {profile.name!r}: need 0 <= overlap < size")

    title = doc.title.strip()
    prefixed = f"{title}. {doc.text}" if title else doc.text
    if profile.split == "sentences":
        if overlap != 0:
            raise ValueError(
                f"invalid chunking profile {profile.name!r}: sentence chunks cannot overlap"
            )
        packed = _pack_sentences(prefixed, size) or [[]]
        return [Chunk(doc.id, i, " ".join(words)) for i, words in enumerate(packed)]
    words = prefixed.split()

    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    while True:
        window = words[start : start + size]
        chunks.append(Chunk(doc.id, len(chunks), " ".join(window)))
        if start + size >= len(words):
            break
        start += step
    return chunks
