from dataclasses import dataclass

from rag_eval_lab.datasets.beir import Document
from rag_eval_lab.db.partitions import validate_index_name


@dataclass(frozen=True)
class ChunkingProfile:
    """Fixed-size word windows: `size` words per chunk, `overlap` words shared.

    The name doubles as the index name and names the profile's table partition, so it must be
    lowercase letters, digits and hyphens (`ValueError` otherwise).
    """

    name: str
    size: int
    overlap: int

    def __post_init__(self) -> None:
        validate_index_name(self.name)


@dataclass(frozen=True)
class Chunk:
    """A contiguous window of a document."""

    doc_id: str
    ordinal: int
    text: str


PROFILES: dict[str, ChunkingProfile] = {"fixed-256": ChunkingProfile("fixed-256", 256, 32)}


def chunk_document(doc: Document, profile: ChunkingProfile) -> list[Chunk]:
    """Split a document into overlapping fixed-size word windows.

    The sequence is `"{title}. "` followed by the text (no prefix when the title is
    blank), split on whitespace, so the title counts toward the size and appears only
    in the first chunk. Windows hold `profile.size` words and advance by
    `size - overlap`. The last window is the first one that reaches the end of the
    sequence, so it is never a tail fully contained in the previous window. At least
    one chunk is always returned: an empty document yields a single empty chunk and a
    title-only document yields the title.

    Raises:
        ValueError: if the profile does not satisfy `0 <= overlap < size`.
    """
    size, overlap = profile.size, profile.overlap
    if not 0 <= overlap < size:
        raise ValueError(f"invalid chunking profile {profile.name!r}: need 0 <= overlap < size")

    title = doc.title.strip()
    prefixed = f"{title}. {doc.text}" if title else doc.text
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
