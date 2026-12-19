from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from rag_eval_lab.ingest.chunking import sentence_spans


@dataclass(frozen=True)
class SourceDocument:
    """A retrieved document: its id, its position in the ranking (0 is best) and its text."""

    doc_id: str
    rank: int
    text: str


@dataclass(frozen=True)
class Citation:
    """A quoted sentence: `text` is `document.text[start:end]` of the cited document."""

    n: int
    doc_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Answer:
    """The extracted sentences, each followed by its citation marker (`... [1] ... [2]`)."""

    text: str
    citations: list[Citation]


@dataclass(frozen=True)
class Candidate:
    """A sentence of a retrieved document, located by character offsets."""

    doc_id: str
    rank: int
    start: int
    end: int
    text: str

    @property
    def position(self) -> tuple[int, int]:
        """Presentation order: document rank, then position in the document."""
        return (self.rank, self.start)

    @property
    def key(self) -> str:
        """The sentence with case and whitespace folded, to spot repeats across documents."""
        return " ".join(self.text.lower().split())


class Extractor(Protocol):
    """Picks the sentences of the retrieved documents that answer a query."""

    name: str

    def extract(self, query: str, docs: Sequence[SourceDocument], max_sentences: int) -> Answer:
        """Return at most `max_sentences` distinct sentences, ordered by (rank, position)."""
        ...


def candidates(docs: Sequence[SourceDocument]) -> list[Candidate]:
    """Every sentence of `docs`, ordered by document rank and then position."""
    found = [
        Candidate(doc.doc_id, doc.rank, start, end, doc.text[start:end])
        for doc in docs
        for start, end in sentence_spans(doc.text)
    ]
    return sorted(found, key=lambda c: c.position)


def build_answer(chosen: Iterable[Candidate]) -> Answer:
    """Number the chosen sentences from 1 in presentation order and join them into a text."""
    ordered = sorted(chosen, key=lambda c: c.position)
    citations = [
        Citation(n, c.doc_id, c.start, c.end, c.text) for n, c in enumerate(ordered, start=1)
    ]
    return Answer(" ".join(f"{c.text} [{c.n}]" for c in citations), citations)
