"""Score extracted sentences against the evidence sentences annotated in SciFact.

An extracted sentence hits an evidence sentence of the same document when their character
intervals overlap by at least `OVERLAP` of the shorter one. The evidence unit is the pair
`(doc_id, sentence index)`; the intervals of the annotated sentences come from
`rag_eval_lab.datasets.scifact_rationales`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rag_eval_lab.answer.base import Answer, Citation

# Share of the shorter interval that must overlap for a citation to hit a sentence.
OVERLAP = 0.5


@dataclass(frozen=True)
class AnswerScores:
    """Scores of one answer; each is between 0 and 1."""

    precision: float
    recall: float
    f1: float
    evidence_hit: float


_ZERO = AnswerScores(0.0, 0.0, 0.0, 0.0)


def hits(citation: Citation, spans: Sequence[tuple[int, int]]) -> set[int]:
    """Indices of the sentences of `spans` that `citation` overlaps enough to hit.

    The overlap must be at least `OVERLAP` times the length of the shorter of the citation
    and the sentence, and never empty.
    """
    cited = citation.end - citation.start
    found: set[int] = set()
    for index, (start, end) in enumerate(spans):
        overlap = min(citation.end, end) - max(citation.start, start)
        if overlap > 0 and overlap >= OVERLAP * min(cited, end - start):
            found.add(index)
    return found


def score_answer(
    answer: Answer,
    evidence: set[tuple[str, int]],
    spans: Mapping[str, Sequence[tuple[int, int]]],
) -> AnswerScores:
    """Precision, recall, F1 and evidence hit of `answer` against `evidence`.

    A citation counts as correct for the precision when it hits any evidence sentence, and
    every evidence sentence it hits counts for the recall. An answer without citations, or a
    query without evidence, scores zero.
    """
    if not answer.citations or not evidence:
        return _ZERO
    correct = 0
    found: set[tuple[str, int]] = set()
    for citation in answer.citations:
        matched = {
            (citation.doc_id, index) for index in hits(citation, spans.get(citation.doc_id, ()))
        } & evidence
        correct += bool(matched)
        found |= matched
    precision = correct / len(answer.citations)
    recall = len(found) / len(evidence)
    f1 = 2 * precision * recall / (precision + recall) if found else 0.0
    return AnswerScores(precision, recall, f1, 1.0 if found else 0.0)


def citation_valid(answer: Answer, retrieved: Sequence[str], texts: Mapping[str, str]) -> bool:
    """Whether every citation points into a retrieved document and quotes it exactly.

    A citation is valid when its document was retrieved, its interval lies inside the
    document text and is not empty, and the interval spells out the quoted sentence.
    """
    for citation in answer.citations:
        text = texts.get(citation.doc_id)
        if citation.doc_id not in retrieved or text is None:
            return False
        if not 0 <= citation.start < citation.end <= len(text):
            return False
        if text[citation.start : citation.end] != citation.text:
            return False
    return True
