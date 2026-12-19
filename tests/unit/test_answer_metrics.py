import pytest

from rag_eval_lab.answer import Answer, Citation
from rag_eval_lab.evaluation.answers import (
    OVERLAP,
    AnswerScores,
    citation_valid,
    hits,
    score_answer,
)


def _citation(n: int, doc_id: str, start: int, end: int, text: str = "") -> Citation:
    return Citation(n, doc_id, start, end, text)


def _answer(*citations: Citation) -> Answer:
    return Answer(" ".join(f"{c.text} [{c.n}]" for c in citations), list(citations))


def test_overlap_threshold_boundary() -> None:
    assert OVERLAP == 0.5
    sentence = [(0, 100)]
    # The citation is the shorter interval: 50 of its 100 characters fall in the sentence.
    assert hits(_citation(1, "d", 50, 150), sentence) == {0}
    assert hits(_citation(1, "d", 51, 151), sentence) == set()
    # The sentence is the shorter interval: 50 of its 100 characters fall in the citation.
    assert hits(_citation(1, "d", 0, 500), [(450, 550)]) == {0}
    assert hits(_citation(1, "d", 0, 499), [(450, 550)]) == set()


def test_hits_ignores_touching_and_empty_intervals() -> None:
    assert hits(_citation(1, "d", 10, 20), [(20, 30), (0, 10), (15, 15)]) == set()


def test_hits_can_match_several_sentences() -> None:
    spans = [(0, 10), (10, 20), (20, 30)]
    assert hits(_citation(1, "d", 0, 30), spans) == {0, 1, 2}


def test_score_perfect_and_zero() -> None:
    spans = {"d1": [(0, 10), (11, 20)], "d2": [(0, 10)]}
    evidence = {("d1", 0), ("d2", 0)}
    perfect = _answer(_citation(1, "d1", 0, 10), _citation(2, "d2", 0, 10))
    assert score_answer(perfect, evidence, spans) == AnswerScores(1.0, 1.0, 1.0, 1.0)
    miss = _answer(_citation(1, "d1", 11, 20))
    assert score_answer(miss, evidence, spans) == AnswerScores(0.0, 0.0, 0.0, 0.0)


def test_score_partial_precision_and_recall() -> None:
    spans = {"d1": [(0, 10), (11, 20), (21, 30)]}
    evidence = {("d1", 0), ("d1", 1)}
    answer = _answer(_citation(1, "d1", 0, 10), _citation(2, "d1", 21, 30))
    scores = score_answer(answer, evidence, spans)
    assert scores.precision == 0.5
    assert scores.recall == 0.5
    assert scores.f1 == pytest.approx(0.5)
    assert scores.evidence_hit == 1.0


def test_score_requires_the_same_document() -> None:
    spans = {"d1": [(0, 10)], "d2": [(0, 10)]}
    answer = _answer(_citation(1, "d2", 0, 10))
    assert score_answer(answer, {("d1", 0)}, spans).evidence_hit == 0.0


def test_one_citation_over_several_evidence_sentences() -> None:
    spans = {"d1": [(0, 10), (11, 20)]}
    answer = _answer(_citation(1, "d1", 0, 20))
    scores = score_answer(answer, {("d1", 0), ("d1", 1)}, spans)
    assert scores.precision == 1.0
    assert scores.recall == 1.0


def test_recall_capped_when_more_evidence_than_sentences() -> None:
    spans = {"d1": [(10 * i, 10 * i + 9) for i in range(5)]}
    evidence = {("d1", i) for i in range(4)}
    answer = _answer(*(_citation(n + 1, "d1", 10 * n, 10 * n + 9) for n in range(3)))
    scores = score_answer(answer, evidence, spans)
    assert scores.recall == 0.75
    assert scores.precision == 1.0
    assert scores.f1 == pytest.approx(2 * 0.75 / 1.75)


def test_empty_answer_scores_zero_without_error() -> None:
    zero = AnswerScores(0.0, 0.0, 0.0, 0.0)
    assert score_answer(Answer("", []), {("d1", 0)}, {"d1": [(0, 10)]}) == zero
    answer = _answer(_citation(1, "d1", 0, 10))
    assert score_answer(answer, set(), {"d1": [(0, 10)]}) == zero
    assert score_answer(answer, {("d1", 0)}, {}) == zero


def test_citation_valid_detects_foreign_doc_and_bad_offsets() -> None:
    texts = {"d1": "Alpha beta. Gamma delta.", "d2": "Other text."}
    good = _answer(_citation(1, "d1", 12, 24, "Gamma delta."))
    assert citation_valid(good, ["d1", "d2"], texts)
    assert citation_valid(Answer("", []), ["d1"], texts)
    # A document that was not retrieved.
    assert not citation_valid(good, ["d2"], texts)
    # Offsets beyond the text, empty or negative.
    assert not citation_valid(_answer(_citation(1, "d1", 12, 99, "Gamma delta.")), ["d1"], texts)
    assert not citation_valid(_answer(_citation(1, "d1", 5, 5, "")), ["d1"], texts)
    assert not citation_valid(_answer(_citation(1, "d1", -1, 5, "Alpha")), ["d1"], texts)
    # The quoted text does not match the slice.
    assert not citation_valid(_answer(_citation(1, "d1", 0, 11, "Something")), ["d1"], texts)
    # Retrieved but absent from the texts.
    assert not citation_valid(good, ["d1"], {})
