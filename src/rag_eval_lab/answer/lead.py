from collections.abc import Sequence

from rag_eval_lab.answer.base import Answer, SourceDocument, build_answer, candidates


class LeadExtractor:
    """Baseline: the first sentences of the best document, then of the next one."""

    name = "lead"

    def extract(self, query: str, docs: Sequence[SourceDocument], max_sentences: int) -> Answer:
        chosen = []
        seen: set[str] = set()
        for candidate in candidates(docs):
            if candidate.key in seen:
                continue
            seen.add(candidate.key)
            chosen.append(candidate)
            if len(chosen) == max_sentences:
                break
        return build_answer(chosen)
