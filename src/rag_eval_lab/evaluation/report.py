"""Render evaluation reports as Markdown and as a regression baseline."""

from collections.abc import Sequence

from rag_eval_lab.evaluation.answers import OVERLAP
from rag_eval_lab.evaluation.runner import (
    ABLATION_STRATEGY,
    ANSWER_K_DOCS,
    ANSWER_MAX_SENTENCES,
    ANSWER_STRATEGY,
    ROWS,
    AnswerReport,
    Report,
    RowResult,
)
from rag_eval_lab.evaluation.significance import ALPHA, N_PERMUTATIONS, compare
from rag_eval_lab.ingest import PROFILES

TOLERANCE = 0.01


def _chunking(index_name: str) -> str:
    profile = PROFILES.get(index_name)
    return profile.describe() if profile else "unknown profile"


def _reranker_note(report: Report) -> str:
    if report.reranker is None:
        return ""
    depth = report.rerank_depth or 100
    scope = (
        "the top 100 hybrid linear documents"
        if depth >= 100
        else f"the top {depth} of the 100 hybrid linear documents"
    )
    return (
        f" The reranked row rescores {scope} with the cross-encoder `{report.reranker}`, using "
        "each document's best chunk; it reorders the same 100 documents, so its Recall@100 "
        "equals the hybrid linear row. Latency is not part of this page."
    )


def _ablation_section(report: Report, ablation: Sequence[Report]) -> list[str]:
    """Table of the ablation strategy on the main index and on every ablation index."""
    entries = [(report.index_name, row) for row in report.rows if row.strategy == ABLATION_STRATEGY]
    entries += [(r.index_name, row) for r in ablation for row in r.rows]
    label = entries[0][1].label if entries else ABLATION_STRATEGY
    lines = [
        "## Chunking ablation",
        "",
        f"{label}, the best strategy above, on each chunking profile. Same corpus, queries and "
        "embedding model; only the chunk boundaries change.",
        "",
        "| Index | Chunking | nDCG@10 | MRR@10 | Recall@100 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for index_name, row in entries:
        lines.append(_ablation_row(index_name, row))
    lines.append("")
    return lines


def _ablation_row(index_name: str, row: RowResult) -> str:
    return (
        f"| `{index_name}` | {_chunking(index_name)} | {row.ndcg_at_10:.3f} "
        f"| {row.mrr_at_10:.3f} | {row.recall_at_100:.3f} |"
    )


def _answers_section(report: Report, answers: AnswerReport) -> list[str]:
    """Table of the answer evidence scores and the notes needed to read them."""
    label = next((name for name, strategy in ROWS if strategy == ANSWER_STRATEGY), ANSWER_STRATEGY)
    lines = [
        "## Answer evidence",
        "",
        f"Extractive answers of at most {ANSWER_MAX_SENTENCES} sentences from the top "
        f"{ANSWER_K_DOCS} documents of {label}, scored against the evidence sentences that "
        f"SciFact annotates. Only the {answers.n_queries} of {report.n_queries} queries that "
        "have evidence are scored. An extracted sentence hits an evidence sentence of the same "
        f"document when they overlap by at least {OVERLAP:.0%} of the shorter of the two. "
        "Precision is the share of extracted sentences that hit evidence, recall the share of "
        "evidence sentences hit, and evidence hit the share of queries with at least one hit. "
        "Citation validity is the share of answers whose citations all point into a retrieved "
        "document and quote it exactly; it must be 1.000.",
        "",
        "| Extractor | Precision | Recall | F1 | Evidence hit | Citation validity |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in answers.rows:
        lines.append(
            f"| `{row.extractor}` | {row.precision:.3f} | {row.recall:.3f} | {row.f1:.3f} "
            f"| {row.evidence_hit:.3f} | {row.citation_validity:.3f} |"
        )
    lines += [
        "",
        f"Retrieval ceiling: {answers.retrieval_ceiling:.3f} of the {answers.n_queries} queries "
        f"have an evidence sentence in a document of the top {ANSWER_K_DOCS}, so no extractor "
        f"can reach a higher evidence hit. Answers are capped at {ANSWER_MAX_SENTENCES} "
        "sentences, so recall cannot reach 1 when a query has more evidence sentences.",
        "",
    ]
    return lines


def _significance_section(report: Report, ablation: Sequence[Report]) -> list[str]:
    """Table of paired significance tests between neighbouring rows and chunking profiles."""
    comparisons = compare(report, ablation)
    if not comparisons:
        return []
    scores = f"the {report.n_queries} per-query nDCG@10 scores"
    if report.answers is not None:
        scores += (
            f" (the answer comparison uses the {report.answers.n_queries} per-query F1 scores)"
        )
    lines = [
        "## Significance",
        "",
        f"Paired sign-flip randomisation test over {scores}, {N_PERMUTATIONS:,} permutations, "
        f"fixed seed; p (Holm) is adjusted across the {len(comparisons)} comparisons shown. "
        "Δ is the second minus the first, in nDCG@10 (F1 for the answer comparison); a "
        f"difference is called significant when p (Holm) < {ALPHA}, a convention, not a finding.",
        "",
        "| Comparison | Δ | p | p (Holm) |",
        "| --- | --- | --- | --- |",
    ]
    for c in comparisons:
        lines.append(f"| {c.label} | {c.delta:+.3f} | {c.p_value:.4f} | {c.p_holm:.4f} |")
    lines.append("")
    return lines


def render_markdown(report: Report, ablation: Sequence[Report] = ()) -> str:
    """Render `report` as the results page (`docs/results.md`).

    `ablation` holds one single-row report per extra chunking profile; when it is not
    empty the page gets a "Chunking ablation" section. A "Significance" section follows
    when the rows carry per-query scores. When `report.answers` is set the page also gets an
    "Answer evidence" section.
    """
    lines = [
        "<!-- Generated by `make eval`. Do not edit by hand. -->",
        "",
        "# Retrieval results",
        "",
        f"Dataset `{report.dataset}` ({report.n_queries} queries), index `{report.index_name}` "
        f"({_chunking(report.index_name)}), embedding model `{report.embedder}`, "
        f"pg_search {report.pg_search_version}. Each method retrieves the top 100 chunks; a "
        "document's score is the maximum over its chunks. Hybrid RRF uses k=60; hybrid linear "
        "uses min-max normalisation with weight 0.5 on the dense score." + _reranker_note(report),
        "",
        "| Strategy | nDCG@10 | MRR@10 | Recall@100 |",
        "| --- | --- | --- | --- |",
    ]
    for row in report.rows:
        lines.append(
            f"| {row.label} | {row.ndcg_at_10:.3f} | {row.mrr_at_10:.3f} "
            f"| {row.recall_at_100:.3f} |"
        )
    lines.append("")
    if ablation:
        lines += _ablation_section(report, ablation)
    if report.answers is not None:
        lines += _answers_section(report, report.answers)
    lines += _significance_section(report, ablation)
    commit = report.git_commit or "unknown"
    lines += [
        "## Reproduce",
        "",
        "```bash",
        "make index && make eval",
        "```",
        "",
        f"Commit `{commit}`, generated {report.timestamp}.",
        "",
        "## Attribution",
        "",
        "SciFact (Wadden et al., 2020) is distributed via BEIR (Thakur et al., 2021) and "
        "licensed CC BY-NC 2.0. This repository does not redistribute the dataset or its "
        "embeddings; `make index` downloads it and verifies its checksum.",
        "",
    ]
    return "\n".join(lines)


def baseline_from_report(report: Report, ablation: Sequence[Report] = ()) -> dict[str, object]:
    """Build the baseline document read by `check_regression` and its ablation variant.

    `rows` holds nDCG@10 per strategy on the main index; `ablation` holds the ablation
    strategy's nDCG@10 per extra index; `answer` holds the F1 of each extractor (empty when
    the answers were not evaluated).
    """
    return {
        "dataset": report.dataset,
        "index": report.index_name,
        "embedder": report.embedder,
        "reranker": report.reranker,
        "metric": "ndcg@10",
        "tolerance": TOLERANCE,
        "rows": {row.strategy: round(row.ndcg_at_10, 4) for row in report.rows},
        "ablation": {
            r.index_name: round(row.ndcg_at_10, 4)
            for r in ablation
            for row in r.rows
            if row.strategy == ABLATION_STRATEGY
        },
        "answer": (
            {row.extractor: round(row.f1, 4) for row in report.answers.rows}
            if report.answers is not None
            else {}
        ),
    }
