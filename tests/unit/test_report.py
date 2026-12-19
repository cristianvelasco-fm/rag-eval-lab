import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from rag_eval_lab.embed import make_embedder
from rag_eval_lab.evaluation import __main__ as cli
from rag_eval_lab.evaluation import runner
from rag_eval_lab.evaluation.report import baseline_from_report, render_markdown
from rag_eval_lab.evaluation.runner import (
    ABLATION_INDEXES,
    ABLATION_STRATEGY,
    ROWS,
    AnswerReport,
    AnswerRow,
    LatencyStats,
    Report,
    RowResult,
    check_ablation_regression,
    check_answer_regression,
    check_regression,
)
from rag_eval_lab.settings import Settings, get_settings


def _report(ndcg: float = 0.6, git_commit: str | None = "abc1234") -> Report:
    rows = [RowResult(label, strategy, ndcg, 0.5, 0.9) for label, strategy in ROWS]
    return Report(
        dataset="scifact",
        index_name="fixed-256",
        rows=rows,
        n_queries=300,
        embedder="hash-384",
        pg_search_version="0.28.2",
        git_commit=git_commit,
        timestamp="2026-01-02T03:04:05Z",
        duration_s=1.5,
    )


def _ablation(ndcg: float = 0.6) -> list[Report]:
    """One single-row report per ablation index, as the CLI builds them."""
    label = next(label for label, strategy in ROWS if strategy == ABLATION_STRATEGY)
    return [
        replace(
            _report(), index_name=name, rows=[RowResult(label, ABLATION_STRATEGY, ndcg, 0.5, 0.9)]
        )
        for name in ABLATION_INDEXES
    ]


def _answers(f1: float = 0.6) -> AnswerReport:
    rows = [AnswerRow(name, 0.7, 0.5, f1, 0.8, 1.0) for name in ("similarity", "lead")]
    return AnswerReport(rows, n_queries=188, retrieval_ceiling=0.9)


def _baseline(value: float) -> dict[str, float]:
    return {strategy: value for _, strategy in ROWS}


def test_check_regression_flags_drop() -> None:
    report = _report(0.6)
    baseline = _baseline(0.6)
    baseline["bm25"] = 0.62
    messages = check_regression(report, baseline)
    assert len(messages) == 1
    assert messages[0].startswith("bm25:")
    assert "0.600" in messages[0]
    assert "0.620" in messages[0]


def test_check_regression_within_tolerance_ok() -> None:
    assert check_regression(_report(0.6), _baseline(0.609)) == []
    assert check_regression(_report(0.6), _baseline(0.5)) == []


def test_missing_baseline_row_fails() -> None:
    baseline = _baseline(0.6)
    del baseline["dense"]
    messages = check_regression(_report(0.6), baseline)
    assert len(messages) == 1
    assert "dense" in messages[0]


def test_render_markdown_has_rows_and_attribution() -> None:
    rows = [
        RowResult(label, strategy, 0.5 + i / 1000, 0.25, 0.8751)
        for i, (label, strategy) in enumerate(ROWS)
    ]
    markdown = render_markdown(replace(_report(), rows=rows))
    assert markdown.startswith("<!--")
    assert "make eval" in markdown.splitlines()[0]
    assert "| Strategy | nDCG@10 | MRR@10 | Recall@100 |" in markdown
    positions = [markdown.index(f"| {label} |") for label, _ in ROWS]
    assert positions == sorted(positions)
    assert "| BM25 (pg_search) | 0.500 | 0.250 | 0.875 |" in markdown
    assert "| Hybrid linear α=0.5 | 0.504 | 0.250 | 0.875 |" in markdown  # noqa: RUF001
    assert "CC BY-NC 2.0" in markdown
    assert "make index && make eval" in markdown
    assert "abc1234" in markdown
    assert "2026-01-02T03:04:05Z" in markdown


def test_render_markdown_names_the_reranker_but_not_its_latency() -> None:
    plain = render_markdown(_report())
    assert "cross-encoder" not in plain
    markdown = render_markdown(
        replace(
            _report(),
            reranker="ms-marco@fastembed-0.10.0",
            rerank_latency=LatencyStats(12.3, 11.0, 20.0, 300),
        )
    )
    assert "cross-encoder `ms-marco@fastembed-0.10.0`" in markdown
    assert "12.3" not in markdown
    assert baseline_from_report(replace(_report(), reranker="r"))["reranker"] == "r"


def test_render_markdown_describes_main_chunking_without_ablation() -> None:
    markdown = render_markdown(_report())
    assert "index `fixed-256` (256-word windows, 32-word overlap)" in markdown
    assert "fixed-size word chunks" not in markdown
    assert "Chunking ablation" not in markdown


def test_render_markdown_has_ablation_section() -> None:
    ablation = _ablation(0.6)
    ablation[0] = replace(ablation[0], rows=[replace(ablation[0].rows[0], ndcg_at_10=0.5123)])
    markdown = render_markdown(replace(_report(0.7)), ablation)
    assert "## Chunking ablation" in markdown
    assert "| Index | Chunking | nDCG@10 | MRR@10 | Recall@100 |" in markdown
    rows = [
        "| `fixed-256` | 256-word windows, 32-word overlap | 0.700 | 0.500 | 0.900 |",
        "| `fixed-128` | 128-word windows, 16-word overlap | 0.512 | 0.500 | 0.900 |",
        "| `sentence-128` | whole sentences packed up to 128 words, no overlap "
        "| 0.600 | 0.500 | 0.900 |",
    ]
    positions = [markdown.index(row) for row in rows]
    assert positions == sorted(positions)
    assert markdown.index("| Strategy |") < markdown.index("## Chunking ablation")
    assert markdown.index("## Chunking ablation") < markdown.index("## Reproduce")


def test_render_markdown_without_commit() -> None:
    assert "Commit `unknown`" in render_markdown(_report(git_commit=None))


def test_baseline_from_report_rounds_and_keys_by_strategy() -> None:
    baseline = baseline_from_report(_report(0.66666666))
    assert baseline == {
        "dataset": "scifact",
        "index": "fixed-256",
        "embedder": "hash-384",
        "reranker": None,
        "metric": "ndcg@10",
        "tolerance": 0.01,
        "rows": {strategy: 0.6667 for _, strategy in ROWS},
        "ablation": {},
        "answer": {},
    }


def test_baseline_from_report_records_ablation_per_index() -> None:
    baseline = baseline_from_report(_report(), _ablation(0.66666666))
    assert baseline["ablation"] == {name: 0.6667 for name in ABLATION_INDEXES}
    assert json.loads(json.dumps(baseline)) == baseline


def test_render_markdown_has_answer_evidence_section() -> None:
    answers = AnswerReport(
        [
            AnswerRow("similarity", 0.5, 0.25, 0.3333, 0.75, 1.0),
            AnswerRow("lead", 0.125, 0.0625, 0.0833, 0.1875, 1.0),
        ],
        n_queries=188,
        retrieval_ceiling=0.8564,
    )
    markdown = render_markdown(replace(_report(), answers=answers), _ablation())
    assert "## Answer evidence" in markdown
    assert "| Extractor | Precision | Recall | F1 | Evidence hit | Citation validity |" in markdown
    assert "| `similarity` | 0.500 | 0.250 | 0.333 | 0.750 | 1.000 |" in markdown
    assert "| `lead` | 0.125 | 0.062 | 0.083 | 0.188 | 1.000 |" in markdown
    assert "Retrieval ceiling: 0.856 of the 188 queries" in markdown
    assert "188 of 300 queries" in markdown
    assert "at most 3 sentences" in markdown
    assert "50% of the shorter" in markdown
    assert markdown.index("## Chunking ablation") < markdown.index("## Answer evidence")
    assert markdown.index("## Answer evidence") < markdown.index("## Reproduce")
    assert "## Answer evidence" not in render_markdown(_report())


def test_baseline_round_trips_the_answer_f1() -> None:
    baseline = baseline_from_report(replace(_report(), answers=_answers(0.66666666)))
    assert baseline["answer"] == {"similarity": 0.6667, "lead": 0.6667}
    assert json.loads(json.dumps(baseline)) == baseline


def test_check_answer_regression_flags_drop_and_missing_entries() -> None:
    answers = _answers(0.6)
    assert check_answer_regression(answers, {"similarity": 0.6, "lead": 0.6}) == []
    assert check_answer_regression(answers, {"similarity": 0.609, "lead": 0.5}) == []
    drop = check_answer_regression(answers, {"similarity": 0.62, "lead": 0.6})
    assert len(drop) == 1
    assert drop[0].startswith("answer similarity:")
    assert "0.600" in drop[0]
    assert "0.620" in drop[0]
    assert check_answer_regression(answers, {"lead": 0.6}) == [
        "answer similarity: missing from baseline"
    ]
    assert len(check_answer_regression(answers, {})) == 2


def test_check_ablation_regression_flags_drop() -> None:
    baseline = {name: 0.6 for name in ABLATION_INDEXES}
    baseline["sentence-128"] = 0.62
    messages = check_ablation_regression(_ablation(0.6), baseline)
    assert len(messages) == 1
    assert messages[0].startswith("ablation sentence-128:")
    assert "0.600" in messages[0]
    assert "0.620" in messages[0]


def test_check_ablation_regression_within_tolerance_and_improvement_ok() -> None:
    assert check_ablation_regression(_ablation(0.6), {n: 0.609 for n in ABLATION_INDEXES}) == []
    assert check_ablation_regression(_ablation(0.6), {n: 0.5 for n in ABLATION_INDEXES}) == []


def test_missing_ablation_baseline_entry_fails() -> None:
    messages = check_ablation_regression(_ablation(0.6), {"fixed-128": 0.6})
    assert messages == ["ablation sentence-128: missing from baseline"]
    assert len(check_ablation_regression(_ablation(0.6), {})) == len(ABLATION_INDEXES)


def test_check_ablation_regression_without_reports_passes() -> None:
    assert check_ablation_regression([], {}) == []


def test_report_to_dict_is_json_serialisable() -> None:
    data = _report().to_dict()
    assert json.loads(json.dumps(data))["rows"][0]["strategy"] == "bm25"


def test_git_commit_is_none_when_git_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", failing)
    assert runner._git_commit() is None


def test_make_embedder_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDER", "hash")
    embedder = make_embedder(Settings())
    assert embedder.name == "hash-384"


def test_cli_loads_named_dataset_from_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mini = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    monkeypatch.setattr(cli, "download_dataset", lambda name, dest: mini)
    try:
        name, path, dataset = cli._load_dataset(
            cli._build_parser().parse_args(["--dataset", "scifact"])
        )
    finally:
        get_settings.cache_clear()
    assert name == "scifact"
    assert path == mini
    assert len(dataset.corpus) > 0
