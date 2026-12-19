import asyncio
import io
import json
import shutil
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.answer import EXTRACTORS, Answer, Citation, SourceDocument
from rag_eval_lab.datasets.beir import BeirDataset, load_beir
from rag_eval_lab.datasets.scifact_rationales import load_evidence, load_sentence_spans
from rag_eval_lab.db.session import make_engine
from rag_eval_lab.embed import HashEmbedder
from rag_eval_lab.evaluation import runner
from rag_eval_lab.evaluation.__main__ import main
from rag_eval_lab.evaluation.runner import (
    ABLATION_INDEXES,
    ABLATION_STRATEGY,
    ROWS,
    IndexIncompleteError,
    evaluate,
    evaluate_answers,
)
from rag_eval_lab.ingest import ingest
from rag_eval_lab.rerank import OverlapReranker
from rag_eval_lab.settings import get_settings

pytestmark = pytest.mark.integration

INDEX = "fixed-256"
RERANKER = OverlapReranker()
MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"


@pytest.fixture
def dataset() -> BeirDataset:
    return load_beir(MINI)


@pytest.fixture
async def indexed(db_session: AsyncSession, dataset: BeirDataset) -> AsyncSession:
    await ingest(db_session, INDEX, dataset.corpus, HashEmbedder())
    return db_session


async def test_evaluate_mini_dataset_produces_all_rows(
    indexed: AsyncSession, dataset: BeirDataset
) -> None:
    embedder = HashEmbedder()
    report = await evaluate(indexed, dataset, INDEX, embedder, RERANKER, "mini_beir")
    assert [(r.label, r.strategy) for r in report.rows] == ROWS
    for row in report.rows:
        for value in (row.ndcg_at_10, row.mrr_at_10, row.recall_at_100):
            assert 0.0 <= value <= 1.0
    assert report.n_queries == len(dataset.qrels)
    assert report.dataset == "mini_beir"
    assert report.index_name == INDEX
    assert report.pg_search_version
    assert report.embedder == embedder.name
    assert report.timestamp.endswith("Z")
    assert report.rows[-1].strategy == "hybrid_linear_rerank"
    assert report.reranker == RERANKER.name
    latency = report.rerank_latency
    assert latency is not None
    assert latency.n_queries == len(dataset.qrels)
    assert 0.0 <= latency.p50_ms <= latency.p95_ms
    assert latency.mean_ms >= 0.0
    # Reranking reorders the hybrid linear candidates, so the recall cannot change.
    by_strategy = {r.strategy: r for r in report.rows}
    assert (
        by_strategy["hybrid_linear_rerank"].recall_at_100
        == by_strategy["hybrid_linear"].recall_at_100
    )
    for row in report.rows:
        assert set(row.per_query_ndcg_at_10) == set(dataset.qrels)
        assert row.ndcg_at_10 == pytest.approx(
            sum(row.per_query_ndcg_at_10.values()) / report.n_queries
        )


async def test_evaluate_can_score_a_subset_of_strategies(
    indexed: AsyncSession, dataset: BeirDataset
) -> None:
    subset = [row for row in ROWS if row[1] == ABLATION_STRATEGY]
    report = await evaluate(indexed, dataset, INDEX, HashEmbedder(), RERANKER, strategies=subset)
    full = await evaluate(indexed, dataset, INDEX, HashEmbedder(), RERANKER)
    assert [r.strategy for r in report.rows] == [ABLATION_STRATEGY]
    assert report.rows[0] in full.rows
    assert report.reranker is None
    assert report.rerank_latency is None


@pytest.mark.parametrize("index_name", ABLATION_INDEXES)
async def test_evaluate_ablation_index_on_mini_dataset(
    db_session: AsyncSession, dataset: BeirDataset, index_name: str
) -> None:
    await ingest(db_session, index_name, dataset.corpus, HashEmbedder())
    subset = [row for row in ROWS if row[1] == ABLATION_STRATEGY]
    report = await evaluate(
        db_session, dataset, index_name, HashEmbedder(), RERANKER, strategies=subset
    )
    assert report.index_name == index_name
    assert len(report.rows) == 1
    assert 0.0 <= report.rows[0].ndcg_at_10 <= 1.0


async def test_evaluate_is_deterministic(indexed: AsyncSession, dataset: BeirDataset) -> None:
    first = await evaluate(indexed, dataset, INDEX, HashEmbedder(), RERANKER)
    second = await evaluate(indexed, dataset, INDEX, HashEmbedder(), RERANKER)
    assert first.rows == second.rows


async def test_evaluate_raises_when_index_incomplete(
    db_session: AsyncSession, dataset: BeirDataset
) -> None:
    await ingest(db_session, INDEX, dataset.corpus[:2], HashEmbedder())
    with pytest.raises(IndexIncompleteError, match="make index"):
        await evaluate(db_session, dataset, INDEX, HashEmbedder(), RERANKER)


async def test_evaluate_answers_scores_every_extractor(
    indexed: AsyncSession, dataset: BeirDataset
) -> None:
    evidence = load_evidence(MINI)
    spans = load_sentence_spans(MINI / "rationales" / "corpus.jsonl", dataset.corpus)
    report = await evaluate_answers(indexed, dataset, evidence, spans, INDEX, HashEmbedder())
    assert [row.extractor for row in report.rows] == list(EXTRACTORS)
    assert report.n_queries == len(evidence) == 2
    assert 0.0 <= report.retrieval_ceiling <= 1.0
    for row in report.rows:
        assert row.citation_validity == 1.0
        assert set(row.per_query_f1) == set(evidence)
        assert row.f1 == pytest.approx(sum(row.per_query_f1.values()) / report.n_queries)
        for value in (row.precision, row.recall, row.f1, row.evidence_hit):
            assert 0.0 <= value <= 1.0
    # The evidence of both queries is the sentence that answers them, in a retrieved document.
    assert report.retrieval_ceiling == 1.0
    similarity = report.rows[0]
    assert similarity.evidence_hit == 1.0
    again = await evaluate_answers(indexed, dataset, evidence, spans, INDEX, HashEmbedder())
    assert again == report


async def test_evaluate_answers_without_evidence_scores_nothing(
    indexed: AsyncSession, dataset: BeirDataset
) -> None:
    report = await evaluate_answers(indexed, dataset, {}, {}, INDEX, HashEmbedder())
    assert report.n_queries == 0
    assert report.retrieval_ceiling == 0.0
    assert all(row.f1 == 0.0 and row.citation_validity == 0.0 for row in report.rows)


# The CLI runs its own event loop through `asyncio.run`, so these tests are synchronous and
# do not use `db_session`; they clean the tables through a throwaway loop instead.


async def _truncate(url: str) -> None:
    engine = make_engine(url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("TRUNCATE chunks, documents RESTART IDENTITY CASCADE"))
    finally:
        await engine.dispose()


@pytest.fixture
def cli_env(migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    asyncio.run(_truncate(migrated_database))
    monkeypatch.setenv("RAG_EMBEDDER", "hash")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--dataset-path",
        str(MINI),
        "--reports-dir",
        str(tmp_path / "reports"),
        "--baseline",
        str(tmp_path / "baseline.json"),
        *extra,
    ]


@pytest.mark.usefixtures("cli_env")
def test_cli_update_baseline_then_check_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results.md"
    baseline = tmp_path / "baseline.json"
    argv = _args(tmp_path, "--ingest", "--update-baseline", str(baseline))
    assert main([*argv, "--write-results", str(results)]) == 0
    out = capsys.readouterr().out
    assert "ingested=" in out
    assert "| Strategy | nDCG@10 | MRR@10 | Recall@100 |" in out
    assert results.read_text(encoding="utf-8").startswith("<!--")
    for name in ABLATION_INDEXES:
        assert f"{name}: ingested=" in out
    assert "## Chunking ablation" in out
    assert "## Chunking ablation" in results.read_text(encoding="utf-8")
    assert "## Significance" in out
    assert "## Significance" in results.read_text(encoding="utf-8")
    data = json.loads(baseline.read_text(encoding="utf-8"))
    assert set(data["rows"]) == {s for _, s in ROWS}
    assert set(data["ablation"]) == set(ABLATION_INDEXES)
    reports = list((tmp_path / "reports").glob("*-mini_beir.json"))
    assert len(reports) == 1
    assert ":" not in reports[0].name
    saved = json.loads(reports[0].read_text("utf-8"))
    assert all(row["per_query_ndcg_at_10"] for row in saved["rows"])
    assert saved["reranker"] == "token-overlap"
    assert set(saved["rerank_latency"]) == {"mean_ms", "p50_ms", "p95_ms", "n_queries"}
    assert data["reranker"] == "token-overlap"
    assert set(data["answer"]) == set(EXTRACTORS)
    assert "## Answer evidence" in out
    assert "## Answer evidence" in results.read_text(encoding="utf-8")
    assert saved["answers"]["n_queries"] == 2
    assert [row["citation_validity"] for row in saved["answers"]["rows"]] == [1.0, 1.0]
    for name in ABLATION_INDEXES:
        extra = list((tmp_path / "reports").glob(f"*-mini_beir-{name}.json"))
        assert len(extra) == 1
        assert [r["strategy"] for r in json.loads(extra[0].read_text("utf-8"))["rows"]] == [
            ABLATION_STRATEGY
        ]

    assert main(_args(tmp_path, "--check")) == 0


@pytest.mark.usefixtures("cli_env")
def test_cli_check_fails_on_regression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline = tmp_path / "baseline.json"
    assert main(_args(tmp_path, "--ingest", "--update-baseline", str(baseline))) == 0
    data = json.loads(baseline.read_text(encoding="utf-8"))
    data["rows"]["bm25"] = 1.5
    baseline.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()

    assert main(_args(tmp_path, "--check")) == 1
    assert "bm25: nDCG@10" in capsys.readouterr().err


@pytest.mark.usefixtures("cli_env")
def test_cli_check_fails_on_ablation_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = tmp_path / "baseline.json"
    assert main(_args(tmp_path, "--ingest", "--update-baseline", str(baseline))) == 0
    data = json.loads(baseline.read_text(encoding="utf-8"))
    data["ablation"]["sentence-128"] = 1.5
    baseline.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()

    assert main(_args(tmp_path, "--check")) == 1
    assert "ablation sentence-128: " in capsys.readouterr().err
    # The main rows alone still pass.
    assert main(_args(tmp_path, "--check", "--no-ablation")) == 0


@pytest.mark.usefixtures("cli_env")
def test_cli_check_fails_on_missing_ablation_baseline_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = tmp_path / "baseline.json"
    assert main(_args(tmp_path, "--ingest", "--update-baseline", str(baseline))) == 0
    data = json.loads(baseline.read_text(encoding="utf-8"))
    del data["ablation"]["fixed-128"]
    baseline.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()

    assert main(_args(tmp_path, "--check")) == 1
    assert "ablation fixed-128: missing from baseline" in capsys.readouterr().err


@pytest.mark.usefixtures("cli_env")
def test_cli_no_ablation_skips_ingest_and_eval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_args(tmp_path, "--ingest", "--no-ablation")) == 0
    out = capsys.readouterr().out
    assert f"{INDEX}: ingested=" in out
    assert "fixed-128" not in out
    assert "Chunking ablation" not in out
    assert len(list((tmp_path / "reports").glob("*.json"))) == 1

    # The ablation indexes were never ingested, so a full run points to `make index`.
    assert main(_args(tmp_path)) == 2
    err = capsys.readouterr().err
    assert "index 'fixed-128'" in err
    assert "make index" in err


@pytest.mark.usefixtures("cli_env")
def test_cli_no_ablation_conflicts_with_writing_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for flag in ("--update-baseline", "--write-results"):
        assert main(_args(tmp_path, "--no-ablation", flag, str(tmp_path / "out"))) == 2
        assert "--no-ablation cannot be combined" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.usefixtures("cli_env")
def test_cli_check_rejects_baseline_for_other_embedder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = tmp_path / "baseline.json"
    assert main(_args(tmp_path, "--ingest", "--update-baseline", str(baseline))) == 0
    data = json.loads(baseline.read_text(encoding="utf-8"))
    data["embedder"] = "other-model"
    baseline.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()

    assert main(_args(tmp_path, "--check")) == 2
    assert "embedder" in capsys.readouterr().err


@pytest.mark.usefixtures("cli_env")
def test_cli_check_rejects_baseline_for_other_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = tmp_path / "baseline.json"
    assert main(_args(tmp_path, "--ingest", "--update-baseline", str(baseline))) == 0
    data = json.loads(baseline.read_text(encoding="utf-8"))
    data["index"] = "other-profile"
    baseline.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()

    assert main(_args(tmp_path, "--check")) == 2
    err = capsys.readouterr().err
    assert "baseline index 'other-profile' does not match this run ('fixed-256')" in err
    assert "--update-baseline" in err


@pytest.mark.usefixtures("cli_env")
def test_cli_check_without_baseline_is_a_setup_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_args(tmp_path, "--ingest", "--check")) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: baseline not found")
    assert "Traceback" not in err


@pytest.mark.usefixtures("cli_env")
def test_cli_ingest_only_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results.md"
    assert main(_args(tmp_path, "--ingest-only", "--write-results", str(results))) == 0
    assert "ingested=" in capsys.readouterr().out
    assert not results.exists()
    assert not (tmp_path / "reports").exists()


@pytest.mark.usefixtures("cli_env")
def test_cli_evaluate_without_index_reports_incomplete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_args(tmp_path)) == 2
    assert "make index" in capsys.readouterr().err


@pytest.mark.usefixtures("cli_env")
def test_cli_survives_console_that_cannot_encode_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    results = tmp_path / "results.md"
    assert main(_args(tmp_path, "--ingest", "--write-results", str(results))) == 0
    assert "\u03b1" in results.read_text(encoding="utf-8")


def test_cli_update_baseline_with_check_is_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dataset-path", str(MINI), "--update-baseline", "--check"]) == 2
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.usefixtures("cli_env")
def test_cli_check_covers_the_answers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline = tmp_path / "baseline.json"
    assert main(_args(tmp_path, "--ingest", "--update-baseline", str(baseline))) == 0
    data = json.loads(baseline.read_text(encoding="utf-8"))
    capsys.readouterr()

    data["answer"]["similarity"] = 1.5
    baseline.write_text(json.dumps(data), encoding="utf-8")
    assert main(_args(tmp_path, "--check")) == 1
    assert "answer similarity: F1" in capsys.readouterr().err
    # Without the answer evaluation the retrieval rows alone pass.
    assert main(_args(tmp_path, "--check", "--no-answers")) == 0

    del data["answer"]["lead"]
    data["answer"]["similarity"] = 0.0
    baseline.write_text(json.dumps(data), encoding="utf-8")
    assert main(_args(tmp_path, "--check")) == 1
    assert "answer lead: missing from baseline" in capsys.readouterr().err


class _ForeignCitationExtractor:
    """Cites text that is not in the retrieved document, as a broken extractor would."""

    name = "broken"

    def extract(self, query: str, docs: Sequence[SourceDocument], max_sentences: int) -> Answer:
        return Answer("Made up. [1]", [Citation(1, docs[0].doc_id, 0, 8, "Made up.")])


@pytest.mark.usefixtures("cli_env")
def test_cli_fails_when_a_citation_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        runner, "make_extractor", lambda name, embedder: _ForeignCitationExtractor()
    )
    results = tmp_path / "results.md"
    argv = _args(tmp_path, "--ingest", "--write-results", str(results))
    assert main(argv) == 1
    assert "invalid citations" in capsys.readouterr().err
    assert not results.exists()


@pytest.mark.usefixtures("cli_env")
def test_cli_no_answers_skips_the_evaluation_and_conflicts_with_writing_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_args(tmp_path, "--ingest", "--no-ablation", "--no-answers")) == 0
    assert "Answer evidence" not in capsys.readouterr().out
    for flag in ("--update-baseline", "--write-results"):
        assert main(_args(tmp_path, "--no-answers", flag, str(tmp_path / "out"))) == 2
        assert "--no-answers cannot be combined" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.usefixtures("cli_env")
def test_cli_without_rationales_points_to_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bare = tmp_path / "bare"
    shutil.copytree(MINI, bare, ignore=shutil.ignore_patterns("rationales"))
    argv = ["--dataset-path", str(bare), "--reports-dir", str(tmp_path / "reports")]
    assert main([*argv, "--ingest", "--no-ablation"]) == 2
    assert "--no-answers" in capsys.readouterr().err
    assert main([*argv, "--no-ablation", "--no-answers"]) == 0
