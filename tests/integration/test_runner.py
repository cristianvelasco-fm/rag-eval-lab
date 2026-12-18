import asyncio
import io
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.datasets.beir import BeirDataset, load_beir
from rag_eval_lab.db.session import make_engine
from rag_eval_lab.embed import HashEmbedder
from rag_eval_lab.evaluation.__main__ import main
from rag_eval_lab.evaluation.runner import ROWS, IndexIncompleteError, evaluate
from rag_eval_lab.ingest import ingest
from rag_eval_lab.settings import get_settings

pytestmark = pytest.mark.integration

INDEX = "fixed-256"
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
    report = await evaluate(indexed, dataset, INDEX, embedder, "mini_beir")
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


async def test_evaluate_is_deterministic(indexed: AsyncSession, dataset: BeirDataset) -> None:
    first = await evaluate(indexed, dataset, INDEX, HashEmbedder())
    second = await evaluate(indexed, dataset, INDEX, HashEmbedder())
    assert first.rows == second.rows


async def test_evaluate_raises_when_index_incomplete(
    db_session: AsyncSession, dataset: BeirDataset
) -> None:
    await ingest(db_session, INDEX, dataset.corpus[:2], HashEmbedder())
    with pytest.raises(IndexIncompleteError, match="make index"):
        await evaluate(db_session, dataset, INDEX, HashEmbedder())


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
    assert set(json.loads(baseline.read_text(encoding="utf-8"))["rows"]) == {s for _, s in ROWS}
    reports = list((tmp_path / "reports").glob("*-mini_beir.json"))
    assert len(reports) == 1
    assert ":" not in reports[0].name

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
