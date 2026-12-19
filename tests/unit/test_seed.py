from pathlib import Path

import pytest

from rag_eval_lab import seed as seed_cli
from rag_eval_lab.datasets.beir import ChecksumError, load_beir
from rag_eval_lab.ingest import IngestResult

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"


def test_seed_selects_first_n_in_file_order() -> None:
    corpus = load_beir(MINI).corpus
    selected = seed_cli.first_n_documents(corpus, 3)
    assert [d.id for d in selected] == [d.id for d in corpus[:3]] == ["d1", "d2", "d3"]


def test_n_larger_than_corpus_returns_all() -> None:
    corpus = load_beir(MINI).corpus
    assert seed_cli.first_n_documents(corpus, 1000) == corpus


@pytest.mark.parametrize("n", [0, -1])
def test_n_below_one_raises(n: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        seed_cli.first_n_documents(load_beir(MINI).corpus, n)


def test_cli_prints_counts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[int] = []

    async def fake_seed(n: int = 500, *, index_name: str = "fixed-256") -> IngestResult:
        calls.append(n)
        return IngestResult(ingested=4, skipped=1, replaced=2, backfilled=3)

    monkeypatch.setattr(seed_cli, "seed", fake_seed)
    assert seed_cli.main(["--n", "7"]) == 0
    assert calls == [7]
    assert capsys.readouterr().out.strip() == "ingested=4 skipped=1 replaced=2 backfilled=3"


@pytest.mark.parametrize("error", [ChecksumError("bad sha"), OSError("disk full")])
def test_cli_failure_returns_one(
    error: Exception, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def failing(n: int = 500, *, index_name: str = "fixed-256") -> IngestResult:
        raise error

    monkeypatch.setattr(seed_cli, "seed", failing)
    assert seed_cli.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert str(error) in captured.err
