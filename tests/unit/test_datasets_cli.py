from collections.abc import Iterator
from pathlib import Path

import pytest

from rag_eval_lab.datasets import __main__ as cli
from rag_eval_lab.datasets.beir import ChecksumError
from rag_eval_lab.settings import get_settings


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_download_prints_path_and_uses_data_dir(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, Path]] = []

    def fake_download(name: str, dest: Path) -> Path:
        calls.append((name, dest))
        return dest / name

    monkeypatch.setattr(cli, "download_dataset", fake_download)
    assert cli.main(["download", "scifact"]) == 0
    assert calls == [("scifact", data_dir)]
    assert capsys.readouterr().out.strip() == str(data_dir / "scifact")


@pytest.mark.parametrize("error", [ChecksumError("bad sha"), OSError("disk full")])
def test_download_failure_returns_one(
    error: Exception, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(name: str, dest: Path) -> Path:
        raise error

    monkeypatch.setattr(cli, "download_dataset", failing)
    assert cli.main(["download", "scifact"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(error) in captured.err


def test_unknown_dataset_exits_non_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["download", "nope"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["download"], ["bogus", "scifact"]])
def test_bad_usage_exits_non_zero(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
