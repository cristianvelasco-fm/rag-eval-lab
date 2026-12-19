from pathlib import Path

import pytest

from rag_eval_lab.bench import __main__ as cli
from rag_eval_lab.bench.runner import build_bodies

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"


@pytest.mark.parametrize(
    "argv",
    [
        ["--requests", "0"],
        ["--rerank-requests", "-1"],
        ["--concurrency", "0"],
        ["--warmup", "-1"],
        ["--k", "0"],
        ["--k", "abc"],
        ["--k", "101"],
        ["--strategies", "nope"],
        ["--dataset", "nope"],
        ["--dataset", "scifact", "--dataset-path", "."],
    ],
)
def test_invalid_arguments_exit_with_usage_error(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert capsys.readouterr().err


def test_output_requires_hardware(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--output", str(tmp_path / "page.md")])
    assert exc.value.code == 2
    assert "--hardware" in capsys.readouterr().err


def test_defaults_match_the_documented_load() -> None:
    args = cli._build_parser().parse_args([])
    assert (args.requests, args.rerank_requests, args.concurrency, args.warmup, args.k) == (
        100,
        30,
        1,
        5,
        10,
    )
    assert args.strategies == list(cli.STRATEGIES)
    assert args.url == "http://localhost:8000"


def test_unreachable_api_exits_with_two(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["--dataset-path", str(MINI), "--url", "http://127.0.0.1:1"])
    assert code == 2
    assert "not reachable" in capsys.readouterr().err


def test_build_bodies_follow_query_order_and_wrap() -> None:
    bodies = build_bodies(["a", "b", "c"], "bm25", "fixed-256", 10, count=4, offset=2)
    assert [b["query"] for b in bodies] == ["c", "a", "b", "c"]
    assert bodies[0] == {"query": "c", "strategy": "bm25", "index": "fixed-256", "k": 10}
