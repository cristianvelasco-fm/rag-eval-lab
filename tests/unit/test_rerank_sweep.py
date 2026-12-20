import pytest

from rag_eval_lab.evaluation import rerank_sweep as sweep
from rag_eval_lab.evaluation.rerank_sweep import (
    Candidates,
    LatencyCell,
    QualityRow,
    pick_default,
    quality_at,
    quality_rows,
    reranked_ids,
    should_stop_grid,
    summarize_ms,
    thread_counts,
)
from rag_eval_lab.rerank import OverlapReranker
from rag_eval_lab.rerank.base import Reranker

DOCS = ["a", "b", "c", "d"]


def test_reranked_ids_depth_zero_is_the_identity() -> None:
    assert reranked_ids(DOCS, [0.1, 0.2, 0.3, 0.4], 0) == DOCS


def test_reranked_ids_reorders_only_the_prefix() -> None:
    assert reranked_ids(DOCS, [0.1, 0.9, 0.5, 0.7], 2) == ["b", "a", "c", "d"]


@pytest.mark.parametrize("depth", [4, 100])
def test_reranked_ids_depth_at_or_above_the_length_is_a_full_rerank(depth: int) -> None:
    assert reranked_ids(DOCS, [0.1, 0.2, 0.4, 0.3], depth) == ["c", "d", "b", "a"]


def test_reranked_ids_ties_are_stable() -> None:
    assert reranked_ids(DOCS, [1.0, 1.0, 1.0, 1.0], 4) == DOCS


CANDS = [
    Candidates("q1", "first", ["a", "b", "c", "d"], ["ta", "tb", "tc", "td"]),
    Candidates("q2", "second", ["a", "b", "c", "d"], ["ta", "tb", "tc", "td"]),
]
QRELS = {"q1": {"c": 1}, "q2": {"a": 1}}
# The reranker pulls "c" to the top for q1 and keeps "a" first for q2.
SCORES = [[0.1, 0.2, 0.9, 0.3], [0.9, 0.5, 0.2, 0.1]]


def test_quality_at_hybrid_order_and_full_rerank() -> None:
    ndcg, mrr = quality_at(CANDS, QRELS, None, 0)
    # q1 finds "c" at rank 3, q2 finds "a" at rank 1.
    assert mrr == pytest.approx((1 / 3 + 1.0) / 2)
    assert ndcg == pytest.approx((0.5 + 1.0) / 2)
    ndcg, mrr = quality_at(CANDS, QRELS, SCORES, 4)
    assert (ndcg, mrr) == (1.0, 1.0)


def test_quality_at_a_shallow_depth_cannot_move_a_document_from_beyond_it() -> None:
    _, mrr = quality_at(CANDS, QRELS, SCORES, 2)
    # Depth 2 leaves "c" at rank 3 for q1.
    assert mrr == pytest.approx((1 / 3 + 1.0) / 2)


def test_quality_rows_start_with_the_hybrid_reference() -> None:
    rows = quality_rows(CANDS, QRELS, {256: SCORES, 128: SCORES}, depths=(4, 2))
    assert [(r.max_length, r.depth) for r in rows] == [
        (None, 0),
        (256, 4),
        (256, 2),
        (128, 4),
        (128, 2),
    ]
    assert rows[0].ndcg_at_10 == pytest.approx(0.75)


def test_summarize_ms_and_thread_counts() -> None:
    p50, p95 = summarize_ms([10.0, 20.0, 30.0])
    assert p50 == 20.0
    assert p95 == pytest.approx(29.0)
    assert thread_counts(12) == [12, 6, 4, 2, 1]
    assert thread_counts(4) == [6, 4, 2, 1]
    assert thread_counts(6) == [6, 4, 2, 1]


def test_should_stop_grid_only_when_clearly_slower() -> None:
    assert not should_stop_grid(100.0, None)
    assert not should_stop_grid(120.0, 100.0)
    assert should_stop_grid(131.0, 100.0)


def _rows() -> list[QualityRow]:
    return [
        QualityRow(None, 0, 0.744, 0.714),
        QualityRow(512, 100, 0.687, 0.654),
        QualityRow(512, 10, 0.690, 0.660),
        QualityRow(256, 10, 0.688, 0.655),
        QualityRow(256, 100, 0.600, 0.600),
    ]


def test_pick_default_takes_the_cheapest_row_within_the_tolerance() -> None:
    p50 = {(512, 100): 900.0, (512, 10): 100.0, (256, 10): 60.0, (256, 100): 500.0}
    choice = pick_default(_rows(), p50)
    # 0.690 and 0.688 are within 0.005 of each other; 0.687 too. The cheapest is 256 / 10.
    assert (choice.max_length, choice.depth) == (256, 10)
    assert choice.p50_ms == 60.0


def test_pick_default_prefers_quality_when_latency_ties() -> None:
    p50 = {(512, 100): 50.0, (512, 10): 50.0, (256, 10): 50.0, (256, 100): 50.0}
    assert pick_default(_rows(), p50).ndcg_at_10 == 0.690


def test_pick_default_ignores_rows_outside_the_tolerance_and_the_reference() -> None:
    p50 = {(512, 100): 900.0, (512, 10): 100.0, (256, 10): 60.0, (256, 100): 1.0}
    choice = pick_default(_rows(), p50, tolerance=0.001)
    assert (choice.max_length, choice.depth) == (512, 10)


def test_pick_default_requires_rows_and_latency() -> None:
    with pytest.raises(ValueError, match="no reranked row"):
        pick_default([QualityRow(None, 0, 0.7, 0.7)], {})
    with pytest.raises(ValueError, match="no latency"):
        pick_default(_rows(), {})


def test_run_sweep_end_to_end_with_a_stub_reranker() -> None:
    def factory(threads: int | None, max_length: int | None, batch_size: int) -> Reranker:
        return OverlapReranker()

    quality, grids, depth_cells, choice, best = sweep.run_sweep(factory, CANDS, QRELS, 4, 2)
    assert len(quality) == 1 + len(sweep.QUALITY_LENGTHS) * len(sweep.DEPTHS)
    assert set(grids) == set(sweep.LATENCY_LENGTHS)
    assert len(depth_cells) == len(sweep.QUALITY_LENGTHS) * len(sweep.DEPTHS)
    assert choice.max_length in sweep.QUALITY_LENGTHS
    assert set(best) == set(sweep.LATENCY_LENGTHS)
    setup = sweep.Setup("2026-01-01", "abc", "test rig", "m", "0", "fixed-256", 2, 2, 4, 1.0)
    page = sweep.render_page(setup, quality, grids, depth_cells, choice, best)
    assert page.startswith("<!-- Generated by `make rerank-sweep`. Do not edit by hand. -->")
    assert "test rig" in page
    assert "## Selected default" in page
    assert page.endswith("\n")


def test_render_page_says_so_when_the_reranker_never_helps() -> None:
    cell = LatencyCell(512, 4, 64, 100, 10.0, 12.0, 2)
    quality = [QualityRow(None, 0, 0.8, 0.8), QualityRow(512, 100, 0.7, 0.7)]
    threads: list[int | None] = [4]
    grids = {512: ([cell], threads, set[int]())}
    setup = sweep.Setup("2026-01-01", "abc", "rig", "m", "0", "fixed-256", 2, 2, 4, 1.0)
    choice = pick_default(quality, {(512, 100): 10.0})
    page = sweep.render_page(setup, quality, grids, [cell], choice, {512: cell})
    assert "does not improve the ranking at any tested setting" in page


def test_cli_requires_hardware_with_output(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        sweep.main(["--output", "x.md"])
    assert exc.value.code == 2
    assert "--hardware" in capsys.readouterr().err
