import numpy as np
import pytest

from lob_study.diagnostics.capacity import (
    accepted_orders,
    account,
    attribution,
    benchmark,
)
from lob_study.execution.liquidity import Book
from lob_study.execution.policy import UnresolvedExit, Window


def sample():
    ts = np.array([200, 1200, 5200, 6200, 10200, 11200, 15200, 16200])
    ask = np.array([100, 102, 103, 104, 100, 99, 101, 100], float)
    b = Book(
        {
            "ts": ts,
            "valid": np.ones(len(ts), bool),
            "ask_px_1": ask,
            "bid_px_1": ask - 1,
            "ask_qty_1": np.array([10, 10, 10, 10, 2, 10, 10, 10], float),
            "bid_qty_1": np.array([10, 2, 10, 10, 10, 10, 10, 10], float),
        },
        depth=1,
    )
    t = ts[::2] - 200
    return Window(
        b,
        {
            "ts": t,
            "side": np.array([1, 1, 1, -1]),
            "reverse": t + 1000,
            "mid": ask[::2] - 0.5,
        },
        1,
        200,
    )


def test_same_signals_repriced_at_actual_exit():
    w = sample()
    ref, small = benchmark(w)
    c = w.candidate(500, entry=w.open_market(500))
    facts, free = account(w.book, ref, small, c, 0)
    assert (facts["triggers"], facts["attempts"], facts["deep"], facts["fills"]) == (
        4,
        3,
        3,
        2,
    )
    assert facts["exit_deferred"] == facts["missed_while_held"] == 1
    assert facts["max_wait_ms"] == 4000 and free == 16200
    assert facts["matched_reference"] == pytest.approx(small[0] + small[3])
    assert facts["eligible_reference"] == pytest.approx(sum(small) - small[2])
    row = attribution([facts], np.ones((4, 1)))
    assert row["timing_bps"] == pytest.approx((100 - 2 * 0.01) / 2)
    assert row["sweep_bps"] == pytest.approx(0, abs=1e-10)
    assert row["fill_per_trigger"] == 0.5
    assert row["reservation_bps"] != 0


def test_carry_preserves_time_and_only_flags_actionable_exposure():
    c = {
        "ts": np.array([10, 20, 30]),
        "side": np.ones(3),
        "release_ms": np.array([-1, 32, -1]),
    }
    with pytest.raises(UnresolvedExit) as exc:
        accepted_orders(c, 21)
    assert exc.value.index == 2
    mask, t = accepted_orders(c, 20)
    assert mask.tolist() == [False, True, False] and t == 32
    mask, t = accepted_orders(c, 100)
    assert not mask.any() and t == 100


def test_incomplete_reference_rejected():
    with pytest.raises(ValueError, match="benchmark"):
        benchmark(sample(), 500)


def test_no_support_is_not_zero():
    w = sample()
    ref, small = benchmark(w)
    blank, free = account(
        w.book, ref, small, w.candidate(10000, entry=w.open_market(10000)), 0
    )
    assert free == 15200 and blank["fills"] == 0
    with pytest.raises(ValueError, match="Empty"):
        attribution([blank], np.ones((3, 1)))
    filled, _ = account(w.book, ref, small, ref, 0)
    result = attribution([blank, filled], np.array([[1, 1], [2, 0], [0, 2]]))
    assert result["valid_draws"] == 1 and result["days_with_fills"] == 1
    assert result["net_bps_lo"] is None and result["net_bps_hi"] is None
    assert result["net_bps"] == pytest.approx(small.mean())
