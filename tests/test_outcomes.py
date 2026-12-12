import numpy as np
import pytest

from lob_study.reporting.outcomes import (
    at_cost,
    calibration,
    day_blocks,
    forecast_draws,
    interval,
)


def test_circular_resampling_reproducible_and_paired():
    protocol = {"resampling": {"block_days": 3, "repetitions": 100, "seed": 17}}
    w = day_blocks(6, protocol)
    assert np.all(w.sum(axis=1) == 6)
    np.testing.assert_array_equal(w, day_blocks(6, protocol))
    # Each draw contains two consecutive triples. Include wrap across month end.
    options = [np.roll(np.array([1, 1, 1, 0, 0, 0]), i) for i in range(6)]
    assert all(
        any(np.array_equal(a + b, row) for a in options for b in options) for row in w
    )
    days = [{"sse": i + 1, "zero_sse": i + 3, "ic": 0.1 * (i - 3)} for i in range(6)]
    a = forecast_draws(days, w)
    b = forecast_draws([dict(r, ic=r["ic"] + 0.1) for r in days], w)
    np.testing.assert_allclose(b["ic"] - a["ic"], 0.1)
    np.testing.assert_allclose(a["r2"], 1 - w @ np.arange(1, 7) / (w @ np.arange(3, 9)))
    assert interval(np.array([1, np.nan])) == [None, None]


def test_empty_bins_and_half_spread_units():
    d = calibration(
        np.array([-1.0, 3.0]),
        np.array([0.0, 0.0]),
        np.array([4, 4]),
        np.array([4.0, 6.0]),
    )
    assert len(d) == 10 and d[-1]["n"] == 0 and d[0]["return_bps"] is None
    assert (d[3]["return_bps"], d[3]["half_spread_bps"]) == (1.0, 2.5)


def record(n, score, ratio):
    d = {
        "triggers": n + 2,
        "attempts": n + 1,
        "fresh": n + 1,
        "accepted": n + 1,
        "filled": n,
        "depth_exit": 0,
        "gap_exit": 0,
        "wait_ms": 0.0,
        "entry_slip": 0.08 * n,
        "exit_slip": 0.02 * n,
        "opportunity": 1.0,
        "opportunity_n": 1,
        "decision_bps": score + n * 3,
        "delayed_bps": score + n * 2,
        "actual_bps": score + n * 2,
        "touch_bps": score + n * 0.1,
        "gross_bps": score,
        "exit_ratio": ratio,
    }
    for group in ("long", "short", "on_time", "no_gap"):
        for field, val in [("n", n), ("gross_bps", score), ("exit_ratio", ratio)]:
            d[group + "_" + field] = 0 if group == "short" else val
    for h in (1, 5, 10, 60):
        d[f"mark{h}"] = 1.0 * n
        d[f"mark{h}_n"] = n
    return d


def test_different_denominators_and_fee_on_exit_value():
    rows = [record(10, 10.0, 10.001), record(2, -2.0, 1.9998)]
    stats, distribution = at_cost(rows, -1, 2, np.array([[1.0, 1.0], [2.0, 0.0]]))
    expected = 8 + 12 - 2 * 12.0008
    assert stats["net_bps"] == pytest.approx(expected / 12)
    assert stats["net_bps"] == pytest.approx(distribution["net_bps"][0])
    assert stats["per_accepted_bps"] == pytest.approx(expected / 14)
    assert stats["breakeven_equal_bps"] == pytest.approx(8 / 24.0008)
    assert stats["fill_rate"] == pytest.approx(12 / 14)
    assert stats["short_net_bps"] is None
    assert stats["decision_bps"] + sum(
        v for k, v in stats.items() if k.endswith("_change_bps")
    ) == pytest.approx(expected / 12)


def test_no_fills_never_reports_fake_breakeven_or_markouts():
    s, d = at_cost([record(0, 0.0, 0.0)], 0, 2, np.ones((3, 1)))
    assert s["per_accepted_bps"] == 0 and s["net_bps"] is None
    assert s["breakeven_equal_bps"] is None and s["mark5_bps"] is None
    assert np.isnan(d["gross_bps"]).all()
