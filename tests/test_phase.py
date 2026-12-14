import numpy as np
import pytest

from lob_study.diagnostics.phase import grid, targets
from lob_study.diagnostics.phase_results import aggregate, aligned, one, pnl
from lob_study.models.dataset import forward


def events(ts):
    n = len(ts)
    return {
        "ts": np.array(ts),
        "valid": np.ones(n, bool),
        "reset": np.arange(n) == 0,
        "bid_px_1": np.full(n, 99.0),
        "ask_px_1": np.full(n, 101.0),
        "bid_qty_1": np.arange(n) + 2.0,
        "ask_qty_1": np.full(n, 2.0),
    }


def test_shift_rebins_cutoff_ties_and_masks_first_update():
    e = events([949, 950, 950, 1949, 1950, 2999])
    b = grid(e, 0, 50, 3, 1)
    np.testing.assert_array_equal(b["ts"], [949, 1949, 2949])
    np.testing.assert_array_equal(b["updates"], [1, 3, 1])
    np.testing.assert_array_equal(b["book_ts"], [949, 1949, 1950])
    np.testing.assert_array_equal(b["bid_qty_1"], [2, 5, 6])
    np.testing.assert_array_equal(b["ofi_1"], [np.nan, 3.0, 1.0])
    assert np.isnan(grid(e, 0, 750, 3, 1)["bid_px_1"][0])


def test_grid_invariance_to_future_updates_and_gap_mask():
    e = events([100, 500, 699, 1699, 1700, 1800, 4400])
    before = grid(e, 0, 300, 5, 1)
    e["bid_qty_1"][4:] += 2000
    after = grid(e, 0, 300, 5, 1)
    for name, x in before.items():
        np.testing.assert_array_equal(x[:2], after[name][:2])
    assert before["ofi_1"][2] != after["ofi_1"][2]
    assert np.isnan(after["ofi_1"][4])
    with pytest.raises(ValueError, match="clock"):
        grid(e, 0, 1000, 5, 1)


def test_rank_flow_uses_price_improvement_and_retreat():
    e = events([10, 1200, 2200])
    e["bid_px_1"] = np.array([98.0, 99.0, 98.0])
    e["ask_px_1"] = np.array([102.0, 101.0, 102.0])
    z = grid(e, 0, 0, 3, 1)
    np.testing.assert_array_equal(z["ofi_1"], [np.nan, 1, -1])


def test_weighted_target_endpoint_identity():
    t = 1000 * np.arange(65) + 999
    g = grid(events(t), 0, 0, 65, 1)
    mid = (g["ask_px_1"] + g["bid_px_1"]) / 2
    i = np.array([1, 3])
    f = {"ts": t[i], "y1": forward(mid, i, 1), "y60": forward(mid, i, 60)}
    result = targets(g, f)
    assert np.all(result["skew"] > 0) and np.all(result["weighted1"] > 0)
    g["bid_qty_1"][:] = 2.0
    np.testing.assert_allclose(targets(g, f)["weighted60"], 0)


def test_common_slots_exclude_missing_points_and_distinguish_flips():
    a = {
        "ts": np.array([4999, 9999, 14999, 19999]),
        "p1": np.array([1.0, -1.0, 1.0, -1.0]),
        "trigger1": np.ones(4, bool),
    }
    b = {
        "ts": np.array([4949, 14949, 19949]),
        "age": np.full(3, 40),
        "p1": np.array([-1.0, 1.0, 0.1]),
        "trigger1": np.array([True, True, False]),
        "y1": np.array([1.0, 2.0, 3.0]),
        "weighted1": np.array([0.0, 1.0, 2.0]),
        "skew": np.zeros(3),
    }
    z = aligned({0: a, 50: b})
    stats = one(z[50], z[0], 1)
    assert stats["n"] == 3 and stats["same"] == 1 and stats["opposite"] == 1
    ans = aggregate([stats], np.ones((1, 1)))
    assert ans["same_of_baseline"][0] == pytest.approx(1 / 3)
    assert ans["target_change_bps"][0] == 1
    with pytest.raises(ValueError, match="nominal"):
        aligned({0: a, 100: b})
    with pytest.raises(ValueError, match="Empty"):
        pnl([{"fills": 0}], np.ones((1, 1)))
