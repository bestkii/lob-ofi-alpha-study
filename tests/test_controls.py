import numpy as np
import pytest

from lob_study.diagnostics.controls import (
    DAY,
    calendar,
    comparisons,
    history,
    lag_slots,
    score,
)


def sample():
    return [
        {
            "ts": np.array([4999, 9999, 19999]) + i * DAY,
            "p1": np.array([1.0, 2.0, -1.0]) * (-1) ** i,
            "y1": np.array([1.0, 2.0, -1.0]) * (-1) ** i * (i + 1),
        }
        for i in range(5)
    ]


def test_future_mutation_cannot_affect_coefficient_applied_today():
    days = sample()
    beta = history(days, 1, window=2)
    np.testing.assert_allclose(beta, [np.nan, np.nan, 1.5, 2.5, 3.5])
    days[3]["y1"] *= 100
    revised = history(days, 1, window=2)
    np.testing.assert_array_equal(beta[:4], revised[:4])
    assert revised[4] != beta[4]


def test_clock_rejects_late_endpoint_and_missing_day():
    days = sample()
    days[-1]["ts"][-1] = len(days) * DAY - 1000
    with pytest.raises(ValueError, match="boundary"):
        history(days, 1, 2)
    with pytest.raises(ValueError, match="Missing"):
        history(sample()[::2], 1, 2)


def test_exact_lags_ignore_holes_and_cross_day_matches():
    t = np.array([4999, 9999, 19999, 24999])
    slots = lag_slots(t, [0, 5])
    np.testing.assert_array_equal(slots[0], [1, 3])
    np.testing.assert_array_equal(slots[5], [0, 2])
    with pytest.raises(ValueError, match="single"):
        lag_slots(np.r_[t, DAY + 4999], [0, 5])


def test_rotation_excludes_missing_utc_slot_for_all_days():
    days = sample()[:4]
    days[1] = {k: v[1:] for k, v in days[1].items()}
    rows = calendar(days, 1)
    assert len(rows) == 8 and all(r["n"] == 8 for r in rows)
    assert rows[0]["ic"] == pytest.approx(1)
    assert rows[1]["ic"] == pytest.approx(1)
    assert rows[2]["ic"] == pytest.approx(-1)
    assert rows[3]["ic"] == pytest.approx(-1)


def test_positive_rescaling_changes_loss_and_preserves_ic():
    y = np.array([1.0, 2.0, 3.0])
    path = {"unscaled": [score(y * 2, y)], "scaled": [score(y, y)]}
    base, new = comparisons(path, np.ones((4, 1)), "unscaled", "method")
    assert base["r2"] == 0 and new["delta_r2"] == 1
    assert new["delta_ic"] == pytest.approx(0)
