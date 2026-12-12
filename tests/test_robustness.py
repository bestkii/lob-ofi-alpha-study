import numpy as np
import pytest

from lob_study.diagnostics.robustness import (
    calibration,
    forecast_table,
    lower_tail,
    metrics,
    ratios,
    tail_table,
)


def test_scale_identity_and_threshold():
    p = np.array([1.0, -2.0, 1.0])
    choose = np.array([True] * 3)
    for slope in [1.0, 0.5, 0.25, -1.0]:
        row = forecast_table([calibration(p, slope * p, choose)], "")
        assert row["slope"] == pytest.approx(slope)
        assert row["r2"] == pytest.approx(1 - ((slope - 1) / slope) ** 2)
    with pytest.raises(ValueError, match="invalid"):
        calibration(p, p, ~choose)


def test_flat_does_not_count_as_aligned():
    p = np.array([1.0, -2.0, 1.0])
    y = np.array([0.0, -1.0, -2.0])
    z = forecast_table([calibration(p, y, np.ones(3, bool))], "")
    assert z["aligned_fraction"] == z["flat_fraction"] == 1 / 3


def test_tail_mass_and_deferred_ranks():
    data = np.array([-20, -5, -2, 0, 4, 9.0])
    assert lower_tail(data, 0.01) == -20
    assert lower_tail(data, 0.25) == pytest.approx((-20 - 2.5) / 1.5)
    assert lower_tail(data, 1) == pytest.approx(data.mean())
    row = tail_table([(data, data + 4, np.array([12, 0, 0, 0, 0, 20]))])
    assert row["worst_count"] == row["worst_delayed"] == 1
    assert row["delayed_net_bps"] == pytest.approx(-5.5)
    with pytest.raises(ValueError, match="tail"):
        lower_tail(data, -0.1)


def test_fills_over_attempts_and_fee_turnover_recomputed_inside_draw():
    f = {
        "p1": np.array([1.0, 2.0]),
        "y1": np.array([2.0, 1.0]),
        "trigger1": np.array([True, False]),
    }
    order = {
        "filled": np.array([True, False]),
        "gross_bps": np.array([2.0, np.nan]),
        "exit_ratio": np.array([1.0002, np.nan]),
        "wait_ms": np.zeros(2),
    }
    one, _ = metrics(f, order, 1)
    order.update(
        filled=np.ones(2, bool),
        gross_bps=np.array([2.0, 5.0]),
        exit_ratio=np.array([1.0002, 1.0005]),
    )
    two, _ = metrics(f, order, 1)
    stats = ratios([one, two], np.array([[1.0, 0.0], [2.0, 1.0]]))
    np.testing.assert_allclose(stats["taken_rate"], [0.5, 4 / 6])
    np.testing.assert_allclose(stats["gross_bps"], [2, 11 / 4])
    np.testing.assert_allclose(stats["breakeven_equal_bps"], [2 / 2.0002, 11 / 8.0011])
    assert stats["trigger_slope"][0] == 2
