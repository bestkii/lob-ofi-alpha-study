import numpy as np
import pytest

from lob_study.features.precision import flows, normalized_windows, units


def test_exact_grid_and_capacity_guard():
    np.testing.assert_array_equal(units(np.array([0.1 + 0.2, -0.000001])), [300000, -1])
    for v in [1e-7, 1e8, float("nan")]:
        with pytest.raises(ValueError):
            units(np.array([v]))


def test_exact_cancellation_on_unmoved_price():
    t = np.array([999, 1099, 1199, 1999])
    data = {
        "ts": t,
        "valid": np.ones(4, dtype=bool),
        "bid_qty_1": np.array([0.1, 0.3, 0.2, 0.1]),
        "ask_qty_1": np.array([0.2, 0.1, 0.3, 0.2]),
        "bid_px_1": t * 0 + 1.0,
        "ask_px_1": t * 0 + 2.0,
    }
    grid = {"ts": np.array([999, 1999]), "ofi_1": np.array([np.nan, -2e-16])}
    np.testing.assert_array_equal(flows(data, grid, 1), [0, 0])
    grid["ofi_1"][1] = 0.000001
    with pytest.raises(AssertionError):
        flows(data, grid, 1)


def test_integer_post_sum_and_clipping():
    a = np.zeros(60, dtype=np.int64)
    a[0], a[-1] = -50000, 50000
    out = normalized_windows(a, np.array([59]), np.array([3000.0]))
    assert out[60][0] == 0 and out[1][0] == 5
