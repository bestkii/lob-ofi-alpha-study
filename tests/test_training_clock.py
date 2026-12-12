from datetime import date

import numpy as np
import pytest

from lob_study.diagnostics.training_clock import (
    assert_prefix,
    compare_panel,
    lookahead_canary,
    stop_points,
    stress,
    unavailable,
)
from lob_study.ingest.pipeline import midnight
from lob_study.models.dataset import HORIZONS


def test_prefix_includes_cutoff_and_missing_bytes():
    values = np.array([1.0, np.nan, 0.0, 2.0])
    prefix = values[:3].copy()
    assert_prefix({"x": values}, {"x": prefix}, 3)
    for s in (np.array([1.0, np.nan, -0.0]), np.array([1.0, 2.0, 0.0])):
        with pytest.raises(ValueError, match="Changed prefix"):
            assert_prefix({"x": values}, {"x": s}, 3)
    with pytest.raises(ValueError, match="Invalid truncation"):
        assert_prefix({"x": values}, {"x": values}, 3)
    with pytest.raises(ValueError, match="All missing"):
        assert_prefix({"x": np.full(4, np.nan)}, {"x": np.full(3, np.nan)}, 3)


def test_one_step_leak_and_pending_future_labels():
    t = np.arange(20, dtype=np.int64)
    lookahead_canary(t, 10)
    with pytest.raises(ValueError, match="Undetected"):
        lookahead_canary(np.full(20, -1), 10)
    idx = np.array([4, 9, 14])
    assert unavailable(idx, 10, 1) == 1
    assert unavailable(idx, 10, 5) == 1
    assert unavailable(idx, 11, 1) == 0
    assert unavailable(idx, 10, 6) == 2


def test_trigger_cutoffs_preserve_every_phase_and_book_gap_edges():
    assert {stop_points(date(2025, 6, i), [])[1][1] % 5 for i in range(1, 31)} == set(
        range(5)
    )
    day = date(2025, 6, 5)
    start = midnight(day)
    cuts = stop_points(day, [{"last_ms": start + 5500999, "next_ms": start + 5504000}])
    assert cuts[3:] == [("pre_gap", 5501), ("pre_recovery", 5504), ("recovery", 5505)]
    with pytest.raises(ValueError, match="June"):
        stop_points(date(2025, 7, 1), [])


def test_synthetic_shock_does_not_mutate_source_or_prefix():
    cols = ["bid_px_1", "ask_px_1"] + [
        f"{field}_{i}" for i in range(1, 11) for field in ("bid_qty", "ask_qty", "ofi")
    ]
    book = {name: np.arange(1.0, 6.0) for name in cols}
    trades = {
        name: np.arange(1.0, 6.0)
        for name in ("buy_qty", "sell_qty", "rpi_buy_qty", "rpi_sell_qty")
    }
    b, t = stress(book, trades, 2)
    for name, x in {**book, **trades}.items():
        y = (b if name in b else t)[name]
        np.testing.assert_array_equal(x, np.arange(1.0, 6.0))
        np.testing.assert_array_equal(x[:2], y[:2])
        assert not np.any(x[2:] == y[2:])


def test_panel_checks_inputs_without_treating_labels_as_features():
    ts = np.arange(20) * 1000 + 999
    idx = np.array([4, 9, 14])
    v = {"rv_1800s_bps": np.arange(20) * 0.1}
    a = v["rv_1800s_bps"][idx]
    panel = {
        "ts": ts[idx],
        "rv_1800s_bps": a,
        "scale": np.maximum(1.0, a),
        **{f"y_{h}": np.zeros(len(a)) for h in HORIZONS},
    }
    np.testing.assert_array_equal(compare_panel(v, ts, panel, 1.0), idx)
    panel["scale"][0] = 0.8
    with pytest.raises(ValueError, match="input mismatch"):
        compare_panel(v, ts, panel, 1.0)
    panel["future_return"] = a
    with pytest.raises(ValueError, match="schema"):
        compare_panel(v, ts, panel, 1.0)
