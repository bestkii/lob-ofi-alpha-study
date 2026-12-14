import numpy as np
import pytest

from lob_study.models.metrics import deciles, evaluate, nw_mean_t, zero_r2
from lob_study.models.score import choose


def test_zero_return_not_demeaned_denominator():
    y = np.array([1.0, 2.0, 3.0])
    assert zero_r2(y, y) == 1
    assert zero_r2(y, np.zeros_like(y)) == 0
    assert zero_r2(y, -y) == -3
    assert zero_r2(np.zeros(4), np.ones(4)) is None


def test_bartlett_and_actual_gaps():
    v = np.array([1.0, 3.0, 2.0, 6.0])
    c = v - v.mean()
    assert nw_mean_t(v, 1) == pytest.approx(
        v.sum() / np.sqrt((c @ c) + (c[1:] @ c[:-1]))
    )
    assert nw_mean_t(v, 1, np.array([1, 3, 6, 10])) == pytest.approx(
        v.sum() / np.sqrt(c @ c)
    )
    assert nw_mean_t(np.ones(4), 2) is None


def test_horizon_spacing_and_deciles():
    ts = np.arange(1, 121) * 5000 - 1
    p = np.linspace(-2, 2, 120)
    y = p**3
    r = evaluate(
        ts,
        y,
        p,
        np.ones(120) * 2,
        30,
        {"daily_hac_lag": 3, "signal_abs_quantile": 0.90},
    )
    assert r["base"]["n"] == 120 and r["nonoverlap"]["n"] == 20
    assert r["base"]["gain_nw_lag"] == 6 and r["nonoverlap"]["gain_nw_lag"] == 1
    assert len(r["edges_bps"]) == 9 and r["deciles"][9]["n"] == 12
    assert r["extreme_half_spread_bps"] == 1 and r["extreme_count"] == 12
    assert r["base"]["mean_daily_ic"] == pytest.approx(np.corrcoef(p, y)[0, 1])


def test_ties_never_split_identical_signals():
    edges, bins = deciles(np.arange(40), np.ones(40), np.ones(40))
    assert edges == [1] * 9 and bins[-1]["n"] == 40
    assert all(r["mean_return_bps"] is None for r in bins[:-1])


def test_selection_rejects_proxy_rolling_and_failed_robustness():
    def row(model, mode, score, strict):
        return {
            "model": model,
            "mode": mode,
            "base": {"r2": score, "mean_daily_ic": 0.2},
            "nonoverlap": {"r2": strict},
        }

    rows = [
        row("gb4", "static", 0.9, 0.9),
        row("ridge1", "weekly", 0.4, 0.4),
        row("gb_book", "static", 0.3, -0.1),
    ]
    assert choose(rows) is None
    candidate = row("ridge2", "static", 0.1, 0.15)
    assert choose([*rows, candidate]) == candidate
