import numpy as np
import pytest

from lob_study.diagnostics.ofi_grid import median, scaled
from lob_study.diagnostics.ofi_refit import apply_edits, decisions, refit_inputs
from lob_study.features.microstructure import _median


def sample():
    v = np.ones(3602, bool)
    a = np.arange(3602)
    return {
        "valid": v,
        "interrupted": ~v,
        "ofi_1": np.where(a % 2, -0.000003, 0.000003),
        "bid_qty_1": np.full(len(a), 0.000002),
        "ask_qty_1": np.where(a % 2, 0.000002, 0.000001),
    }


def test_integer_median_and_no_peeking():
    b = sample()
    version = scaled(b, 1, np.array([3599]))
    assert version[1][0] == pytest.approx(-3 / 3.5)
    assert version[20][0] == 0
    b["ofi_1"][3600:] = 10.0
    for w, a in scaled(b, 1, np.array([3599])).items():
        np.testing.assert_array_equal(version[w], a)
    t = np.arange(8000, dtype=float) % 37
    t[3701] = np.nan
    np.testing.assert_array_equal(median(t), _median(t, 3600))


def test_missing_history_and_non_integer_quantities_are_rejected():
    b = sample()
    b["ofi_1"][2] = np.nan
    with pytest.raises(ValueError, match="support"):
        scaled(b, 1, np.array([3599]))
    b["interrupted"][2] = True
    with pytest.raises(ValueError, match="Incomplete"):
        scaled(b, 1, np.array([3599]))
    b = sample()
    b["ask_qty_1"][300] = 0.00000023
    with pytest.raises(ValueError, match="grid"):
        scaled(b, 1, np.array([3599]))


def edits():
    return {
        k: np.array(v)
        for k, v in {
            "row": [0, 1],
            "column": [1, 1],
            "archived": [1e-13, 0.5],
            "fixed": [0, 0.45],
        }.items()
    }


def test_changes_apply_only_to_order_flow_and_restore_only_exact_zeros():
    v = edits()
    names = ["spread_bps", "ofi_l2_1s"]
    old = np.array([[0.04, 1e-13], [0.08, 0.5]])
    x = apply_edits(old, v, names)
    t = {"old": old, "new": x}
    np.testing.assert_array_equal(x, [[0.04, 0.0], [0.08, 0.45]])
    np.testing.assert_array_equal(
        refit_inputs(t, "archived"), [[0.04, 1e-13], [0.08, 0.5]]
    )
    np.testing.assert_array_equal(
        refit_inputs(t, "restore_zero"), [[0.04, 1e-13], [0.08, 0.45]]
    )
    with pytest.raises(ValueError, match="unrelated"):
        apply_edits(old, v, names[::-1])
    v["row"][0] = 1
    with pytest.raises(ValueError, match="Repeated"):
        apply_edits(old, v, names)


def test_signed_threshold_strict_exceedance_and_flip():
    a = np.array([1.0, -1.0, 0.0, 3.0, 0.1])
    b = np.array([-0.7, -0.5, 0.5, 1.0, 0.6])
    assert decisions(a, b, 0.5) == {
        "control_triggers": 3,
        "triggers": 3,
        "lost": 1,
        "gained": 1,
        "same_sign": 1,
        "reversed": 1,
    }
