import numpy as np
import pytest

from lob_study.diagnostics.availability import dimensionless
from lob_study.diagnostics.matched import cases, columns, matrix
from lob_study.diagnostics.matched_results import compare
from lob_study.diagnostics.nested import movement_auc, parts, pool
from lob_study.diagnostics.trade_numeric import restore
from lob_study.diagnostics.trade_results import compare as archived


def test_flat_and_nonzero_contributions_and_tied_auc():
    y = np.array([0.0, 0.0, 1.0, -1.0])
    p = np.array([1.0, 2.0, 2.0, -3.0])
    assert movement_auc(y, p) == pytest.approx(0.875)
    r = parts(y, p)
    z = pool([r], np.ones((1, 1)))
    assert z["move_fraction"][0] == 0.5
    assert z["direction_given_move"][0] == 1
    assert z["r2"][0] == pytest.approx(1 - np.sum((y - p) ** 2) / np.sum(y * y))
    assert z["flat"][0] == pytest.approx(-2.5)
    with pytest.raises(ValueError, match="flat"):
        parts(y + 10, p)


def test_only_exact_zero_imbalance_is_restored():
    names = ["book"] * 52 + ["all_tfi_1s", "all_log_intensity_1s"]
    x = np.zeros((3, len(names)), np.float32)
    x[2, 52] = 0.2
    original = x.copy()
    original[:, 52:] += 1e-7
    copy, counts = restore(x, original, names)
    np.testing.assert_array_equal(copy[:2, 52], original[:2, 52])
    np.testing.assert_array_equal(copy[:, 53], x[:, 53])
    assert copy[2, 52] == x[2, 52]
    assert counts[0]["changed_at_zero"] == 2
    assert np.all(x[:2, 52] == 0)


def test_unit_invariance_and_no_activity():
    total = np.array([1, 2, 0, 0])
    hour = np.array([20, 25, 100, 0])
    a = dimensionless(total, hour, 60)
    assert a[-1] == 0
    np.testing.assert_allclose(a, dimensionless(total * 500, hour * 500, 60))
    assert a[2] == pytest.approx(-np.log(2.0))
    with pytest.raises(ValueError, match="volume"):
        dimensionless(total, hour // 1000, 60)


def test_lag_columns_are_explicit_and_no_target_is_used():
    for name, delay, _ in cases():
        cols = columns(name)
        t = {"book": np.zeros((2, 52)), "y_1": np.ones(2) * 100}
        for n in cols:
            t[f"d{delay}_{n}"] = np.full(2, delay + 1)
        x = matrix(t, name, delay)
        assert x.shape == (2, 52 + len(cols))
        assert np.all(x[:, 52:] == delay + 1)
        if name == "imbalance":
            assert all("tfi" in c for c in cols)
        if name == "unit_activity":
            assert sum("unit_activity" in c for c in cols) == 4
        if name == "non_rpi":
            assert all(c.startswith("ex_") for c in cols)
    with pytest.raises(ValueError, match="Unknown"):
        columns("y_1")


def test_paired_retraining_contrast_uses_same_test_clock():
    def one(kind, fit, test, loss):
        return {
            "period": "july_btc",
            "h": 1,
            "kind": kind,
            "fit_lag": fit,
            "eval_lag": test,
            "full": [[10, 20, loss, 0.2], [10, 40, loss, 0.3]],
        }

    raw = [
        one("book", 0, 0, 25),
        one("all", 0, 0, 18),
        one("all", 0, 200, 24),
        one("all", 200, 200, 21),
    ]
    w = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    scores, pairs = compare(raw, w, "full")
    assert scores[-1]["vs_book_r2"] == pytest.approx(8 / 60)
    assert pairs[-1]["matched_minus_zero_fit"] == pytest.approx(6 / 60)
    assert pairs[-1]["matched_minus_fresh"] == pytest.approx(-6 / 60)
    assert pairs[-1]["zero_fit_minus_fresh"] == pytest.approx(-12 / 60)
    with pytest.raises(ValueError, match="Duplicate"):
        compare(raw + raw, w, "full")


def test_unequal_target_statistics_cannot_be_paired():
    rows = {
        ("gb_book", 1, "book", 0): [{"daily": [10, 9, 8, 0.25]}],
        ("gb4", 1, "event", 0): [{"daily": [10, 11, 7, 0.20]}],
    }
    with pytest.raises(AssertionError):
        archived(rows, np.ones((3, 1)), "daily")
