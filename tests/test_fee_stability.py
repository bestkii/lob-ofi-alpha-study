import numpy as np
import pytest

from lob_study.diagnostics.fee_stability import (
    joint,
    leave_minimum,
    profile_ids,
    split_checks,
    totals,
)


def test_profiles_require_both_counts_and_cash_on_every_day():
    n = np.array([[1, 1], [1, 1], [2, 2], [1, 1]])
    p = np.array([[2, 4], [2, 4], [4, 8], [4, 2]])
    assert profile_ids(n, p).tolist() == [1, 1, 2, 3]
    with pytest.raises(ValueError, match="cash without"):
        profile_ids(n - 1, p)
    with pytest.raises(ValueError, match="profile"):
        profile_ids(n, p[1:])


def test_deleting_days_recomputes_fill_weighted_ratio_without_wrapping():
    q = np.array([[1, 2, 1, 1, 4]])
    c = np.array([[-1, 8, -3, 3, 16]])
    for k in (1, 2, 3):
        excluded = []
        for i in range(q.shape[1] - k + 1):
            keep = np.r_[0:i, i + k : q.shape[1]]
            excluded.append(c[:, keep].sum() / q[:, keep].sum())
        assert leave_minimum(q, c, k)[0] == pytest.approx(min(excluded))
    n = np.arange(1, 32)[None, :]
    p = np.ones_like(n) * 2
    v = split_checks(n, p)
    assert v["first_bps"][0] == pytest.approx(30 / 120)
    assert v["second_bps"][0] == pytest.approx(32 / (496 - 120))
    assert v["positive_days"][0] == v["days_with_fills"][0] == 31


def test_family_maximum_matches_direct_enumeration_and_ignores_replicas():
    n = np.array([[1, 3, 2], [4, 2, 2]])
    p = np.array([[2, 9, -2], [3, 6, 4]])
    i = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [2, 0, 1], [1, 2, 2], [1, 1, 2]])
    w = np.array([np.bincount(x, minlength=3) for x in i])
    d = np.array([p[:, k].sum(axis=1) / n[:, k].sum(axis=1) for k in i])
    center = p.sum(axis=1) / n.sum(axis=1)
    scale = d.std(axis=0, ddof=1)
    critical = np.quantile((abs(d - center) / scale).max(axis=1), 0.95)
    for ix in ([0, 1], [0, 1, 0], [1, 0]):
        observed, bands = joint(n[ix], p[ix], w, chunk=1)
        assert observed == pytest.approx(critical)
        np.testing.assert_allclose(bands["dispersion"], scale[ix])
        np.testing.assert_allclose(bands["joint_lo"], (center - critical * scale)[ix])
        np.testing.assert_allclose(bands["joint_hi"], (center + critical * scale)[ix])
        np.testing.assert_allclose(bands["point_lo"], np.quantile(d, 0.025, axis=0)[ix])


def test_missing_support_and_constant_paths_fail_closed():
    n = np.ones((1, 3))
    p = np.array([[1.0, 2.0, 3.0]])
    w = np.eye(3) * 3
    with pytest.raises(ValueError, match="support"):
        joint(n * np.array([1, 1, 0]), p, w)
    with pytest.raises(ValueError, match="dispersion"):
        joint(n, n, w)
    with pytest.raises(ValueError, match="calendar"):
        joint(n, p, w + 1)


def test_checks_count_signs_and_unique_profiles_separately():
    v = {
        k: np.array([1, 1, 1, -1])
        for k in (
            "net_bps",
            "point_lo",
            "joint_lo",
            "first_bps",
            "second_bps",
            "min_drop_day_bps",
            "min_drop_week_bps",
        )
    }
    v["joint_lo"][2] = 0
    x = totals(np.array([1, 1, 2, 3]), v, np.arange(4))
    assert x["profiles"] == x["positive"] == 3
    assert x["joint_profiles"] == x["all_profiles"] == 1
    assert x["positive_profiles"] == x["all_checks"] == 2
    assert x["point_positive"] == 3
