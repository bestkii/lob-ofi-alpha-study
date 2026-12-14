import numpy as np
import pytest

from lob_study.models.dataset import DATES, eligibility, forward


def test_interval_is_inclusive_and_invalid_must_be_excluded():
    ts = np.arange(10) * 1000 + 999
    valid = np.ones(10, dtype=bool)
    valid[4] = False
    np.testing.assert_array_equal(
        np.flatnonzero(eligibility(ts, valid, [[3999, 5999]])), [0, 1, 2, 6, 7, 8, 9]
    )
    with pytest.raises(ValueError):
        eligibility(ts, valid, [[5000, 6000]])


def test_day_local_log_return():
    prices = np.array([97.0, 100.0, 102.0, 110.0])
    assert forward(prices, np.array([1]), 2)[0] == pytest.approx(10000 * np.log(1.1))
    with pytest.raises(ValueError):
        forward(prices, np.array([2]), 2)
    assert len(DATES) == 61 and str(DATES[-1]) == "2025-07-31"
