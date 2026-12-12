from datetime import date

import numpy as np
import pytest

from lob_study.models.train import DATES, ridge_fit, schedules


def test_validation_sessions_have_no_training_overlap():
    for mode in ("static", "weekly"):
        seen = []
        for begin, cut, stop in schedules(mode):
            assert begin < cut < stop
            if mode == "weekly":
                assert (cut - begin).days == 14
                assert cut.weekday() == 0 or cut == date(2025, 7, 1)
            seen.extend(d for d in DATES if cut <= d < stop)
        assert seen == DATES[30:]
    with pytest.raises(ValueError):
        schedules("august")


def test_ridge_zero_variance_and_inverse_transform():
    x = np.array([[1.0, 3], [2, 3], [3, 3]])
    y = np.array([[1.0, -1], [3, -2], [5, -3]])
    ((w, b),) = ridge_fit(x, y, [1.0])
    np.testing.assert_allclose(x @ w + b, [[2, -1.5], [3, -2], [4, -2.5]])
    np.testing.assert_array_equal(w[1], [0, 0])
