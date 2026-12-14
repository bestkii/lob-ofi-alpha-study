from datetime import date

import numpy as np
import pytest

from lob_study.execution.tape import AUGUST
from lob_study.ingest.pipeline import midnight
from lob_study.models.calendar_check import DAY, folds, purge_check


def test_unique_fit_for_every_august_day():
    assert len(list(folds())) == 5
    for day in AUGUST:
        ((begin, cut, stop),) = [f for f in folds() if f[1] <= day < f[2]]
        assert cut - begin == 14 * DAY and stop - cut == 7 * DAY
        assert cut.weekday() == 0 and begin.weekday() == 0
    assert next(folds()) == (date(2025, 7, 14), date(2025, 7, 28), date(2025, 8, 4))


def test_purge_before_any_fit():
    start, cut, _ = next(folds())
    times = np.array([midnight(start + DAY * k) + 3604999 for k in range(14)])
    purge_check(times, start, cut)
    with pytest.raises(ValueError):
        purge_check(times[1:], start, cut)
    times[-1] = midnight(cut) - 300000
    with pytest.raises(ValueError):
        purge_check(times, start, cut)
    times[-1] -= 1
    purge_check(times, start, cut)
