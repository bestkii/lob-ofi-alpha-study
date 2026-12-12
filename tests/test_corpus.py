from datetime import date

import pytest

from lob_study.reporting.corpus import inspect_ids


@pytest.mark.parametrize(
    "ids", ["1,100\n2,800\n", "1,100\n3,800\n", "11,100\n12,800\n", "1,800\n2,100\n"]
)
def test_local_ids_and_midnight_times(tmp_path, ids):
    path = tmp_path / "test.csv"
    path.write_text("id,timestamp\n" + ids, encoding="utf8")
    day = date(1970, 1, 1)
    if ids == "1,100\n2,800\n":
        assert inspect_ids(path, day, 2) == (1, 2, 100, 86399200)
    else:
        with pytest.raises(ValueError):
            inspect_ids(path, day, 2)
