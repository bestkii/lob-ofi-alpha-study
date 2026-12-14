import zipfile

import pytest

from lob_study.reporting.evidence import archive


def test_reproducible_evidence(tmp_path):
    dest = tmp_path / "check.zip"
    payload = {"daily/a.csv": b"123", "model.md": b"ok"}
    before = archive(dest, payload)
    assert archive(dest, dict(reversed(list(payload.items())))) == before
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist()) == 3
    with pytest.raises(ValueError):
        archive(dest, {"../a.txt": b""})
