from pathlib import Path

import pytest

from lob_study.reporting.diagnostic_view import build, render, sanitize


def test_offline_view_built_only_from_checked_release():
    root = Path(__file__).resolve().parents[1] / "report"
    html = build(root / "results", root / "diagnostics.zh.html")
    assert html == (root / "results" / "diagnostics.html").read_text(encoding="utf8")
    assert "/*DATASET*/" not in html and "default-src 'none'" in html
    assert "https://" not in html and "http://" not in html
    assert '"phase-scores":' in html
    assert '"size-effects":' in html and '"size-depth":' in html
    assert '"fee-panels":' in html and '"fee-blocks":' in html
    assert '"fee-bands":' not in html
    assert "<script src=" not in html


@pytest.mark.parametrize(
    "bad",
    [
        {"rule": "</script>"},
        {"price": 1.0},
        {"ts": 1},
        {"raw": "hidden"},
        {"name<": "ok"},
    ],
)
def test_unsafe_diagnostic_input_rejected(bad):
    with pytest.raises(ValueError):
        sanitize([bad])
    with pytest.raises(ValueError, match="Incomplete"):
        render("/*DATASET*/", {})
