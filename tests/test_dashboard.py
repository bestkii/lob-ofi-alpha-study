import csv
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from lob_study.features.causality import PROBE
from lob_study.reporting.dashboard import HEADERS, csv_row, export, render

TEMPLATE = Path(__file__).parents[1] / "report/dashboard.zh.html"


def day():
    return {
        "day": "2025-06-03",
        "inputs": {"a": 1},
        "outputs": {"b": 2},
        "opening_invalid_seconds": 0,
        "review": ["long_gaps", "stale_ms"],
        "book": {
            "events": 10,
            "invalid_seconds": 1,
            "spacing_ms": {"p100": 2500},
            "stale_ms": 500,
            "long_gaps": 1,
            "latency_ms": {"p50": 2, "p95": 6, "p99": 10},
            "outside_day": 6,
            "crossed": 0,
            "update_id_breaks": 0,
            "empty_minutes": 0,
        },
        "trades": {
            "events": 25,
            "volume_base": 200.0,
            "rpi_share_by_count": 0.04,
            "rpi_share_by_volume": 0.12345,
            "empty_minutes": 0,
        },
        "reference": {"boundary_matches": True},
    }


def test_daily_csv_units_and_flags():
    row = dict(zip(HEADERS, csv_row(day()), strict=True))
    assert row["rpi_volume_pct"] == 12.345 and row["rpi_count_pct"] == 4
    assert row["stale_ms"] == 500 and row["review_flags"] == "long_gaps|stale_ms"


def test_refuse_old_probe_and_bad_data():
    result = {"days": [day()], "summary": {}}
    with pytest.raises(ValueError, match="matching"):
        render(result, {"probe": "old"}, "/*AUDIT_DATA*/")
    with pytest.raises(ValueError, match="matching"):
        render(result, {"probe": PROBE, "outputs": {}}, "/*AUDIT_DATA*/")


def test_reject_incomplete_export(tmp_path):
    (tmp_path / "btc-development.json").write_text('{"days":[]}', encoding="utf8")
    (tmp_path / "causality.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="complete"):
        export(tmp_path, tmp_path, TEMPLATE)
    assert not list(tmp_path.glob("*.html"))


def test_template_contains_only_inline_aggregates(tmp_path):
    daily = {**day(), "interruptions": []}
    result = {
        "days": [
            {
                **daily,
                "symbol": "BTCUSDT",
                "day": str(date(2025, 6, 1) + timedelta(days=i)),
            }
            for i in range(61)
        ],
        "summary": {"days": 61},
    }
    gate = {
        "probe": PROBE,
        "inputs": daily["inputs"],
        "outputs": daily["outputs"],
        "checks": {},
    }
    (tmp_path / "btc-development.json").write_text(json.dumps(result), encoding="utf8")
    (tmp_path / "causality.json").write_text(json.dumps(gate), encoding="utf8")
    (tmp_path / "exclusions.csv").write_text("first,last\n", encoding="utf8")
    export(tmp_path, tmp_path, TEMPLATE)
    content = (tmp_path / "BTC-audit.html").read_text(encoding="utf8")
    assert "/*AUDIT_DATA*/" not in content and '"inputs":' not in content
    assert "<script src" not in content and "fetch(" not in content
    with (tmp_path / "BTC-daily.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 61
