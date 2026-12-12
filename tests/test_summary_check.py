import csv
from pathlib import Path

import pytest

from lob_study.reporting.summary_check import (
    COUNTS,
    check,
    fee_checks,
    forecast_tables,
    index,
    inference,
    phases,
    primary,
    read,
    size_checks,
    trade_controls,
    trading,
    training_checks,
)

ROOT = Path(__file__).resolve().parents[1] / "report" / "results"


def test_aggregate_evidence_is_consistent():
    assert check(ROOT) == sum(COUNTS.values())


def test_rejects_duplicate_missing_or_nonfinite_records(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        index([{"id": 1}, {"id": 1}], "id")
    for txt in ["a,a\n1,1\n", "a,b\n3\n", "a,b\nnan,2\n", "a,b\n3,4,5\n", "a,b\n3,4\n"]:
        (tmp_path / "clock.csv").write_text(txt, encoding="utf8")
        with pytest.raises(ValueError):
            read(tmp_path, "clock")


@pytest.fixture(scope="module")
def tables():
    return {name: read(ROOT, name) for name in COUNTS}


@pytest.mark.parametrize(
    ("file", "column", "new_value"),
    [
        ("fees", "net_bps", 3.0),
        ("execution", "taken_rate", 1.25),
        ("deciles", "n", 0),
        ("latency", "paired_delta_bps", 10),
        ("partial", "size", 0),
        ("support", "full", 0),
        ("forecast-daily", "r2", -1),
        ("uncertainty", "estimate", 9),
        ("scale", "delta_ic", 1),
        ("phase-scores", "delta_r2", 1),
        ("trade-clock", "vs_book_r2", -1),
        ("refit", "vs_book_r2", -1),
        ("refit-pairs", "matched_minus_fresh", 2),
        ("nested", "r2", 0.99),
        ("training-inputs", "changed_at_zero", -3),
        ("size-effects", "timing_bps", 0.01),
        ("size-effects", "fills", 5),
        ("size-depth", "available_usdt", -1),
        ("fee-bands", "joint_hi", 5),
        ("fee-bands", "days_with_fills", 99),
        ("fee-panels", "positive_profiles", 88),
        ("fee-blocks", "profiles", 4001),
        ("prefix-cuts", "leak_caught", 0),
        ("prefix-days", "changed_suffix_columns", 67),
        ("ofi-inputs", "at_zero", -1),
        ("ofi-precision", "lost", 2),
    ],
)
def test_corrupted_copy_rejected(tmp_path, tables, file, column, new_value):
    rows = [dict(r) for r in tables[file]]
    rows[0][column] = new_value
    with (tmp_path / f"{file}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    changed = {**tables, file: read(tmp_path, file)}
    with pytest.raises(ValueError, match="invariant"):
        paths = primary(changed)
        stats = forecast_tables(changed, paths)
        trading(changed, paths)
        inference(changed, paths, stats)
        phases(changed, paths, stats)
        trade_controls(changed, stats)
        size_checks(changed, paths)
        fee_checks(changed, paths)
        training_checks(changed)


def test_unresolved_is_never_a_zero(tables):
    changed = {**tables, "fees": [dict(r) for r in tables["fees"]]}
    missing = next(r for r in changed["fees"] if r["status"] == "unresolved")
    missing["net_bps"] = 0
    with pytest.raises(ValueError, match="invariant"):
        primary(changed)
