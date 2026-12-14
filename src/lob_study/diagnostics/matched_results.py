"""Use paired calendar draws to compare the same-lag and mismatched models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..ingest.bybit_downloader import sha256
from ..models.holdout import read_json
from ..models.secondary import study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import interval
from . import matched
from .controls import aggregate, weights


def compare(raw, draws, sample):
    lookup = {}
    for r in raw:
        key = tuple(r[k] for k in ("period", "h", "kind", "fit_lag", "eval_lag"))
        if key in lookup:
            raise ValueError("Duplicate matched forecast")
        lookup[key] = np.array(r[sample])
    stats = {k: aggregate(draws, x) for k, x in lookup.items()}
    out = []
    contrasts = []
    for key, vals in stats.items():
        period, h, method, train, test = key
        book_key = (period, h, "book", 0, 0)
        base = stats[book_key]
        np.testing.assert_array_equal(lookup[key][:, :2], lookup[book_key][:, :2])
        delta = vals["r2"] - base["r2"]
        low, high = interval(delta[1:])
        out.append(
            {
                "period": period,
                "h": h,
                "kind": method,
                "fit_lag_ms": train,
                "eval_lag_ms": test,
                "sample": sample,
                "n": vals["n"],
                "r2": float(vals["r2"][0]),
                "ic": float(vals["ic"][0]),
                "vs_book_r2": float(delta[0]),
                "lo": low,
                "hi": high,
                "better_days": int(np.sum(lookup[key][:, 2] < lookup[book_key][:, 2])),
            }
        )
        if train == test and method in ("all", "non_rpi"):
            stale = stats[period, h, method, 0, test]
            start = stats[period, h, method, 0, 0]
            changes = {
                "matched_minus_zero_fit": vals["r2"] - stale["r2"],
                "matched_minus_fresh": vals["r2"] - start["r2"],
                "zero_fit_minus_fresh": stale["r2"] - start["r2"],
            }
            row = {
                "period": period,
                "h": h,
                "kind": method,
                "delay_ms": test,
                "sample": sample,
            }
            for k, change in changes.items():
                row[k] = float(change[0])
                row[k + "_lo"], row[k + "_hi"] = interval(change[1:])
            contrasts.append(row)
    return out, contrasts


def run(root):
    _, protocol, *_ = study_lock(root)
    folder = root / "diagnostics" / "matched"
    evidence = read_json(folder / "matched.json")
    if evidence["tag"] != {
        "available": sha256(root / "diagnostics" / "available" / "manifest.json"),
        "code": sha256(Path(matched.__file__)),
    }:
        raise ValueError("Refit provenance mismatch")
    draws = weights(31, protocol)
    rows = []
    pairs = []
    for sample in ("full", "disjoint"):
        a, b = compare(evidence["rows"], draws, sample)
        rows.extend(a)
        pairs.extend(b)
    if len(rows) != 282 or len(pairs) != 72:
        raise ValueError("Missing matched comparisons")
    csv_file(folder / "refit.csv", rows)
    csv_file(folder / "refit-pairs.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
