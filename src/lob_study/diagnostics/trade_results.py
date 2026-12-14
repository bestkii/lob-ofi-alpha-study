"""Paired contrasts of held-fixed book and archive-time trade scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..execution.tape import AUGUST, SYMBOLS
from ..ingest.bybit_downloader import sha256
from ..models.dataset import HORIZONS
from ..models.holdout import read_json
from ..models.secondary import study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import interval
from .controls import aggregate, weights
from .trade_clock import identity
from .volume_tape import DELAYS


def evidence(folder, symbol):
    manifest = read_json(folder / "manifest.json")
    if manifest["id"] != identity():
        raise ValueError("Trade study changed")
    records = {}
    numeric = {}
    errors = {"tfi": 0.0, "log_intensity": 0.0}
    for day in AUGUST:
        part = f"{symbol}/{day}.json"
        path = folder / part
        if sha256(path) != manifest["days"][part]:
            raise ValueError("Trade partition changed")
        item = read_json(path)
        if item["tag"]["symbol"] != symbol or item["tag"]["day"] != str(day):
            raise ValueError("Mismatched trade evidence")
        for k, previous in errors.items():
            errors[k] = max(
                previous, max(v for key, v in item["errors"].items() if k in key)
            )
        for row in item["numeric"]:
            numeric.setdefault((row["model"], row["h"]), []).append(row)
        for row in item["rows"]:
            k = (row["model"], row["h"], row["method"], row["delay_ms"])
            records.setdefault(k, []).append(row)
    if (
        len(records) != 66
        or len(numeric) != 12
        or any(
            len(rows) != len(AUGUST) for rows in [*records.values(), *numeric.values()]
        )
    ):
        raise ValueError("Incomplete delay paths")
    return records, numeric, errors


def compare(rows, w, which):
    values = {k: np.asarray([d[which] for d in v]) for k, v in rows.items()}
    scores = {k: aggregate(w, v) for k, v in values.items()}
    output = []
    for key, draw in scores.items():
        name, h, method, delay = key
        ctrl = ("gb_book", h, "book", 0)
        origin = (name, h, "event", 0) if method == "event" else key
        np.testing.assert_array_equal(values[key][:, :2], values[ctrl][:, :2])
        row = {
            "h": h,
            "sample": which,
            "model": name,
            "method": method,
            "delay_ms": delay,
            "n": draw["n"],
            "better_days": int(
                np.count_nonzero(values[key][:, 2] < values[ctrl][:, 2])
            ),
        }
        for k in ("r2", "ic"):
            row[k] = float(draw[k][0])
            for label, reference in (("book", ctrl), ("zero_delay", origin)):
                d = draw[k] - scores[reference][k]
                field = f"vs_{label}_{k}"
                row[field] = float(d[0])
                row[field + "_lo"], row[field + "_hi"] = interval(d[1:])
        output.append(row)
    return output, scores


def numeric_table(records, numeric, errors):
    result = []
    for (model, h), rows in numeric.items():
        n = sum(r["daily"][0] for r in records[model, h, "event", 0])
        result.append(
            {
                "model": model,
                "h": h,
                "n": int(n),
                "changed": sum(r["changed"] for r in rows),
                "max_abs_prediction_bps": max(r["max_abs_bps"] for r in rows),
                "mean_abs_prediction_bps": sum(r["sum_abs_bps"] for r in rows) / n,
                "max_abs_tfi_error": errors["tfi"],
                "max_abs_intensity_error": errors["log_intensity"],
            }
        )
    return result


def contrasts(scores, sample):
    result = []
    for h in HORIZONS:
        for lag in DELAYS if h in (1, 60) else (0,):
            first = scores["gb4", h, "event", lag]
            excluded = scores["gb4_ex", h, "event", lag]
            delta = excluded["r2"] - first["r2"]
            lo, hi = interval(delta[1:])
            result.append(
                {
                    "h": h,
                    "sample": sample,
                    "delay_ms": lag,
                    "excluding_minus_all_r2": float(delta[0]),
                    "lo": lo,
                    "hi": hi,
                }
            )
    return result


def run(root):
    _, protocol, *_ = study_lock(root)
    info = read_json(root / "august" / "verified" / "study.json")
    folder = root / "diagnostics" / "trade-flow"
    w = weights(len(AUGUST), protocol)
    scores, precision, retail = [], [], []
    for s in SYMBOLS:
        records, numeric, errors = evidence(folder, s)
        precision.extend(
            {"symbol": s, **r} for r in numeric_table(records, numeric, errors)
        )
        for sample in ("daily", "disjoint"):
            rows, draws = compare(records, w, sample)
            for h in (1, 60):
                (forecast,) = [
                    r for r in info["forecasts"] if r["symbol"] == s and r["h"] == h
                ]
                ref = forecast["base" if sample == "daily" else "nonoverlap"]
                control = draws["gb_book", h, "book", 0]
                np.testing.assert_allclose(
                    [control["n"], control["r2"][0], control["ic"][0]],
                    [ref["n"], ref["r2"], ref["mean_daily_ic"]],
                    rtol=0,
                    atol=1e-12,
                )
            scores.extend({"symbol": s, **r} for r in rows)
            retail.extend({"symbol": s, **r} for r in contrasts(draws, sample))
    csv_file(folder / "trade-clock.csv", scores)
    csv_file(folder / "trade-precision.csv", precision)
    csv_file(folder / "trade-rpi.csv", retail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
