"""Forward-only scale diagnostic, stale inputs and intentionally misaligned controls."""

from __future__ import annotations

import argparse
from functools import reduce
from pathlib import Path

import numpy as np

from ..execution.grid import verify_source
from ..execution.tape import AUGUST, SYMBOLS, read_columns
from ..models.secondary import study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import day_blocks, interval

DAY = 86400000
LAGS = (0, 5, 60, 300)
HISTORY = 7


def score(p, y):
    if len(p) < 2 or not np.isfinite([p, y]).all():
        raise ValueError("Invalid group")
    ic = np.corrcoef(p, y)[0, 1]
    if not np.isfinite(ic):
        raise ValueError("Constant output")
    residual = p - y
    return np.array([len(y), y @ y, residual @ residual, ic])


def aggregate(weights, records):
    draws = weights @ np.array(records)
    if np.any(draws[:, 1] <= 0):
        raise ValueError("No target variation")
    return {
        "n": int(draws[0, 0]),
        "r2": 1 - draws[:, 2] / draws[:, 1],
        "ic": draws[:, 3] / weights.sum(axis=1),
    }


def comparisons(records, weights, base, field):
    original = aggregate(weights, records[base])
    rows = []
    for key, days in records.items():
        draws = aggregate(weights, days)
        if draws["n"] != original["n"]:
            raise ValueError("Unequal samples")
        row = {field: key, "n": draws["n"]}
        for k in ("r2", "ic"):
            diff = draws[k] - original[k]
            row[k] = float(draws[k][0])
            row["delta_" + k] = float(diff[0])
            row["delta_" + k + "_lo"], row["delta_" + k + "_hi"] = interval(diff[1:])
        rows.append(row)
    return rows


def weights(n, protocol):
    return np.vstack([np.ones(n), day_blocks(n, protocol)])


def history(sample, h, window=HISTORY):
    """No day may use a label realized on or after its own first millisecond."""
    pairs = []
    for f in sample:
        p, y = f[f"p{h}"], f[f"y{h}"]
        t = f["ts"]
        start = (t[0] // DAY) * DAY
        if np.any(np.diff(t) <= 0) or t[-1] + h * 1000 >= start + DAY:
            raise ValueError("Label crosses day boundary")
        if pairs and pairs[-1][0] + DAY != start:
            raise ValueError("Missing history day")
        pairs.append((start, p @ y, p @ p))
    coeff = np.full(len(sample), np.nan)
    for i in range(window, len(sample)):
        prior = pairs[i - window : i]
        if sum(r[2] for r in prior) <= 0:
            raise ValueError("Unidentified coefficient")
        coeff[i] = sum(r[1] for r in prior) / sum(r[2] for r in prior)
    return coeff


def rescale(sample, btc, h, protocol, same_asset):
    n = len(sample)
    own = history(sample, h)
    betas = {"frozen": np.ones(n), "previous_btc": btc}
    if not same_asset:
        betas["previous_asset"] = own
    fit_rows = []
    for k, v in betas.items():
        if k == "frozen":
            continue
        for i in range(HISTORY, n):
            fit_rows.append(
                {
                    "method": k,
                    "from_day": str(AUGUST[i - HISTORY]),
                    "through_day": str(AUGUST[i - 1]),
                    "score_day": str(AUGUST[i]),
                    "multiplier": float(v[i]),
                }
            )
    findings = []
    for group in ("all", "trigger", "nonoverlap") if h == 60 else ("all", "trigger"):
        paths = {k: [] for k in betas}
        for j in range(HISTORY, n):
            f = sample[j]
            keep = np.ones(len(f["ts"]), bool)
            if group == "trigger":
                keep = f[f"trigger{h}"]
            elif group == "nonoverlap":
                keep = (f["ts"] + 1) % (h * 1000) == 0
            p, y = f[f"p{h}"][keep], f[f"y{h}"][keep]
            for name, coeff in betas.items():
                paths[name].append(score(coeff[j] * p, y))
        result = comparisons(paths, weights(n - HISTORY, protocol), "frozen", "method")
        findings.extend({"group": group, **v} for v in result)
    return findings, fit_rows


def lag_slots(ts, lags=LAGS):
    if np.any(np.diff(ts) <= 0) or min(lags) < 0 or ts[-1] // DAY != ts[0] // DAY:
        raise ValueError("Expected a single ordered day")
    common = reduce(np.intersect1d, [ts + lag * 1000 for lag in lags])
    if not len(common):
        raise ValueError("No common lag slots")
    return {lag: np.searchsorted(ts, common - lag * 1000) for lag in lags}


def lagged(sample, h, protocol):
    records = {lag: [] for lag in LAGS}
    for f in sample:
        ix = lag_slots(f["ts"])
        y = f[f"y{h}"][ix[0]]
        for lag, index in ix.items():
            records[lag].append(score(f[f"p{h}"][index], y))
    return comparisons(records, weights(len(sample), protocol), 0, "stale_s")


def calendar(sample, h):
    times = [f["ts"] % DAY for f in sample]
    common = reduce(np.intersect1d, times)
    if not len(common) or any(np.any(np.diff(t) <= 0) for t in times):
        raise ValueError("Missing or nonmonotonic slots")
    p, y = (
        np.vstack(
            [
                f[key][np.searchsorted(t, common)]
                for t, f in zip(times, sample, strict=True)
            ]
        )
        for key in (f"p{h}", f"y{h}")
    )
    if not np.isfinite([p, y]).all() or np.any(p == 0):
        raise ValueError("Sign control needs nonzero predictions")

    def centered(values):
        v = values - values.mean(axis=1, keepdims=True)
        scale = np.linalg.norm(v, axis=1, keepdims=True)
        if np.any(scale == 0):
            raise ValueError("Constant daily input")
        return v / scale

    normalized_y = centered(y)
    denom = np.sum(y * y)
    rows = []
    for step in range(len(sample)):
        alt = np.roll(p, step, axis=0)
        variants = {"whole": alt, "sign_only": np.copysign(np.abs(p), alt)}
        for mode, x in variants.items():
            ic = float((centered(x) * normalized_y).sum(axis=1).mean())
            rows.append(
                {
                    "mode": mode,
                    "rotation_days": step,
                    "n": int(p.size),
                    "r2": float(1 - np.sum((x - y) ** 2) / denom),
                    "ic": ic,
                }
            )
    return rows


def run(root):
    _, protocol, *_ = study_lock(root)
    scales, slopes, stale, rotations = [], [], [], []
    btc = {}
    for symbol in SYMBOLS:
        days = []
        for day in AUGUST:
            verify_source(root, symbol, day)
            days.append(
                read_columns(root / "august" / "forecasts" / symbol / f"{day}.parquet")
            )
        for h in (1, 60):
            key = {"symbol": symbol, "h": h}
            if symbol == "BTCUSDT":
                btc[h] = history(days, h)
            res, fit = rescale(days, btc[h], h, protocol, symbol == "BTCUSDT")
            for dest, rows in [
                (scales, res),
                (slopes, fit),
                (stale, lagged(days, h, protocol)),
                (rotations, calendar(days, h)),
            ]:
                dest.extend({**key, **r} for r in rows)
    target = root / "diagnostics" / "controls"
    for name, rows in [
        ("scale", scales),
        ("multipliers", slopes),
        ("stale", stale),
        ("rotations", rotations),
    ]:
        csv_file(target / f"{name}.csv", rows)
    print("Compared 24 calibration days and 31 rotation and lag days")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
