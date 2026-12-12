"""Aggregate shifted-grid forecasts on common slots and fills on each own calendar."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..execution.tape import AUGUST, SYMBOLS, read_columns
from ..models.holdout import read_json
from ..models.secondary import study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import day_blocks, interval
from .phase import OFFSETS, folder, load_day


def aligned(data):
    slots = None
    for offset, f in data.items():
        t = f["ts"] + offset
        if np.any(np.diff(t) <= 0) or np.any((t + 1) % 5000 != 0):
            raise ValueError("Invalid nominal slots")
        slots = t if slots is None else np.intersect1d(slots, t, assume_unique=True)
    if slots is None or not len(slots):
        raise ValueError("No common slots")
    return {
        offset: {
            k: arr[np.searchsorted(f["ts"], slots - offset)] for k, arr in f.items()
        }
        for offset, f in data.items()
    }


def one(f, control, h):
    p = f[f"p{h}"]
    y = f[f"y{h}"]
    weighted = f[f"weighted{h}"]
    p0 = control[f"p{h}"]
    a = f[f"trigger{h}"]
    b = control[f"trigger{h}"]
    if np.any(f["age"] < 0) or not np.isfinite([p, y, weighted, p0]).all():
        raise ValueError("Invalid common inputs")
    same = (a & b) & (np.sign(p) == np.sign(p0))
    return {
        "n": len(p),
        "sse": (p - y) @ (p - y),
        "zero": y @ y,
        "w_sse": (p - weighted) @ (p - weighted),
        "w_zero": weighted @ weighted,
        "naive_sse": (f["skew"] - y) @ (f["skew"] - y),
        "ic": np.corrcoef(y, p)[0, 1],
        "forecast_corr": np.corrcoef(p, p0)[0, 1],
        "age": f["age"].sum(),
        "triggers": a.sum(),
        "baseline": b.sum(),
        "same": same.sum(),
        "opposite": (a & b & ~same).sum(),
        "union": (a | b).sum(),
        "target_change": np.abs(weighted - y).sum(),
    }


def aggregate(records, weights):
    def total(k):
        return weights @ np.array([r[k] for r in records], float)

    def share(k, j):
        den = total(j)
        if np.any(den <= 0):
            raise ValueError(f"Empty {j}")
        return total(k) / den

    return {
        "rows": total("n"),
        "r2": 1 - share("sse", "zero"),
        "weighted_r2": 1 - share("w_sse", "w_zero"),
        "naive_r2": 1 - share("naive_sse", "zero"),
        "mean_ic": total("ic") / weights.sum(axis=1),
        "forecast_corr": total("forecast_corr") / weights.sum(axis=1),
        "age_ms": share("age", "n"),
        "triggers": total("triggers"),
        "same": total("same"),
        "opposite": total("opposite"),
        "same_of_baseline": share("same", "baseline"),
        "same_of_union": share("same", "union"),
        "target_change_bps": share("target_change", "n"),
    }


def pnl(records, weights):
    def total(k):
        return weights @ np.array([r[k] for r in records], float)

    count = total("fills")
    if np.any(count <= 0):
        raise ValueError("Empty replay")
    return {
        "rows": total("n"),
        "triggers": total("triggers"),
        "attempts": total("attempts"),
        "fills": count,
        "gross_bps": total("gross") / count,
        "net_bps": total("net") / count,
    }


def add_interval(row, key, estimates):
    row[key] = float(estimates[0])
    row[key + "_lo"], row[key + "_hi"] = interval(estimates[1:])


def summarize(root, symbol, weights):
    scores = {(o, h): [] for o in OFFSETS for h in (1, 60)}
    paths = {o: [] for o in OFFSETS}
    for day in AUGUST:
        receipt = load_day(root, symbol, day)
        data = {}
        for case in receipt["entries"]:
            o = case["offset"]
            paths[o].append(case)
            data[o] = read_columns(folder(root, symbol, day) / f"{o}.parquet")
            if len(data[o]["ts"]) != case["n"]:
                raise ValueError("Missing shifted predictions")
        z = aligned(data)
        for (o, h), group in scores.items():
            group.append(one(z[o], z[0], h))
    forecasts = []
    for h in (1, 60):
        baseline = aggregate(scores[0, h], weights)
        for o in OFFSETS:
            stats = aggregate(scores[o, h], weights)
            row = {
                "symbol": symbol,
                "h": h,
                "earlier_ms": o,
                **{k: float(v[0]) for k, v in stats.items()},
            }
            add_interval(row, "delta_r2", stats["r2"] - baseline["r2"])
            add_interval(row, "change_to_weighted", stats["weighted_r2"] - stats["r2"])
            forecasts.append(row)
    replay = []
    base = pnl(paths[0], weights)
    for o in OFFSETS:
        stats = pnl(paths[o], weights)
        row = {
            "symbol": symbol,
            "earlier_ms": o,
            **{k: float(v[0]) for k, v in stats.items()},
        }
        add_interval(row, "delta_net_bps", stats["net_bps"] - base["net_bps"])
        replay.append(row)
    return forecasts, replay


def run(root):
    _, protocol, *_ = study_lock(root)
    study = read_json(root / "august" / "verified" / "study.json")
    output = root / "diagnostics" / "phase"
    forecasts = []
    execution = []
    weights = np.vstack([np.ones(len(AUGUST)), day_blocks(len(AUGUST), protocol)])
    for s in SYMBOLS:
        a, b = summarize(root, s, weights)
        (anchor,) = [
            r
            for r in study["anchors"]
            if r["symbol"] == s and r["style"] == "taker" and r["h"] == 1
        ]
        np.testing.assert_allclose(
            [
                b[0][k]
                for k in ("triggers", "attempts", "fills", "gross_bps", "net_bps")
            ],
            [
                anchor[k]
                for k in ("triggers", "attempts", "filled", "gross_bps", "net_bps")
            ],
            atol=1e-11,
            rtol=0,
        )
        forecasts.extend(a)
        execution.extend(b)
    csv_file(output / "phase-scores.csv", forecasts)
    csv_file(output / "phase-execution.csv", execution)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
