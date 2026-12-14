"""Build lagged trade inputs for paired fits on existing BTC and ETH calendars."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..execution.grid import verify_source
from ..execution.tape import (
    AUGUST,
    archive_prints,
    event_path,
    read_columns,
    save_columns,
)
from ..ingest.bybit_downloader import sha256, write_json
from ..ingest.pipeline import midnight, partition
from ..models.dataset import DATES
from ..models.holdout import read_json
from ..models.secondary import STUDY_SHA, checked_table
from . import volume_tape
from .trade_clock import sources
from .volume_tape import HOUR, WINDOWS, VolumeTape

LAGS = (0, 200, 1000)
PERIODS = {
    "june_btc": ("BTCUSDT", DATES[:30]),
    "july_btc": ("BTCUSDT", DATES[30:]),
    "august_btc": ("BTCUSDT", AUGUST),
    "august_eth": ("ETHUSDT", AUGUST),
}


def dimensionless(total, hour, w):
    """Neutral for zero activity. Invariant under any common positive unit conversion."""
    if w <= 0 or np.any(total < 0) or np.any(hour < total):
        raise ValueError("Inconsistent volumes")
    relative = np.divide(
        total * 3600.0, hour.astype(float) * w, out=np.ones(len(total)), where=hour > 0
    )
    return np.log1p(relative) - np.log(2.0)


def extensions(tape, t, lag):
    extra = tape.features(t, lag)
    ts = t - lag
    total = tape.prefix[False][0]
    end = total[tape.indices(ts)]
    hour = end - total[tape.indices(ts - HOUR)]
    for w in WINDOWS:
        amount = end - total[tape.indices(ts - w * 1000)]
        extra[f"unit_activity_{w}s"] = dimensionless(amount, hour, w)
    return extra


def identity():
    return {
        "study": STUDY_SHA,
        "code": sha256(Path(__file__)),
        "volume": sha256(Path(volume_tape.__file__)),
    }


def work_items(root, run):
    meta = read_json(run / "identity.json")
    parent = root / "week2" / "panel" / meta["panel"][:16]
    if sha256(parent / "manifest.json") != meta["manifest"]:
        raise ValueError("Original panel changed")
    original = read_json(parent / "manifest.json")["records"]
    daily = {r["day"]: r["sha256"] for r in original}
    return [
        (root, period, symbol, d, parent, daily.get(str(d)))
        for period, (symbol, dates) in PERIODS.items()
        for d in dates
    ]


def compute(job):
    root, period, symbol, d, panel, expected = job
    source = partition(root, symbol, d)
    meta = read_json(source / "manifest.json")
    trades = source / "trades.parquet"
    if sha256(trades) != meta["outputs"]["trades.parquet"]["sha256"]:
        raise ValueError("Trade grid changed")
    grid = read_columns(trades)
    if d in DATES:
        day = panel / f"{d}.parquet"
        if symbol != "BTCUSDT" or sha256(day) != expected:
            raise ValueError("Training or development rows changed")
        t = read_columns(day, ["ts"])["ts"]
        raw = meta["inputs"]["spot_trades"]
        location = root / "raw_cache" / symbol / Path(raw["url"]).name
        if sha256(location) != raw["sha256"]:
            raise ValueError("Print archive changed")
        prints = archive_prints(location, midnight(d), grid)
    else:
        verify_source(root, symbol, d)
        t = checked_table(root, symbol, d)["ts"]
        prints = read_columns(event_path(root, symbol, d) / "prints.parquet")
    if (
        np.any(np.diff(t) <= 0)
        or np.any((t + 1) % 5000 != 0)
        or t[-1] + 60000 >= midnight(d) + 86400000
    ):
        raise ValueError("Unexpected evaluation times")
    tape = VolumeTape(prints, midnight(d))
    tape.reconcile(grid)
    out = {"ts": t}
    for lag in LAGS:
        x = extensions(tape, t, lag)
        for k, v in x.items():
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite volume input")
            out[f"d{lag}_{k}"] = v.astype(np.float32)
    name = f"{period}/{d}.parquet"
    digest = save_columns(root / "diagnostics" / "available" / name, out)
    return {
        "key": name,
        "sha256": digest,
        "rows": len(t),
        "prints": len(prints["timestamp"]),
    }


def run(root, jobs):
    _, model_run, _ = sources(root)
    work = work_items(root, model_run)
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for r in pool.map(compute, work):
            results.append(r)
            if len(results) % 10 == 0:
                print(len(results), "days", flush=True)
    if len(results) != 123 or sum(r["prints"] for r in results) != 89_140_565:
        raise ValueError("Missing trades")
    write_json(
        root / "diagnostics" / "available" / "manifest.json",
        {"id": identity(), "files": results},
    )
    print("Verified", len(results), "days", sum(r["rows"] for r in results), "rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
