"""Sample direct event slices for every asset-day. No research package imports."""

from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq


def tape(folder, symbol, day):
    if day.startswith("2025-08-"):
        path = folder / "execution" / "events" / symbol / day / "prints.parquet"
        q = pq.ParquetFile(path).read(columns=["buy", "timestamp", "size", "rpi"])
        t, qb, size, rpi = (
            q[k].to_numpy() for k in ("timestamp", "buy", "size", "rpi")
        )
    else:
        directory = folder / "parquet" / f"symbol={symbol}" / f"date={day}"
        source = json.loads((directory / "manifest.json").read_text(encoding="utf8"))[
            "inputs"
        ]["spot_trades"]
        path = folder / "raw_cache" / symbol / Path(source["url"]).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("Archive digest")
        raw = pc.read_csv(
            path,
            read_options=pc.ReadOptions(use_threads=False),
            convert_options=pc.ConvertOptions(
                include_columns=["timestamp", "volume", "side", "rpi"],
                column_types={"volume": pa.float64()},
            ),
        )
        t, size, side, rpi = (
            raw[k].to_numpy() for k in ("timestamp", "volume", "side", "rpi")
        )
        qb = side == "buy"
    return t, qb, size, rpi.astype(bool)


def direct(t, buy, quantity, rpi, cutoff):
    end = bisect_right(t, cutoff)
    hour = bisect_right(t, cutoff - 3600000)
    result = {}
    for prefix in ("all_", "ex_"):
        keep = ~rpi[hour:end] if prefix == "ex_" else np.ones(end - hour, dtype=bool)
        denom = quantity[hour:end][keep].sum()
        for seconds in (1, 5, 20, 60):
            start = bisect_right(t, cutoff - 1000 * seconds)
            mask = keep[start - hour :]
            selected = quantity[start:end][mask]
            sides = buy[start:end][mask]
            b = selected[sides].sum()
            s = selected[~sides].sum()
            expected = denom * (seconds / 3600)
            result[f"{prefix}tfi_{seconds}s"] = (b - s) / (b + s) if b + s else 0
            result[f"{prefix}log_intensity_{seconds}s"] = np.log(
                (1 + b + s) / (1 + expected)
            )
            if prefix == "all_":
                result[f"unit_activity_{seconds}s"] = (
                    np.log((expected + b + s) / (2 * expected)) if expected else 0.0
                )
    return result


def verify(job):
    root, row = job
    path = root / "diagnostics" / "available" / row["key"]
    symbol = "ETHUSDT" if path.parent.name == "august_eth" else "BTCUSDT"
    t, buy, quantity, rpi = tape(root, symbol, path.stem)
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Design matrix digest")
    x = pq.ParquetFile(path).read(use_threads=False)
    idx = np.linspace(0, len(x) - 1, 41, dtype=int)
    cols = {k: x[k].to_numpy()[idx] for k in x.column_names}
    count = 0
    max_error = 0.0
    for i, ts in enumerate(cols["ts"]):
        for lag in (0, 200, 1000):
            measured = direct(t, buy, quantity, rpi, ts - lag)
            for name, v in measured.items():
                stored = cols[f"d{lag}_{name}"][i]
                err = abs(float(stored) - v)
                if err > 1e-7 * max(1, abs(v)):
                    raise AssertionError((row["key"], name, err))
                max_error = max(err, max_error)
                count += 1
    return count, max_error


def run(root, jobs):
    source = root / "diagnostics" / "available" / "manifest.json"
    rows = json.loads(source.read_text(encoding="utf8"))["files"]
    if len({r["key"] for r in rows}) != len(rows) or len(rows) != 123:
        raise ValueError("Expected 123 unique inputs")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        checked = list(pool.map(verify, [(root, r) for r in rows]))
    print(
        "Direct slice comparisons",
        sum(n for n, _ in checked),
        "largest absolute discrepancy",
        max(e for _, e in checked),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
