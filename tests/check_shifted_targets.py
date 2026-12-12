"""Direct tape-to-endpoint audit and independent cash accounting for shifted grids."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_execution_paths import load
from check_trade_sensitivity import active, close


def endpoints(book, times):
    indices = np.searchsorted(book["ts"], times, side="right") - 1
    lag = times - book["ts"][indices]
    if (
        np.any(indices < 0)
        or not np.all(book["valid"][indices])
        or not np.all((lag >= 0) & (lag <= 2000))
    ):
        raise ValueError("Missing as-of endpoint")
    b, a = book["bid_px_1"][indices], book["ask_px_1"][indices]
    qb, qa = book["bid_qty_1"][indices], book["ask_qty_1"][indices]
    mid = 0.5 * (b + a)
    return mid, mid + 0.5 * (a - b) * (qb - qa) / (qb + qa), lag


def check(item):
    root, symbol, day = item
    dest = root / "diagnostics" / "phase" / symbol / day
    record = json.loads((dest / "receipt.json").read_text(encoding="utf8"))
    book = load(root / "execution" / "events" / symbol / day / "quotes.parquet")
    rows = attempts = fills = 0
    for r in record["entries"]:
        offset = r["offset"]
        f = load(dest / f"{offset}.parquet")
        ts = f["ts"]
        if not np.all((ts + offset + 1) % 5000 == 0):
            raise ValueError("Wrong grid phase")
        mid, weighted, age = endpoints(book, ts)
        np.testing.assert_array_equal(age, f["age"])
        for h in (1, 60):
            end, weight_end, _ = endpoints(book, ts + h * 1000)
            np.testing.assert_allclose(
                f[f"y{h}"], 1e4 * np.log(end / mid), rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                f[f"weighted{h}"],
                1e4 * np.log(weight_end / weighted),
                rtol=0,
                atol=1e-10,
            )
        n, pnl = active(book, f, "asof", 200)
        if n != r["attempts"] or len(pnl) != r["fills"]:
            raise ValueError("Order count changed")
        close(math.fsum(pnl.values()), r["net"])
        rows += len(ts)
        attempts += n
        fills += len(pnl)
    if [r["offset"] for r in record["entries"]] != [0, 50, 100, 150, 200, 500, 750]:
        raise ValueError("Incomplete phase comparison")
    return rows, attempts, fills


def run(root, jobs):
    work = [
        (root, s, f"2025-08-{d:02d}")
        for s in ("BTCUSDT", "ETHUSDT")
        for d in range(1, 32)
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = []
        for job, result in zip(work, pool.map(check, work), strict=True):
            print(*job[1:], result, flush=True)
            results.append(result)
    print("Seven phases matched. Rows, attempts, fills", np.sum(results, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
