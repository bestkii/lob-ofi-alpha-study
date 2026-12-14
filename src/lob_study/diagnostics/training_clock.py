"""Truncate the June training grids before all feature transforms and compare bytes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np

from ..execution.tape import read_columns
from ..features.causality import compare_prefix
from ..features.microstructure import book_features, trade_proxies
from ..ingest.bybit_downloader import sha256
from ..ingest.pipeline import midnight, partition
from ..models.dataset import HORIZONS
from ..models.holdout import locked_inputs, read_json
from ..reporting.august import csv_file


def extract(book, trades, cfg):
    if not np.array_equal(book["ts"], trades["trade_time"]):
        raise ValueError("Clock mismatch")
    values = book_features(book, cfg)
    for prefix, exclude in (("all_", False), ("ex_", True)):
        raw = trade_proxies(trades, cfg, exclude_rpi=exclude)
        values.update({prefix + k: v for k, v in raw.items()})
    return values


def stress(book, trades, stop):
    """Synthetic shock to aggregates. Never an alternative market reconstruction."""
    b = dict(book)
    t = dict(trades)

    def replace(x, ratio):
        y = x.copy()
        y[stop:] *= ratio
        return y

    for level in range(1, 11):
        for side, factor in (("bid", 2), ("ask", 3)):
            name = side + "_qty_" + str(level)
            b[name] = replace(book[name], factor)
        name = f"ofi_{level}"
        b[name] = replace(book[name], -1)
    for name, scale in (("bid_px_1", 0.999), ("ask_px_1", 1.002)):
        b[name] = replace(book[name], scale)
    for prefix in ("", "rpi_"):
        for side, other, ratio in (("buy", "sell", 2), ("sell", "buy", 3)):
            name = prefix + side + "_qty"
            t[name] = trades[name].copy()
            t[name][stop:] = ratio * trades[prefix + other + "_qty"][stop:]
    return b, t


def stop_points(day, gaps):
    if day.year != 2025 or day.month != 6:
        raise ValueError("June training days only")
    points = [("early", 4800), ("midday", 43200 + (day.day - 1) % 5), ("late", 85200)]
    for r in gaps:
        start = midnight(day)
        points.extend(
            [
                ("pre_gap", (r["last_ms"] - start) // 1000 + 1),
                ("pre_recovery", (r["next_ms"] - start) // 1000),
                ("recovery", (r["next_ms"] - start) // 1000 + 1),
            ]
        )
    if not all(3600 < x < 86400 for _, x in points) or len(
        {x for _, x in points}
    ) != len(points):
        raise ValueError("Invalid or repeated prefix length")
    return points


def assert_prefix(base, short, n):
    if not base or base.keys() != short.keys():
        raise ValueError("Different feature keys")
    for k, x in base.items():
        v = short[k]
        if x.ndim != 1 or not 0 < n < len(x) or v.shape != (n,) or x.dtype != v.dtype:
            raise ValueError(f"Invalid truncation for {k}")
        if x[:n].tobytes() != v.tobytes():
            raise ValueError(f"Changed prefix for {k}")
        if not np.isfinite(v).any():
            raise ValueError(f"All missing for {k}")


def compare_panel(base, ts, panel, floor):
    # Eligibility uses retrospective exclusions. Reconcile saved inputs separately.
    idx = np.searchsorted(ts, panel["ts"])
    if (
        not len(idx)
        or np.any(idx >= len(ts))
        or (np.diff(idx) <= 0).any()
        or (idx % 5 != 4).any()
    ):
        raise ValueError("Bad decision index")
    np.testing.assert_array_equal(ts[idx], panel["ts"])
    values = {**base, "scale": np.maximum(floor, base["rv_1800s_bps"])}
    if set(panel) != {"ts", *values, *(f"y_{h}" for h in HORIZONS)}:
        raise ValueError("Unexpected panel schema")
    for k, x in values.items():
        saved = panel[k]
        if (
            not np.isfinite(saved).all()
            or x.dtype != saved.dtype
            or x[idx].tobytes() != saved.tobytes()
        ):
            raise ValueError(f"Archived input mismatch for {k}")
    return idx


def unavailable(idx, n, h):
    return int(((idx < n) & (idx + h >= n)).sum())


def lookahead_canary(ts, n):
    # Include a known one-step leak. Its last row cannot match at a truncated end.
    def future(x):
        return {"deliberate_lead": np.r_[x[1:], -1]}

    try:
        assert_prefix(future(ts), future(ts[:n]), n)
    except ValueError as error:
        if str(error) != "Changed prefix for deliberate_lead":
            raise
        return
    raise ValueError("Undetected lookahead")


def check_day(job):
    root, cfg, book_names, cache, record, inputs = job
    day = date.fromisoformat(record["day"])
    points = stop_points(day, inputs["interruptions"])
    folder = partition(root, "BTCUSDT", day)
    if inputs["symbol"] != "BTCUSDT" or inputs["day"] != str(day):
        raise ValueError("Wrong partition")
    book_path = folder / "book.parquet"
    trade_path = folder / "trades.parquet"
    saved = cache / f"{day}.parquet"
    for path, expected in [
        (saved, record["sha256"]),
        (book_path, inputs["outputs"][book_path.name]["sha256"]),
        (trade_path, inputs["outputs"][trade_path.name]["sha256"]),
    ]:
        if sha256(path) != expected:
            raise ValueError("Partition drift")
    book = read_columns(book_path)
    trades = read_columns(trade_path)
    ts = book["ts"]
    np.testing.assert_array_equal(ts, midnight(day) + np.arange(86400) * 1000 + 999)
    features = cfg["features"]
    base = extract(book, trades, features)
    if (
        set(book_names) != {k for k in base if not k.startswith(("all_", "ex_"))}
        or len(base) != 68
    ):
        raise ValueError("Feature drift")
    idx = compare_panel(
        base, ts, read_columns(saved), cfg["development"]["volatility_floor_bps"]
    )
    if len(idx) != record["kept"]:
        raise ValueError("Missing archived decisions")
    cuts = []
    for kind, n in points:

        def truncate(source, stop=n):
            return {k: v[:stop].copy() for k, v in source.items()}

        short = extract(truncate(book), truncate(trades), features)
        assert_prefix(base, short, n)
        del short
        lookahead_canary(ts, n)
        cuts.append(
            {
                "day": str(day),
                "kind": kind,
                "seconds": n,
                "columns": len(base),
                "prefix_cells": len(base) * n,
                "retained_rows": int((idx < n).sum()),
                "leak_caught": 1,
                **{f"pending_{h}s": unavailable(idx, n, h) for h in HORIZONS},
            }
        )
    mid = points[1][1]
    altered = extract(*stress(book, trades, mid), features)
    check = compare_prefix(base, altered, mid)
    if check["changed_suffix_columns"] != len(base):
        raise ValueError("Ineffective future shock")
    return cuts, {
        "day": str(day),
        "saved_decisions": len(idx),
        "book_columns": len(book_names),
        "proxy_columns": len(base) - len(book_names),
        "truncations": len(cuts),
        "checked_cells": sum(x["prefix_cells"] for x in cuts),
        "shock_seconds": mid,
        "changed_suffix_columns": check["changed_suffix_columns"],
        "shock_prefix_cells": mid * len(base),
        "reconciled_cells": len(idx) * (len(base) + 1),
    }


def run(root, workers):
    cfg, protocol, _, names, _ = locked_inputs(root)
    run_dir = root / "week2" / "runs" / protocol["run_id"]
    identity = read_json(run_dir / "identity.json")
    cache = root / "week2" / "panel" / identity["panel"][:16]
    manifest = cache / "manifest.json"
    if sha256(manifest) != identity["manifest"]:
        raise ValueError("Changed training ledger")
    rows = read_json(manifest)["records"][:30]
    inputs = read_json(root / "audit" / "btc-development.json")["days"][:30]
    if [r["day"] for r in rows] != [str(date(2025, 6, k)) for k in range(1, 31)]:
        raise ValueError("Missing training date")
    jobs = [
        (root, cfg, names, cache, row, source)
        for row, source in zip(rows, inputs, strict=True)
    ]
    cuts, stats = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cases, summary in pool.map(check_day, jobs):
            cuts.extend(cases)
            stats.append(summary)
            print(
                summary["day"],
                len(cases),
                "truncations",
                summary["changed_suffix_columns"],
                "shocked",
                flush=True,
            )
    dest = root / "diagnostics" / "training_clock"
    csv_file(dest / "prefix-cuts.csv", cuts)
    csv_file(dest / "prefix-days.csv", stats)
    print(
        "All June decisions",
        sum(x["saved_decisions"] for x in stats),
        "cutoffs",
        len(cuts),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    run(args.root, args.workers)
