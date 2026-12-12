"""Shift the entire publication grid while leaving the August estimators locked."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..execution.grid import verify_source
from ..execution.liquidity import Book
from ..execution.policy import Window, decisions, net, select
from ..execution.tape import AUGUST, SYMBOLS, event_path, read_columns, save_columns
from ..ingest.bybit_downloader import sha256, write_json
from ..ingest.pipeline import midnight, partition
from ..models.dataset import forward
from ..models.holdout import day_windows, predictions, read_json
from ..models.secondary import STUDY_SHA, study_lock

OFFSETS = (0, 50, 100, 150, 200, 500, 750)


def grid(events, start, early, seconds=86400, depth=10):
    """Aggregate rank contributions in original event order, including cutoff ties."""
    t = events["ts"]
    if not (
        0 <= early < 1000
        and len(t) > 0
        and (np.diff(t) >= 0).all()
        and t[0] >= start
        and t[-1] < start + seconds * 1000
    ):
        raise ValueError("Invalid clock")
    ts = start + 999 - early + 1000 * np.arange(seconds, dtype=np.int64)
    last = np.searchsorted(t, ts, side="right") - 1
    end = last[-1] + 1
    bins = np.searchsorted(ts, t[:end], side="left")
    rows = events["valid"]
    ok = (last >= 0) & rows[last] & (ts - t[last] <= 2000)
    discontinuity = (
        events["reset"] | ~rows | np.r_[True, ~rows[:-1] | (np.diff(t) > 2000)]
    )
    interrupted = np.zeros(seconds, bool)
    interrupted[bins[discontinuity[:end]]] = True
    out = {
        "ts": ts,
        "book_ts": np.where(last >= 0, t[last], -1),
        "valid": ok,
        "updates": np.diff(last, prepend=-1).astype(np.int32),
        "interrupted": interrupted,
    }
    for i in range(1, depth + 1):
        bp, bq, ap, aq = keys = [
            f"{k}_{i}" for k in ("bid_px", "bid_qty", "ask_px", "ask_qty")
        ]
        for name in keys:
            out[name] = np.where(ok, events[name][last], np.nan)
        bid, bsize, ask, asize = (events[k][:end] for k in (bp, bq, ap, aq))
        flow = (
            np.where(bid[1:] >= bid[:-1], bsize[1:], 0.0)
            - np.where(bid[1:] <= bid[:-1], bsize[:-1], 0.0)
            - np.where(ask[1:] <= ask[:-1], asize[1:], 0.0)
            + np.where(ask[1:] >= ask[:-1], asize[:-1], 0.0)
        )
        rank = np.zeros(seconds)
        np.add.at(rank, bins[1:], flow)
        rank[interrupted | ~ok] = np.nan
        out[f"ofi_{i}"] = rank
    return out


def targets(g, f):
    i = np.searchsorted(g["ts"], f["ts"])
    np.testing.assert_array_equal(g["ts"][i], f["ts"])
    b, a = g["bid_px_1"], g["ask_px_1"]
    qb, qa = g["bid_qty_1"], g["ask_qty_1"]
    weighted = (a * qb + b * qa) / (qb + qa)
    mid = (a + b) * 0.5
    result = {
        "age": f["ts"] - g["book_ts"][i],
        "skew": 1e4 * np.log(weighted[i] / mid[i]),
    }
    for h in (1, 60):
        y = forward(weighted, i, h)
        shift = 1e4 * np.log(weighted[i + h] / mid[i + h])
        np.testing.assert_allclose(
            y - f[f"y{h}"], shift - result["skew"], atol=1e-10, rtol=0
        )
        result[f"weighted{h}"] = y
    return result


def execution(book, f):
    d = decisions(f, 1)
    w = Window(book, d, 1, 200)
    orders = select(w.candidate(10000, entry=w.open_market(10000)))
    done = orders["filled"]
    if np.any(orders["release_ms"] // 86400000 != orders["ts"] // 86400000):
        raise ValueError("Overnight exit needs explicit treatment")
    gross = orders["gross_bps"][done]
    pnl = net(gross, orders["exit_ratio"][done], 2, 2)
    return {
        "n": len(f["ts"]),
        "triggers": len(d["ts"]),
        "attempts": len(done),
        "fills": int(done.sum()),
        "gross": float(gross.sum()),
        "net": float(pnl.sum()),
    }


def folder(root, symbol, day):
    return root / "diagnostics" / "phase" / symbol / str(day)


def load_day(root, symbol, day):
    dest = folder(root, symbol, day)
    receipt = read_json(dest / "receipt.json")
    if (
        receipt["static"] != STUDY_SHA
        or receipt["code"] != sha256(Path(__file__))
        or receipt["symbol"] != symbol
        or receipt["day"] != str(day)
        or [r["offset"] for r in receipt["entries"]] != list(OFFSETS)
    ):
        raise ValueError("Phase experiment changed")
    for r in receipt["entries"]:
        if sha256(dest / f"{r['offset']}.parquet") != r["sha256"]:
            raise ValueError("Shifted output changed")
    return receipt


def compute(job):
    import lightgbm as lgb

    root, symbol, day, locked = job
    cfg, _, freeze, names, models = locked
    dest = folder(root, symbol, day)
    check = verify_source(root, symbol, day)
    marker = dest / "receipt.json"
    if marker.exists():
        if load_day(root, symbol, day)["reference"] != check:
            raise ValueError("Reference changed")
        return
    boosters = {h: lgb.Booster(model_file=str(p)) for h, p in models.items()}
    source = event_path(root, symbol, day)
    events = read_columns(source / "quotes.parquet")
    book = Book(events)
    proof = read_json(source / "verified.json")
    ref = read_columns(root / "august" / "forecasts" / symbol / f"{day}.parquet")
    start = midnight(day)
    entries = []
    for offset in OFFSETS:
        g = grid(events, start, offset)
        if offset == 0:
            original = read_columns(partition(root, symbol, day) / "book.parquet")
            for k in g:
                np.testing.assert_array_equal(g[k], original[k], err_msg=k)
            del original
        windows = day_windows(start, g, proof, int(events["ts"][0] - start))
        f = predictions(g, windows, cfg["features"], names, boosters, freeze)
        if offset == 0:
            for k in ref:
                np.testing.assert_array_equal(f[k], ref[k], err_msg=k)
        extra = targets(g, f)
        values = {
            k: f[k] for k in ("ts", "p1", "p60", "y1", "y60", "trigger1", "trigger60")
        }
        signature = save_columns(dest / f"{offset}.parquet", {**values, **extra})
        entries.append({"offset": offset, "sha256": signature, **execution(book, f)})
    write_json(
        marker,
        {
            "static": STUDY_SHA,
            "code": sha256(Path(__file__)),
            "reference": check,
            "symbol": symbol,
            "day": str(day),
            "entries": entries,
        },
    )


def run(root, jobs):
    locked = study_lock(root)
    work = [(root, s, d, locked) for s in SYMBOLS for d in AUGUST]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for item, _ in zip(work, pool.map(compute, work), strict=True):
            print(*item[1:3], "reference exact and seven offsets complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
