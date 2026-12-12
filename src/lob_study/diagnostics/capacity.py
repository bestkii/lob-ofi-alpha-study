"""Additive size attribution with an identical small-order benchmark at each signal."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..execution.grid import verify_source
from ..execution.liquidity import Book
from ..execution.policy import UnresolvedExit, Window, decisions, net, reservations
from ..execution.tape import AUGUST, SYMBOLS, event_path, read_columns
from ..ingest.bybit_downloader import sha256, write_json
from ..models.holdout import read_json
from ..models.secondary import STUDY_SHA, study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import interval
from .controls import weights

AMOUNTS = (
    100,
    250,
    500,
    1000,
    2000,
    2500,
    5000,
    7500,
    10000,
    15000,
    20000,
    25000,
    35000,
    50000,
    75000,
    100000,
    150000,
    200000,
)
ORIGINAL = (100, 10000, 50000, 200000)
DAY = 86400000


def accepted_orders(c, free):
    ts = c["ts"]
    mask = ts >= free
    ix = np.flatnonzero(mask)
    try:
        chosen = reservations(ts[ix], c["side"][ix], c["release_ms"][ix])
    except UnresolvedExit as error:
        raise UnresolvedExit(ix[error.index]) from error
    mask[ix] = chosen
    next_free = int(c["release_ms"][mask][-1]) if mask.any() else free
    return mask, next_free


def benchmark(window, amount=100):
    r = window.candidate(amount, entry=window.open_market(amount))
    keep, _ = accepted_orders(r, 0)
    if not np.all(keep & r["filled"] & (r["wait_ms"] == 0)):
        raise ValueError("Small benchmark differs from the complete signal set")
    return r, net(r["gross_bps"], r["exit_ratio"], 2, 2)


def account(book, ref, small, c, free):
    np.testing.assert_array_equal(ref["ts"], c["ts"])
    np.testing.assert_array_equal(ref["side"], c["side"])
    keep, next_free = accepted_orders(c, free)
    eligible = c["accepted"]
    filled = keep & c["filled"]
    if not np.array_equal(keep & eligible, filled):
        raise ValueError("Aggressive entry accounting")
    side = c["side"][filled]
    t = c["exit_ms"][filled]
    at, _, close, _, _ = book.close_position(
        -side, t, ref["base"][filled], np.ones(len(t), bool)
    )
    np.testing.assert_array_equal(at, t)
    ratio = close / ref["entry_price"][filled]
    delayed = net(side * 1e4 * (ratio - 1), ratio, 2, 2)
    gross = c["gross_bps"][filled]
    actual = net(gross, c["exit_ratio"][filled], 2, 2)
    wait = c["wait_ms"][filled]
    original = small[filled]
    if not np.isfinite([actual, gross, delayed, original, wait]).all():
        raise ValueError("Missing completed observation")
    np.testing.assert_allclose(
        delayed[wait == 0], original[wait == 0], atol=1e-9, rtol=0
    )
    if np.any(delayed < actual - 1e-7):
        raise ValueError("Larger trade improves displayed depth")
    facts = {
        "triggers": len(keep),
        "attempts": int(keep.sum()),
        "deep": int(eligible.sum()),
        "fills": len(actual),
        "missed_while_held": int((~keep & eligible).sum()),
        "exit_deferred": int((wait > 0).sum()),
        "wait_total": float(wait.sum()),
        "max_wait_ms": int(wait.max(initial=0)),
        "overnight": int((t // DAY > c["ts"][filled] // DAY).sum()),
        "reference": float(small.sum()),
        "eligible_reference": float(small[eligible].sum()),
        "matched_reference": float(original.sum()),
        "delayed_reference": float(delayed.sum()),
        "actual": float(actual.sum()),
        "gross": float(gross.sum()),
        "on_time_depth": float((actual - delayed)[wait == 0].sum()),
        "late_depth": float((actual - delayed)[wait > 0].sum()),
    }
    return facts, next_free


def build_window(raw, f):
    b = Book(raw)
    return Window(b, decisions(f, 1), 1, 200)


def run_asset(job):
    root, symbol = job
    free = {v: 0 for v in AMOUNTS}
    daily = []
    failed = set()
    depth = []
    for j, day in enumerate(AUGUST):
        verify_source(root, symbol, day)
        f = read_columns(root / "august" / "forecasts" / symbol / f"{day}.parquet")
        source = event_path(root, symbol, day)
        raw = read_columns(source / "quotes.parquet")
        w = build_window(raw, f)
        if not w.fresh.all():
            raise ValueError("Unexpected invalid entry")
        prices, sizes = w.book.levels(w.side, w.index)
        depth.append((prices * sizes).sum(axis=1))
        ref, small = benchmark(w)
        last = j
        for amount in AMOUNTS:
            if amount in failed:
                continue
            while True:
                c = w.candidate(amount, entry=w.open_market(amount))
                try:
                    entry, free[amount] = account(w.book, ref, small, c, free[amount])
                except UnresolvedExit:
                    if last == len(AUGUST) - 1:
                        failed.add(amount)
                        break
                    previous = event_path(root, symbol, AUGUST[last])
                    last += 1
                    nxt = event_path(root, symbol, AUGUST[last])
                    verify_source(root, symbol, AUGUST[last])
                    if (
                        read_json(previous / "verified.json")["last"]
                        != read_json(nxt / "verified.json")["first"]
                    ):
                        raise ValueError("Unverified carry")
                    extra = read_columns(nxt / "quotes.parquet")
                    if extra["ts"][0] <= raw["ts"][-1]:
                        raise ValueError("Overlapping dates")
                    raw = {k: np.concatenate([v, extra[k]]) for k, v in raw.items()}
                    del extra
                    w = build_window(raw, f)
                    continue
                daily.append(
                    {"symbol": symbol, "day": str(day), "amount": amount, **entry}
                )
                break
        del raw, w
        if (j + 1) % 5 == 0:
            print(symbol, day, "attributed", flush=True)
    all_values = np.concatenate(depth)
    quantiles = [
        {
            "symbol": symbol,
            "triggers": len(all_values),
            "percentile": p,
            "available_usdt": float(np.percentile(all_values, p)),
        }
        for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)
    ]
    return daily, failed, quantiles


def attribution(records, w):
    def total(k):
        return np.asarray(w) @ np.array([x[k] for x in records], float)

    n = total("fills")
    slots = total("triggers")
    usable = (n > 0) & (total("deep") > 0)
    if not usable[0]:
        raise ValueError("Empty monthly opportunity set")

    def ratio(field, count):
        denominator = total(count)
        return np.divide(
            total(field),
            denominator,
            out=np.full(len(w), np.nan),
            where=denominator > 0,
        )

    start = ratio("reference", "triggers")
    eligible = ratio("eligible_reference", "deep")
    matched = ratio("matched_reference", "fills")
    delayed = ratio("delayed_reference", "fills")
    actual = ratio("actual", "fills")
    data = {
        "probe_bps": start,
        "selection_bps": eligible - start,
        "reservation_bps": matched - eligible,
        "timing_bps": delayed - matched,
        "sweep_bps": actual - delayed,
        "gross_bps": ratio("gross", "fills"),
        "net_bps": actual,
        "change_bps": actual - start,
        "fill_per_trigger": n / slots,
    }
    estimate = {
        k: int(total(k)[0])
        for k in (
            "triggers",
            "attempts",
            "deep",
            "fills",
            "missed_while_held",
            "exit_deferred",
            "overnight",
        )
    }
    estimate.update(
        {
            "days_with_fills": sum(r["fills"] > 0 for r in records),
            "valid_draws": int(usable[1:].sum()),
            "max_wait_ms": max(r["max_wait_ms"] for r in records),
            "mean_late_ms": float(total("wait_total")[0] / estimate["exit_deferred"])
            if estimate["exit_deferred"]
            else None,
        }
    )
    for k, v in data.items():
        estimate[k] = float(v[0])
        estimate[k + "_lo"], estimate[k + "_hi"] = interval(v[1:])
    terms = ("selection_bps", "reservation_bps", "timing_bps", "sweep_bps")
    np.testing.assert_allclose(
        sum(data[k][usable] for k in terms),
        data["change_bps"][usable],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(total("deep"), n + total("missed_while_held"))
    np.testing.assert_allclose(
        (total("on_time_depth") + total("late_depth"))[usable],
        data["sweep_bps"][usable] * n[usable],
        atol=1e-8,
        rtol=0,
    )
    return estimate


def verify(root, summary):
    folder = root / "august" / "verified"
    original = folder / "execution.csv"
    if (
        sha256(original)
        != read_json(folder / "manifest.json")["results"]["execution.csv"]
    ):
        raise ValueError("Static execution evidence changed")
    with original.open(encoding="utf8", newline="") as f:
        controls = {
            (r["symbol"], int(r["amount"])): r
            for r in csv.DictReader(f)
            if r["h"] == "1"
            and r["delay"] == "200"
            and r["rule"] == "fixed"
            and r["direction"] == "symmetric"
        }
    for s in SYMBOLS:
        for v in ORIGINAL:
            (row,) = [z for z in summary if z["symbol"] == s and z["amount"] == v]
            ref = controls[s, v]
            keys = [
                "attempts",
                "triggers",
                "overnight",
                "net_bps",
                "gross_bps",
                "net_bps_lo",
                "net_bps_hi",
            ]
            np.testing.assert_allclose(
                [row[k] for k in keys] + [row["fills"], row["exit_deferred"]],
                [float(ref[k]) for k in keys]
                + [int(ref["filled"]), int(ref["depth_exit"])],
                rtol=0,
                atol=1e-10,
            )


def run(root, jobs):
    _, protocol, *_ = study_lock(root)
    w = weights(len(AUGUST), protocol)
    summary, quantiles, observations = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for symbol, (daily, failed, q) in zip(
            SYMBOLS, pool.map(run_asset, [(root, s) for s in SYMBOLS]), strict=True
        ):
            quantiles.extend(q)
            observations.extend(daily)
            for amount in AMOUNTS:
                r = {"symbol": symbol, "amount": amount}
                if amount in failed:
                    summary.append({**r, "status": "unresolved"})
                    continue
                group = [v for v in daily if v["amount"] == amount]
                if [v["day"] for v in group] != list(map(str, AUGUST)):
                    raise ValueError("Missing capacity day")
                summary.append({**r, "status": "ok", **attribution(group, w)})
    verify(root, summary)
    folder = root / "diagnostics" / "capacity"
    write_json(folder / "sufficient.json", {"study": STUDY_SHA, "daily": observations})
    csv_file(folder / "size-effects.csv", summary)
    csv_file(folder / "size-depth.csv", quantiles)
    print("Locked amounts verified", len(summary), "size cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
