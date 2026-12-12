"""Standalone offline verification of every anchor order. No execution engine imports."""

from __future__ import annotations

import argparse
import json
import math
import time
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

NOTIONAL = 10000
LATENCY = 200


def load(path):
    t = pq.ParquetFile(path).read(use_threads=False)
    return {k: t[k].to_numpy() for k in t.column_names}


def check_close(observed, expected):
    if not math.isclose(observed, expected, rel_tol=5e-12, abs_tol=1e-8):
        raise AssertionError((observed, expected))


def at(q, t):
    k = bisect_right(q["ts"], t) - 1
    assert 0 <= k and t - q["ts"][k] <= 2000 and q["valid"][k]
    return k


def mid(q, t):
    i = at(q, t)
    return (q["bid_px_1"][i] + q["ask_px_1"][i]) / 2


def depth(q, i, side):
    for level in range(1, 11):
        yield q[f"{side}_px_{level}"][i], q[f"{side}_qty_{level}"][i]


def enter(q, i, side, notional):
    remain = notional
    base = 0.0
    for px, qty in depth(q, i, side):
        if remain <= px * qty:
            return base + remain / px
        remain -= px * qty
        base += qty
    return None


def exit_market(q, t, side, base):
    i = bisect_right(q["ts"], t) - 1
    while i < len(q["ts"]):
        if i + 1 < len(q["ts"]) and q["ts"][i + 1] == q["ts"][i]:
            i += 1
            continue
        now = max(q["ts"][i], t)
        if q["valid"][i] and now - q["ts"][i] <= 2000:
            remaining = base
            cash = 0.0
            for px, qty in depth(q, i, side):
                if remaining <= qty + 1e-13 * base:
                    return now, cash + px * remaining
                remaining -= qty
                cash += px * qty
        i += 1
    raise AssertionError("Unresolved anchor order")


def crossing(q, tr, start, end, sign, limit, rule):
    stop = end + 1
    key = "ask_px_1" if sign == 1 else "bid_px_1"
    for i in range(bisect_right(q["ts"], start), bisect_right(q["ts"], end)):
        if q["valid"][i] and sign * (q[key][i] - limit) < 0:
            stop = q["ts"][i]
            break
    if rule != "quote":
        for j in range(
            bisect_right(tr["timestamp"], start),
            bisect_right(tr["timestamp"], stop - 1),
        ):
            if sign == (1 if tr["buy"][j] else -1):
                continue
            if rule == "quote_or_non_rpi" and tr["rpi"][j]:
                continue
            if sign * (tr["price"][j] - limit) < 0:
                stop = tr["timestamp"][j]
                break
    return stop if stop <= end else None


def verify(q, tr, f, o, h, threshold, rule):
    maker = rule != "fixed"
    ready = 0
    i = -1
    n = 0
    net_cash = 0.0
    for t, p in zip(f["ts"], f[f"p{h}"]):
        if abs(p) <= threshold or t < ready:
            continue
        i += 1
        s = 1 if p > 0 else -1
        active = "ask" if s == 1 else "bid"
        opposite = "bid" if s == 1 else "ask"
        post = t + LATENCY
        deadline = post + h * 1000
        k = at(q, post)
        assert (o["ts"][i], o["post_ms"][i], o["side"][i]) == (t, post, s)
        if maker:
            limit = q[f"{opposite}_px_1"][k]
            base = NOTIONAL / limit
            expiry = post + h * 500
            fill = crossing(q, tr, post, expiry, s, limit, rule)
            assert o["accepted"][i]
            if fill is None:
                assert not o["filled"][i] and o["release_ms"][i] == expiry
                check_close(
                    o["opportunity"][i], 1e4 * s * (mid(q, deadline) / mid(q, post) - 1)
                )
                ready = expiry
                continue
            for j in (1, 5, 10, 60):
                check_close(
                    o[f"mark{j}"][i], 1e4 * s * (mid(q, fill + j * 1000) / limit - 1)
                )
        else:
            base = enter(q, k, active, NOTIONAL)
            if base is None:
                assert (
                    not o["accepted"][i]
                    and not o["filled"][i]
                    and o["release_ms"][i] == post
                )
                ready = post
                continue
            fill = post
        assert o["filled"][i] and o["fill_ms"][i] == fill
        ready, cash = exit_market(q, deadline, opposite, base)
        assert ready == o["release_ms"][i] == o["exit_ms"][i]
        assert o["wait_ms"][i] == ready - deadline
        check_close(o["base"][i], base)
        check_close(o["entry_price"][i] * base, NOTIONAL)
        check_close(o["exit_price"][i] * base, cash)
        check_close(
            o["decision_bps"][i], s * 1e4 * (mid(q, t + h * 1000) / mid(q, t) - 1)
        )
        pnl = s * (cash - NOTIONAL)
        fee = (cash * 2 + (0 if maker else NOTIONAL * 2)) / 10000
        check_close(o["gross_bps"][i], pnl / NOTIONAL * 10000)
        net_cash += pnl - fee
        n += 1
    assert i + 1 == len(o["ts"])
    assert n == o["filled"].sum()
    return i + 1, n, net_cash


def day_check(root, symbol, day, freeze):
    events = root / "execution" / "events" / symbol / day
    path = root / "august" / "replay" / symbol / day
    q = load(events / "quotes.parquet")
    tr = load(events / "prints.parquet")
    f = load(root / "august" / "forecasts" / symbol / f"{day}.parquet")
    counts = {}
    daily = pq.ParquetFile(path / "daily.parquet").read().to_pylist()
    for h, hkey in [(1, "primary"), (60, "reference")]:
        threshold = freeze[hkey]["abs_signal_threshold_bps"]
        for rule in ("fixed", "quote", "quote_or_non_rpi", "quote_or_all"):
            style = "taker" if rule == "fixed" else "maker"
            o = load(path / f"{style}-{rule}-{h}s.parquet")
            attempts, n, pnl = verify(q, tr, f, o, h, threshold, rule)
            (stats,) = [
                row
                for row in daily
                if row["h"] == h
                and row["delay"] == LATENCY
                and row["rule"] == rule
                and row["amount"] == NOTIONAL
                and row["direction"] == "symmetric"
            ]
            assert n == stats["filled"] and attempts == stats["attempts"]
            derived = (
                stats["gross_bps"]
                - stats["exit_ratio"] * 2
                - (0 if style == "maker" else 2 * n)
            )
            np.testing.assert_allclose(
                pnl, derived * NOTIONAL / 1e4, atol=1e-5, rtol=1e-10
            )
            counts[f"{rule}-{h}s"] = [attempts, n]
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required")
    root = args.root
    freeze = yaml.safe_load(
        (root / "week2/runs/b97745654dd79de7/freeze.yaml").read_text(encoding="utf8")
    )
    report = {}
    for symbol in ("BTCUSDT", "ETHUSDT"):
        for n in [1, 12, 31] if args.sample else range(1, 32):
            day = f"2025-08-{n:02d}"
            path = root / "august" / "replay" / symbol / day / "receipt.json"
            deadline = time.monotonic() + args.wait_seconds
            while not path.is_file():
                if time.monotonic() > deadline:
                    raise FileNotFoundError(path)
                time.sleep(5)
            counts = day_check(root, symbol, day, freeze)
            report[f"{symbol}/{day}"] = counts
            print(symbol, day, np.sum(list(counts.values()), axis=0), flush=True)
    if not args.sample:
        (root / "august" / "independent_paths.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    main()
