"""Second implementation of quote-clock and passive-size diagnostics using scalar cashflows."""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_execution_paths import NOTIONAL, at, enter, exit_market, load


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=2e-5):
        raise AssertionError((actual, expected))


def active(q, f, mode, delay):
    ready = 0
    attempts = 0
    profits = {}
    time = q["ts"]
    for k in np.flatnonzero(f["trigger1"]):
        t = f["ts"][k]
        if t < ready:
            continue
        attempts += 1
        buy = f["p1"][k] > 0
        entry, exit_side = ("ask", "bid") if buy else ("bid", "ask")
        post = t + delay
        deadline = post + 1000
        if mode == "next":
            post = time[bisect_right(time, post)]
            if post >= deadline:
                ready = deadline
                continue
            deadline = time[bisect_right(time, deadline)]
        base = enter(q, at(q, post), entry, NOTIONAL)
        if base is None:
            ready = post
            continue
        ready, proceeds = exit_market(q, deadline, exit_side, base)
        pnl = (1 if buy else -1) * (proceeds - NOTIONAL)
        # At 10,000 USDT, one basis point of the original order equals one USDT.
        profits[t] = pnl - (proceeds + NOTIONAL) * 0.0002
    return attempts, profits


def passive(q, tr, f, h, trim):
    filled = full = attempts = 0
    total = total_net = ready = 0
    for k in np.flatnonzero(f[f"trigger{h}"]):
        t = f["ts"][k]
        if t < ready:
            continue
        attempts += 1
        post = t + 200
        ready = post + 500 * h
        buy = f[f"p{h}"][k] > 0
        sign = 1 if buy else -1
        side = "bid" if buy else "ask"
        limit = q[f"{side}_px_1"][at(q, post)]
        start = bisect_right(tr["timestamp"], post + trim)
        end = bisect_right(tr["timestamp"], ready - trim)
        amount = 0.0
        for j in range(start, end):
            if tr["buy"][j] == buy or tr["rpi"][j]:
                continue
            if (tr["price"][j] - limit) * sign < 0:
                amount += tr["size"][j] * limit
                if amount >= NOTIONAL:
                    amount = NOTIONAL
                    break
        if amount == 0:
            continue
        filled += 1
        if amount >= NOTIONAL * (1 - 1e-12):
            full += 1
        ready, proceeds = exit_market(q, post + 1000 * h, side, amount / limit)
        total += amount
        total_net += sign * (proceeds - amount) - 0.0002 * proceeds
    return attempts, filled, full, total, total_net


def check(job):
    root, r, records = job
    day, symbol = r["day"], r["symbol"]
    events = root / "execution" / "events" / symbol / day
    q = load(events / "quotes.parquet")
    tr = load(events / "prints.parquet")
    f = load(root / "august" / "forecasts" / symbol / f"{day}.parquet")
    _, anchor = active(q, f, "asof", 200)
    runs = attempts = filled = 0
    for row in r["rows"]:
        delay = row["delay_ms"]
        if delay not in (0, 200, 1000, 5000) and not (
            day.endswith(("-11", "-12", "-13")) and delay in (2, 30, 31, 128, 165)
        ):
            continue
        n, values = active(q, f, row["clock"], delay)
        assert n == row["attempts"] and len(values) == row["fills"]
        pair = anchor.keys() & values.keys()
        assert len(pair) == row["paired"]
        close(math.fsum(values.values()), row["net"])
        close(math.fsum(values[t] - anchor[t] for t in pair), row["difference"])
        runs += 1
        attempts += n
        filled += len(values)
    for row in records:
        trim = 100 if row["volume"] == "trim100" else 0
        n, n1, n2, amount, net = passive(q, tr, f, row["h"], trim)
        assert (n, n1, n2) == (row["attempts"], row["fills"], row["full"])
        close(amount / NOTIONAL, row["size"])
        close(net, row["net"])
        runs += 1
        attempts += n
        filled += n1
    return runs, attempts, filled


def run(root, jobs):
    def read(name):
        return json.loads((root / "diagnostics" / name / "sufficient.json").read_text())

    timing = read("latency")
    quantity = read("passive")
    assert timing["study"] == quantity["study"]
    work = []
    for r in timing["daily"]:
        if r["phase"] != "all":
            continue
        records = [
            v
            for v in quantity["partial"]
            if v["day"] == r["day"]
            and v["symbol"] == r["symbol"]
            and v["volume"] in ("non_rpi", "trim100")
        ]
        assert len(records) == 4
        work.append((root, r, records))
    assert len(work) == len({(r["symbol"], r["day"]) for _, r, _ in work}) == 62
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        counts = []
        for job, val in zip(work, pool.map(check, work), strict=True):
            print(job[1]["symbol"], job[1]["day"], val, flush=True)
            counts.append(val)
    print("Matched daily scenarios, attempts and fills", np.sum(counts, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
