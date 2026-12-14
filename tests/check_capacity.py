"""Offline scalar check for the capacity decomposition. No strategy imports."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from check_execution_paths import at, enter, exit_market, load

DAY = 86400000


def proceeds(book, target, side, base, fallback):
    try:
        return exit_market(book, target, side, base)
    except AssertionError as error:
        if str(error) != "Unresolved anchor order" or fallback is None:
            raise
        next_book = fallback()
        assert next_book["ts"][0] > book["ts"][-1]
        return exit_market(next_book, max(target, next_book["ts"][0]), side, base)


def result(sign, native, cash):
    pnl = sign * (cash - native)
    return pnl * 1e4 / native, (pnl - (native + cash) * 0.0002) * 1e4 / native


def scalar(book, f, threshold, amounts, available, fallback):
    records = {x: Counter() for x in amounts}
    depth = []
    for t, p in zip(f["ts"], f["p1"], strict=True):
        if abs(p) <= threshold:
            continue
        t = int(t)
        sign = 1 if p > 0 else -1
        start = t + 200
        deadline = start + 1000
        i = at(book, start)
        active, other = ("ask", "bid") if sign == 1 else ("bid", "ask")
        accessible = sum(
            book[f"{active}_px_{k}"][i] * book[f"{active}_qty_{k}"][i]
            for k in range(1, 11)
        )
        depth.append(accessible)
        probe = enter(book, i, active, 100)
        finish, cash = exit_market(book, deadline, other, probe)
        assert finish == deadline
        _, reference = result(sign, 100, cash)
        for x in amounts:
            a = records[x]
            a["triggers"] += 1
            a["reference"] += reference
            base = enter(book, i, active, x)
            if base is not None:
                a["eligible_reference"] += reference
                a["deep"] += 1
            if t < available[x]:
                a["missed_while_held"] += int(base is not None)
                continue
            a["attempts"] += 1
            if base is None:
                available[x] = start
                continue
            end, amount = proceeds(book, deadline, other, base, fallback)
            available[x] = end
            g, n = result(sign, x, amount)
            if end > deadline:
                actual_time, matched = proceeds(book, end, other, probe, fallback)
                assert actual_time == end
                _, delayed = result(sign, 100, matched)
                a["exit_deferred"] += 1
                a["wait_total"] += end - deadline
                a["max_wait_ms"] = max(a["max_wait_ms"], end - deadline)
                a["overnight"] += int(end // DAY > t // DAY)
                a["late_depth"] += n - delayed
            else:
                delayed = reference
                a["on_time_depth"] += n - delayed
            a["fills"] += 1
            a["actual"] += n
            a["gross"] += g
            a["matched_reference"] += reference
            a["delayed_reference"] += delayed
    return records, depth


def asset(job):
    root, symbol, threshold = job
    directory = root / "diagnostics" / "capacity"
    values = json.loads((directory / "sufficient.json").read_text(encoding="utf8"))[
        "daily"
    ]
    lookup = {
        (row["day"], row["amount"]): row for row in values if row["symbol"] == symbol
    }
    assert len(lookup) == 18 * 31
    amounts = sorted({x for _, x in lookup})
    available = dict.fromkeys(amounts, 0)
    depth = []
    completed = 0
    overnight = 0

    def read_quotes(n):
        return load(
            root
            / "execution"
            / "events"
            / symbol
            / f"2025-08-{n:02d}"
            / "quotes.parquet"
        )

    for n in range(1, 32):
        day = f"2025-08-{n:02d}"
        forecasts = load(root / "august" / "forecasts" / symbol / f"{day}.parquet")
        q = read_quotes(n)
        nxt = []

        def fallback(d=n, cache=nxt):
            if not cache:
                cache.append(read_quotes(d + 1))
            return cache[0]

        rows, obs = scalar(
            q, forecasts, threshold, amounts, available, fallback if n < 31 else None
        )
        depth.extend(obs)
        for x, v in rows.items():
            original = lookup[day, x]
            completed += v["fills"]
            overnight += v["overnight"]
            for k, val in original.items():
                if k in ("symbol", "amount", "day"):
                    continue
                if isinstance(val, int):
                    assert v[k] == val, (day, x, k, v[k], val)
                else:
                    np.testing.assert_allclose(
                        v[k],
                        val,
                        rtol=1e-11,
                        atol=1e-7,
                        err_msg=f"{symbol} {day} {x} {k}",
                    )
        del q
        if n % 5 == 0:
            print(symbol, day, completed, "orders checked", flush=True)
    with (directory / "size-depth.csv").open(encoding="utf8", newline="") as handle:
        quantiles = [row for row in csv.DictReader(handle) if row["symbol"] == symbol]
    assert len(quantiles) == 9
    for r in quantiles:
        assert len(depth) == int(r["triggers"])
        np.testing.assert_allclose(
            np.percentile(depth, int(r["percentile"])),
            float(r["available_usdt"]),
            rtol=1e-12,
        )
    return symbol, len(depth) * len(amounts), completed, overnight


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    freeze = yaml.safe_load(
        (args.root / "week2/runs/b97745654dd79de7/freeze.yaml").read_text(
            encoding="utf8"
        )
    )
    jobs = [
        (args.root, s, freeze["primary"]["abs_signal_threshold_bps"])
        for s in ("BTCUSDT", "ETHUSDT")
    ]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for summary in pool.map(asset, jobs):
            print(*summary, flush=True)
