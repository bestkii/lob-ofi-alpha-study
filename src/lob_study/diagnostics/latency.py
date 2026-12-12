"""Matched timing diagnostics on the frozen one-second decisions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..execution.grid import day_path, inputs, verify_source
from ..execution.policy import decisions, net, reservations
from ..execution.tape import AUGUST, SYMBOLS, event_path, read_columns
from ..ingest.bybit_downloader import sha256, write_json
from ..models.holdout import read_json
from ..models.secondary import STUDY_SHA, study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import day_blocks, interval

AMOUNT = 10_000
DELAYS = (
    0,
    1,
    2,
    3,
    5,
    10,
    25,
    29,
    30,
    31,
    32,
    35,
    50,
    75,
    100,
    125,
    127,
    128,
    129,
    130,
    150,
    164,
    165,
    166,
    175,
    199,
    200,
    201,
    225,
    250,
    300,
    350,
    400,
    500,
    750,
    1000,
    1500,
    2000,
    3000,
    5000,
)
ANCHOR = ("asof", 200)
ORIGINAL = (0, 200, 500, 1000, 5000)


def after(book, t):
    """First strictly later publication. The last book of that millisecond wins."""
    j = np.searchsorted(book.ts, t, side="right")
    if np.any(j == len(book.ts)):
        raise ValueError("Next publication unavailable")
    return book.ts[j]


def replay(book, d, delay, mode):
    """Re-price identical signals under a fixed schedule and two clock conventions."""
    ts, side = d["ts"], d["side"]
    submitted = ts + delay
    deadline = submitted + 1000
    if mode == "asof":
        entered, planned = submitted, deadline
    elif mode == "next":
        entered = np.minimum(after(book, submitted), deadline)
        planned = after(book, deadline)
    else:
        raise ValueError("Unknown clock")
    index, fresh = book.asof(entered)
    deep, base, vwap = book.open_position(side, index, AMOUNT)
    filled = (entered < deadline) & fresh & deep
    closed, _, sale, _, _ = book.close_position(-side, planned, base, filled)
    release = np.where(filled, closed, entered)
    chosen = reservations(ts, side, release)
    done = chosen & filled
    if np.any(closed[done] < planned[done]) or np.any(
        release[chosen] >= (ts[chosen] // 86400000 + 1) * 86400000
    ):
        raise ValueError("Unresolved or overnight timing diagnostic")
    ratio = sale / vwap
    gross = side * 1e4 * (ratio - 1)
    if not np.isfinite(gross[done]).all():
        raise ValueError("Missing trade outcome")
    return {
        "attempted": chosen,
        "done": done,
        "on_time": done & (closed == planned),
        "entry_age_ms": entered - book.ts[index],
        "postponed_ms": entered - submitted,
        "duration_ms": closed - entered,
        "updates": index - book.asof(ts)[0],
        "gross": gross,
        "net": net(gross, ratio, 2, 2),
    }


def checks(original, sims):
    """Require equality to each corresponding path in the locked daily replay."""
    mask = (
        (original["style"] == "taker")
        & (original["rule"] == "fixed")
        & (original["direction"] == "symmetric")
        & (original["h"] == 1)
        & (original["amount"] == AMOUNT)
    )
    for delay in ORIGINAL:
        sel = mask & (original["delay"] == delay)
        if sel.sum() != 1:
            raise ValueError("Missing reference")
        item = sims["asof", delay]
        done = item["done"]
        for field, value in [
            ("attempts", item["attempted"].sum()),
            ("filled", done.sum()),
            ("on_time_n", item["on_time"].sum()),
            ("gross_bps", item["gross"][done].sum()),
        ]:
            np.testing.assert_allclose(
                value, original[field][sel][0], atol=1e-8, rtol=0
            )


def split_point(root, symbol):
    proof = read_json(event_path(root, symbol, AUGUST[11]) / "verified.json")
    return proof["breaks_ms"][0][1]


def sufficient(sims, group):
    reference = sims[ANCHOR]
    shared = group & np.logical_and.reduce(
        [v["on_time"] for (_, delay), v in sims.items() if delay <= 1000]
    )
    rows = []
    for (mode, delay), sim in sims.items():
        done = sim["done"] & group
        match = done & reference["done"]
        common = shared if delay <= 1000 else np.zeros_like(done)
        paired_net = sim["net"][match] - reference["net"][match]
        rows.append(
            {
                "clock": mode,
                "delay_ms": delay,
                "triggers": int(group.sum()),
                "attempts": int(sim["attempted"][group].sum()),
                "fills": int(done.sum()),
                "no_new_quote": int((sim["updates"][done] == 0).sum()),
                "age": float(sim["entry_age_ms"][done].sum()),
                "postponed": float(sim["postponed_ms"][done].sum()),
                "duration": float(sim["duration_ms"][done].sum()),
                "gross": float(sim["gross"][done].sum()),
                "net": float(sim["net"][done].sum()),
                "paired": int(match.sum()),
                "difference": float(paired_net.sum()),
                "common": int(common.sum()),
                "common_gross": float(sim["gross"][common].sum()),
                "common_net": float(sim["net"][common].sum()),
            }
        )
    return rows


def compute(job):
    root, symbol, day, cut = job
    verify_source(root, symbol, day)
    directory = day_path(root, symbol, day)
    source = directory / "daily.parquet"
    if sha256(source) != read_json(directory / "receipt.json")["outputs"][source.name]:
        raise ValueError("Daily reference changed")
    book, _, forecasts = inputs(root, symbol, day)
    d = decisions(forecasts, 1)
    ts = d["ts"]
    sims = {
        (mode, delay): replay(book, d, delay, mode)
        for mode in ("asof", "next")
        for delay in DELAYS
    }
    checks(read_columns(source), sims)
    result = []
    for phase, keep in [
        ("all", np.ones(len(ts), bool)),
        ("before", ts < cut),
        ("after", ts >= cut),
    ]:
        if keep.any():
            age = ts - book.ts[book.asof(ts)[0]]
            wait = after(book, ts) - ts
            result.append(
                {
                    "symbol": symbol,
                    "day": str(day),
                    "phase": phase,
                    "rows": sufficient(sims, keep),
                    "age": np.bincount(age[keep]).tolist(),
                    "wait": np.bincount(wait[keep]).tolist(),
                }
            )
    return result


def distribution(group, name):
    n = max(len(r[name]) for r in group)
    counts = sum(np.pad(r[name], (0, n - len(r[name]))) for r in group)
    values = np.repeat(np.arange(n), counts)
    return {f"{name}_p{p}_ms": float(np.percentile(values, p)) for p in (5, 50, 95)}


def summarize(group, weights):
    """Pool trades first. Recompute ratios inside each common UTC block draw."""
    draws = []
    summary = []
    reference = next(
        i
        for i, x in enumerate(group[0]["rows"])
        if (x["clock"], x["delay_ms"]) == ANCHOR
    )
    base = [g["rows"][reference] for g in group]
    base_net = sum(v["net"] for v in base) / sum(v["fills"] for v in base)
    for i, key in enumerate(group[0]["rows"]):
        values = [g["rows"][i] for g in group]
        cols = {k: np.array([r[k] for r in values]) for k in key if k != "clock"}
        total = {k: v.sum().item() for k, v in cols.items()}
        count, pairs, common = total["fills"], total["paired"], total["common"]
        diff = total["difference"] / pairs
        pnl = total["net"] / count
        row = {
            "clock": key["clock"],
            "delay_ms": key["delay_ms"],
            "triggers": total["triggers"],
            "attempts": total["attempts"],
            "fills": count,
            "same_book_share": total["no_new_quote"] / count,
            "entry_age_ms": total["age"] / count,
            "postponed_ms": total["postponed"] / count,
            "duration_ms": total["duration"] / count,
            "gross_bps": total["gross"] / count,
            "net_bps": pnl,
            "paired": pairs,
            "paired_delta_bps": diff,
            "composition_bps": pnl - base_net - diff,
            "common": common,
            "common_gross_bps": total["common_gross"] / common if common else None,
            "common_net_bps": total["common_net"] / common if common else None,
        }
        if weights is not None:
            den = weights @ cols["paired"]
            if np.any(den == 0):
                raise ValueError("Empty paired bootstrap")
            draw = (weights @ cols["difference"]) / den
            row["paired_lo"], row["paired_hi"] = interval(draw)
            draws.append(np.abs(draw - diff))
        summary.append(row)
    if draws:
        radius = float(np.quantile(np.max(draws, axis=0), 0.95))
        for r in summary:
            width = 0 if (r["clock"], r["delay_ms"]) == ANCHOR else radius
            r["band_lo"] = r["paired_delta_bps"] - width
            r["band_hi"] = r["paired_delta_bps"] + width
    return summary


def run(root, jobs):
    _, protocol, *_ = study_lock(root)
    weights = day_blocks(len(AUGUST), protocol)
    cuts = {s: split_point(root, s) for s in SYMBOLS}
    work = [(root, s, d, cuts[s]) for s in SYMBOLS for d in AUGUST]
    daily = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for job, rows in zip(work, pool.map(compute, work), strict=True):
            daily.extend(rows)
            print(*job[1:3], "five reference paths matched", flush=True)
    output = root / "diagnostics" / "latency"
    summary, clock = [], []
    for symbol in SYMBOLS:
        for phase in ("all", "before", "after"):
            group = [g for g in daily if g["symbol"] == symbol and g["phase"] == phase]
            info = {"symbol": symbol, "phase": phase}
            clock.append(
                {
                    **info,
                    "triggers": sum(sum(r["age"]) for r in group),
                    **distribution(group, "age"),
                    **distribution(group, "wait"),
                }
            )
            monthly = summarize(group, weights if phase == "all" else None)
            summary.extend({**info, **r} for r in monthly)
    write_json(
        output / "sufficient.json", {"study": STUDY_SHA, "cuts": cuts, "daily": daily}
    )
    csv_file(output / "latency.csv", summary)
    csv_file(output / "clock.csv", clock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
