"""Replay all pre-specified scenarios, retaining additive daily statistics."""

from __future__ import annotations

import argparse
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

from ..ingest.bybit_downloader import sha256, write_json
from ..models import holdout
from ..models.holdout import locked_inputs, read_json
from . import liquidity, policy
from .liquidity import Book
from .policy import MARKS, Window, decisions, select
from .tape import AUGUST, SYMBOLS, event_path, read_columns, save_columns

CONFIG = Path("configs/august_protocol.yaml")
PROTOCOL_SHA = "69c2c8455e5273d6ed2029177a80444f6df9fbc7cb3532379540e4fa6389d3dc"
DIMENSIONS = ("symbol", "day", "h", "style", "rule", "direction", "delay", "amount")
SUMS = (
    "decision_bps",
    "delayed_bps",
    "actual_bps",
    "touch_bps",
    "gross_bps",
    "exit_ratio",
    "entry_slip",
    "exit_slip",
    "wait_ms",
)
COUNTS = ("fresh", "accepted", "filled", "reversed", "gap_exit", "depth_exit")


def totals(orders, trigger_count):
    n = len(orders["ts"])
    done = orders["filled"]
    if np.any(orders["release_ms"][:-1] > orders["ts"][1:]):
        raise ValueError("Overlapping exposure")
    if not np.all(orders["exit_ms"][done] >= orders["scheduled_ms"][done]):
        raise ValueError("Exit before schedule")
    if not np.all(orders["exit_ratio"][done] > 0):
        raise ValueError("Non-positive turnover")
    for k in ("entry_slip", "exit_slip"):
        if np.any(orders[k][done] < -1e-7):
            raise ValueError("Price improvement while walking depth")
    stats = {"triggers": trigger_count, "attempts": n}
    stats["overnight"] = int(
        (done & (orders["exit_ms"] // 86400000 > orders["ts"] // 86400000)).sum()
    )
    stats.update({k: int(orders[k].sum()) for k in COUNTS})
    for k in SUMS:
        values = orders[k][done]
        if not np.isfinite(values).all():
            raise ValueError(f"Missing {k} on a completed order")
        stats[k] = float(values.sum())
    for k in ("opportunity", *(f"mark{h}" for h in MARKS)):
        sample = orders.get(k, np.empty(0))
        stats[k] = float(np.nansum(sample))
        stats[f"{k}_n"] = int(np.isfinite(sample).sum())
    for label, keep in [
        ("long", orders["side"] > 0),
        ("short", orders["side"] < 0),
        ("on_time", orders["wait_ms"] == 0),
        ("no_gap", ~orders["gap_exit"]),
    ]:
        subset = done & keep
        stats[label + "_n"] = int(subset.sum())
        for k in ("gross_bps", "exit_ratio"):
            stats[label + "_" + k] = float(orders[k][subset].sum())
    if stats["filled"] != stats["on_time_n"] + stats["depth_exit"] + stats["gap_exit"]:
        raise ValueError("Counts fail to reconcile")
    return stats


def summarize(meta, cand, count, long=False):
    try:
        selected = select(cand, long)
    except policy.UnresolvedExit as exc:
        k = exc.index
        return (
            meta,
            None,
            {
                field: cand[field][k].item()
                for field in (
                    "ts",
                    "post_ms",
                    "fill_ms",
                    "scheduled_ms",
                    "side",
                    "base",
                    "entry_price",
                )
            },
        )
    return meta, totals(selected, count), selected


def scenarios(book, prints, forecasts, cfg, protocol):
    """Yield metadata, aggregate statistics and attempted orders in execution order."""
    execution = cfg["execution"]
    if (
        protocol["maker"]["expiry_fraction"] != 0.5
        or tuple(protocol["maker"]["markouts_seconds"]) != MARKS
    ):
        raise ValueError("Unknown maker clock")
    for h in protocol["horizons_seconds"]:
        d = decisions(forecasts, h)
        n = len(d["ts"])
        buys = int((d["side"] > 0).sum())
        for delay in execution["latency_ms_grid"]:
            w = Window(book, d, h, delay)
            hits = w.passive(prints)
            for size in execution["notional_usd_grid"]:
                entry = w.open_market(size)
                key = {"h": h, "delay": delay, "amount": size}
                for rule in protocol["taker"]["exits"]:
                    cand = w.candidate(size, entry=entry, reverse=rule == "reversal")
                    for kind in protocol["taker"]["directions"]:
                        long = kind == "long_only"
                        meta = dict(key, style="taker", rule=rule, direction=kind)
                        yield summarize(meta, cand, buys if long else n, long)
                for rule in protocol["maker"]["through"]:
                    meta = dict(key, style="maker", rule=rule, direction="symmetric")
                    yield summarize(meta, w.candidate(size, first=hits[rule]), n)


def anchor(meta, protocol):
    a = protocol["anchor"]
    return (
        meta["amount"] == a["notional_usdt"]
        and meta["delay"] == a["latency_ms"]
        and meta["direction"] == "symmetric"
        and (meta["style"] == "maker" or meta["rule"] == a["exit"])
    )


def code_hashes():
    if sha256(CONFIG) != PROTOCOL_SHA:
        raise ValueError("Protocol changed after scoring")
    paths = [Path(p) for p in (__file__, liquidity.__file__, policy.__file__)]
    return {p.name: sha256(p) for p in paths}


def day_path(root, symbol, day):
    return root / "august" / "replay" / symbol / str(day)


def verify_source(root, symbol, day):
    source = root / "august" / "forecasts" / symbol / f"{day}.parquet"
    marker = source.with_suffix(".json")
    meta = read_json(marker)
    folder = event_path(root, symbol, day)
    proof = folder / "verified.json"
    if meta["identity"] != {
        "symbol": symbol,
        "day": str(day),
        "inference_code": sha256(Path(holdout.__file__)),
        "protocol": PROTOCOL_SHA,
        "freeze": holdout.PIN,
        "events": sha256(proof),
    }:
        raise ValueError("Unverified forecasts")
    if sha256(source) != meta["sha256"] or any(
        sha256(folder / name) != v for name, v in read_json(proof)["artifacts"].items()
    ):
        raise ValueError("Tape or forecast changed")
    return {"forecast": sha256(marker), "engine": code_hashes()}


def next_day(day):
    return day + timedelta(days=1) if day < AUGUST[-1] else None


def join_quotes(quotes, extra, limit):
    """Use the next day's pre-decision window solely to liquidate outstanding positions."""
    if quotes["ts"][-1] >= extra["ts"][0]:
        raise ValueError("Overlapping book partitions")
    n = np.searchsorted(extra["ts"], limit, side="right")
    return {k: np.concatenate([v, extra[k][:n]]) for k, v in quotes.items()}


def replay_identity(root, symbol, day):
    identity = verify_source(root, symbol, day)
    after = next_day(day)
    if after:
        following = verify_source(root, symbol, after)
        last = read_json(event_path(root, symbol, day) / "verified.json")["last"]
        first = read_json(event_path(root, symbol, after) / "verified.json")["first"]
        if last != first:
            raise ValueError("Non-matching daily boundary")
        identity["liquidation_window"] = following["forecast"]
    return identity


def inputs(root, symbol, day, extend=False):
    folder = event_path(root, symbol, day)
    quotes = read_columns(folder / "quotes.parquet")
    after = next_day(day)
    if extend and after:
        limit = read_columns(
            root / "august" / "forecasts" / symbol / f"{after}.parquet", ["ts"]
        )["ts"][0]
        extra = read_columns(event_path(root, symbol, after) / "quotes.parquet")
        quotes = join_quotes(quotes, extra, limit)
        del extra
    book = Book(quotes)
    prints = read_columns(folder / "prints.parquet")
    forecasts = read_columns(root / "august" / "forecasts" / symbol / f"{day}.parquet")
    np.testing.assert_array_equal(book.midpoint(forecasts["ts"]), forecasts["mid"])
    return book, prints, forecasts


def replay_day(root, symbol, day, cfg, protocol):
    dest = day_path(root, symbol, day)
    marker = dest / "receipt.json"
    identity = replay_identity(root, symbol, day)
    if marker.exists():
        record = read_json(marker)
        if identity != record["identity"] or any(
            sha256(dest / k) != v for k, v in record["outputs"].items()
        ):
            raise ValueError(f"Execution cache changed at {symbol} {day}")
        return record
    book, prints, forecasts = inputs(root, symbol, day, extend=True)
    rows = []
    failures = []
    evidence = {}
    for meta, stats, orders in scenarios(book, prints, forecasts, cfg, protocol):
        if stats is None:
            failures.append({**meta, **orders})
            continue
        rows.append({"symbol": symbol, "day": str(day), **meta, **stats})
        if anchor(meta, protocol):
            name = f"{meta['style']}-{meta['rule']}-{meta['h']}s.parquet"
            evidence[name] = save_columns(dest / name, orders)
    if len(rows) + len(failures) != 280 or len(evidence) != 8:
        raise ValueError("Unexpected scenario grid")
    columns = {k: [row[k] for row in rows] for k in rows[0]}
    evidence["daily.parquet"] = save_columns(dest / "daily.parquet", columns)
    record = {
        "unresolved": failures,
        "identity": identity,
        "outputs": evidence,
        "day": str(day),
        "symbol": symbol,
    }
    write_json(marker, record)
    return record


def run(root, wait):
    cfg, protocol, *_ = locked_inputs(root)
    seen = []
    for symbol in SYMBOLS:
        for day in AUGUST:
            receipt = (
                root / "august" / "forecasts" / symbol / f"{next_day(day) or day}.json"
            )
            deadline = time.monotonic() + wait
            while not receipt.exists():
                if time.monotonic() > deadline:
                    raise FileNotFoundError(receipt)
                time.sleep(4)
            start = time.monotonic()
            seen.append(replay_day(root, symbol, day, cfg, protocol))
            print(
                symbol,
                day,
                "280 cases",
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )
    write_json(root / "august" / "execution_manifest.json", seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    run(args.root, args.wait_seconds)
