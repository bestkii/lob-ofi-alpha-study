"""Independent event replay and reconciliation with the stored UTC grids."""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

from ..ingest.bybit_downloader import atomic_path, sha256, write_json
from ..ingest.grid import book_messages
from ..ingest.pipeline import inspect_partition, midnight, partition

SYMBOLS = ("BTCUSDT", "ETHUSDT")
AUGUST = [date(2025, 8, 1) + timedelta(days=i) for i in range(31)]
DEPTH = 10


def event_path(root, symbol, day):
    return root / "execution" / "events" / symbol / str(day)


def read_columns(path, columns=None):
    table = pq.ParquetFile(path).read(columns=columns, use_threads=False)
    return {name: table[name].to_numpy() for name in table.column_names}


def save_columns(path, cols):
    with atomic_path(path) as tmp:
        pq.write_table(pa.table(cols), tmp, compression="zstd", row_group_size=32768)
    return sha256(path)


def digest(message):
    import hashlib

    return hashlib.sha256(
        json.dumps(message, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def replay_updates(stream, start, symbol, n):
    """Use independent price maps and a full sort on every change."""
    times = np.empty(n, dtype=np.int64)
    reset = np.zeros(n, dtype=bool)
    ok = np.zeros(n, dtype=bool)
    levels = np.full((n, 4, DEPTH), np.nan)
    last = None
    first = None
    count = 0
    bids, asks = {}, {}
    for msg in stream:
        t = int(msg["ts"])
        data = msg["data"]
        if data["s"] != symbol:
            raise ValueError("Wrong symbol in book archive")
        if first is None:
            first = digest(msg)
        last = msg
        if t >= start + 86400000:
            continue
        if msg["type"] == "snapshot":
            bids, asks = {}, {}
        for side, changes in ((bids, data["b"]), (asks, data["a"])):
            for p, q in changes:
                price = float(p)
                amount = float(q)
                if amount:
                    side[price] = amount
                else:
                    side.pop(price, None)
        if t < start:
            continue
        times[count] = t
        reset[count] = msg["type"] == "snapshot"
        bp = sorted(bids, reverse=True)[:DEPTH]
        ap = sorted(asks)[:DEPTH]
        if len(bp) == len(ap) == DEPTH and bp[0] < ap[0]:
            ok[count] = True
            levels[count, 0] = bp
            levels[count, 1] = [bids[p] for p in bp]
            levels[count, 2] = ap
            levels[count, 3] = [asks[p] for p in ap]
        count += 1
    if (
        count != n
        or not reset[0]
        or last["type"] != "snapshot"
        or np.any(np.diff(times) < 0)
    ):
        raise ValueError("Incomplete or unordered archive")
    events = {"ts": times, "reset": reset, "valid": ok}
    for j, field in enumerate(("bid_px", "bid_qty", "ask_px", "ask_qty")):
        for k in range(DEPTH):
            events[f"{field}_{k + 1}"] = levels[:, j, k]
    return events, first, digest(last)


def compare_book(events, grid):
    ticks = events["ts"]
    idx = np.searchsorted(ticks, grid["ts"], side="right") - 1
    when = np.where(idx >= 0, ticks[idx], -1)
    ok = (idx >= 0) & events["valid"][idx] & (grid["ts"] - when <= 2000)
    np.testing.assert_array_equal(grid["book_ts"], when)
    np.testing.assert_array_equal(grid["valid"], ok)
    np.testing.assert_array_equal(np.diff(idx, prepend=-1), grid["updates"])
    for key, values in events.items():
        if key.startswith(("bid_", "ask_")):
            np.testing.assert_array_equal(values[idx[ok]], grid[key][ok])
    return int(ok.sum())


def archive_prints(path, start, grid):
    table = pc.read_csv(
        path,
        read_options=pc.ReadOptions(use_threads=False),
        convert_options=pc.ConvertOptions(
            column_types={
                "timestamp": pa.int64(),
                "side": pa.string(),
                "price": pa.float64(),
                "rpi": pa.int8(),
                "volume": pa.float64(),
            }
        ),
    )
    t = table["timestamp"].to_numpy()
    use = (t >= start) & (t < start + 86400000)
    events = {
        "timestamp": t[use],
        "price": table["price"].to_numpy()[use],
        "size": table["volume"].to_numpy()[use],
        "buy": (table["side"].to_numpy()[use] == "buy"),
        "rpi": table["rpi"].to_numpy()[use].astype(bool),
    }
    bins = (events["timestamp"] - start) // 1000
    for key in (
        "trades",
        "rpi_trades",
        "buy_qty",
        "sell_qty",
        "rpi_buy_qty",
        "rpi_sell_qty",
    ):
        values = np.ones(len(bins)) if key.endswith("trades") else events["size"].copy()
        if key.startswith("rpi"):
            values[~events["rpi"]] = 0
        if "buy_" in key:
            values[~events["buy"]] = 0
        if "sell_" in key:
            values[events["buy"]] = 0
        np.testing.assert_allclose(
            np.bincount(bins, weights=values, minlength=len(grid[key])),
            grid[key],
            rtol=1e-12,
            atol=1e-13,
        )
    return events


def verify_changed_sequence(stream, opening):
    """Accept a different cross-sequence only with field-by-field book equality."""
    levels = {"b": {}, "a": {}}
    previous = None
    proof = None
    for packet in stream:
        current = packet["data"]
        if proof is not None:
            raise ValueError("Expected a terminal snapshot")
        if packet["type"] == "snapshot" and previous is not None:
            if (
                current["u"] != previous["u"]
                or current["seq"] <= previous["seq"]
                or digest(packet) != digest(opening)
            ):
                raise ValueError("Unverified day boundary")
            for side, expected in levels.items():
                observed = {float(k): float(v) for k, v in current[side]}
                if len(observed) != 200 or observed != expected:
                    raise ValueError("Terminal depth mismatch")
            proof = {
                "u": current["u"],
                "last_delta_seq": previous["seq"],
                "snapshot_seq": current["seq"],
                "matching_levels": 400,
                "next_opening": digest(opening),
            }
        else:
            for side, ladder in levels.items():
                for p, q in current[side]:
                    if float(q) > 0:
                        ladder[float(p)] = float(q)
                    else:
                        ladder.pop(float(p), None)
        previous = current
    if proof is None:
        raise ValueError("Missing terminal snapshot")
    return proof


def make_tape(root, symbol, day):
    folder = partition(root, symbol, day)
    m = inspect_partition(folder)
    if (
        m["symbol"] != symbol
        or m["day"] != str(day)
        or m["contract"]["depth"] != DEPTH
        or m["contract"]["stale_ms"] != 2000
    ):
        raise ValueError("Wrong partition specification")
    if set(m["review"]) - {
        "long_gaps",
        "stale_ms",
        "empty_minutes",
        "minutes_without_trades",
        "no_repeated_snapshot",
    }:
        raise ValueError(f"Review before replay {symbol} {day}: {m['review']}")
    destination = event_path(root, symbol, day)
    marker = destination / "verified.json"
    key = sha256(folder / "manifest.json")
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf8"))
        if saved["manifest"] != key or any(
            sha256(destination / k) != v for k, v in saved["artifacts"].items()
        ):
            raise ValueError("Event cache changed")
        return saved
    paths = {
        k: root / "raw_cache" / symbol / Path(v["url"]).name
        for k, v in m["inputs"].items()
    }
    if any(sha256(p) != m["inputs"][k]["sha256"] for k, p in paths.items()):
        raise ValueError("Archive changed")
    extra = {}
    if "no_repeated_snapshot" in m["review"]:
        if day >= AUGUST[-1]:
            raise ValueError("Following snapshot outside study")
        path = (
            root
            / "raw_cache"
            / symbol
            / f"{day + timedelta(days=1)}_{symbol}_ob200.data.zip"
        )
        opening = next(book_messages(path))
        extra["boundary_proof"] = verify_changed_sequence(
            book_messages(paths["spot_ob200"]), opening
        )
    start = midnight(day)
    events, first, last = replay_updates(
        book_messages(paths["spot_ob200"]), start, symbol, m["book"]["events"]
    )
    valid = compare_book(events, read_columns(folder / "book.parquet"))
    prints = archive_prints(
        paths["spot_trades"], start, read_columns(folder / "trades.parquet")
    )
    t = events["ts"]
    breaks = np.flatnonzero((np.diff(t) > 2000) | events["reset"][1:]) + 1
    spans = [[int(t[k - 1]), int(t[k])] for k in breaks]
    if (
        int(np.maximum(np.diff(t) - 2000, 0).sum())
        + max(0, start + 86400000 - int(t[-1]) - 2000)
        != m["book"]["stale_ms"]
    ):
        raise ValueError("Stale-period accounting mismatch")
    record = {
        **extra,
        "symbol": symbol,
        "day": str(day),
        "manifest": key,
        "first": first,
        "last": last,
        "valid_seconds": valid,
        "breaks_ms": spans,
        "book_count": len(t),
        "trade_count": len(prints["price"]),
        "artifacts": {
            "quotes.parquet": save_columns(destination / "quotes.parquet", events),
            "prints.parquet": save_columns(destination / "prints.parquet", prints),
        },
    }
    write_json(marker, record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    for symbol, day in [(s, d) for s in SYMBOLS for d in AUGUST][
        args.offset :: args.stride
    ]:
        target = partition(args.root, symbol, day) / "manifest.json"
        deadline = time.monotonic() + args.wait_seconds
        while not target.is_file():
            if time.monotonic() > deadline:
                raise FileNotFoundError(target)
            time.sleep(4)
        result = make_tape(args.root, symbol, day)
        print(
            symbol,
            day,
            result["valid_seconds"],
            "valid seconds",
            len(result["breaks_ms"]),
            "interruptions",
            flush=True,
        )


if __name__ == "__main__":
    main()
