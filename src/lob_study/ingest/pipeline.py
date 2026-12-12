"""Day partitions committed as a unit after the Parquet round trip."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .bybit_downloader import HOSTS, fetch, sha256, write_json
from .grid import book_messages, replay
from .trades import aggregate, trade_rows


def midnight(day: date):
    return int(datetime.combine(day, time.min, tzinfo=UTC).timestamp()) * 1000


def partition(root, symbol, day):
    return root / "parquet" / f"symbol={symbol}" / f"date={day}"


def write_table(path: Path, columns: dict, clock: str):
    table = pa.table(columns).replace_schema_metadata({b"clock": clock.encode("ascii")})
    pq.write_table(table, path, compression="zstd", row_group_size=3600)
    check = pq.ParquetFile(path).read()
    if check.schema != table.schema or check.num_rows != table.num_rows:
        raise ValueError(f"Parquet schema mismatch: {path.name}")
    for name, col in columns.items():
        values = check[name].to_numpy()
        if values.dtype != col.dtype or not np.array_equal(values, col, equal_nan=True):
            raise ValueError(f"Parquet data mismatch: {path.name} {name}")
    return {
        "bytes": path.stat().st_size,
        "rows": table.num_rows,
        "sha256": sha256(path),
        "clock": clock,
    }


def inspect_partition(folder):
    record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name in ("book.parquet", "trades.parquet"):
        path = folder / name
        expected = record["outputs"][name]
        if (
            path.stat().st_size != expected["bytes"]
            or sha256(path) != expected["sha256"]
        ):
            raise ValueError(f"Parquet integrity failure: {path}")
    return record


def contract(config):
    if config["timestamp_alignment"] != "ts":
        raise ValueError("Only publication ts is permitted for the book")
    if not 1 <= config["top_k_levels"] <= 200 or config["stale_quote_threshold_ms"] < 0:
        raise ValueError("Invalid depth or stale threshold")
    return {
        "version": 1,
        "interval_ms": 1000,
        "depth": config["top_k_levels"],
        "stale_ms": config["stale_quote_threshold_ms"],
        "cutoff": "last millisecond UTC",
    }


def flags(book, trades):
    warnings = [
        name
        for name in (
            "untrusted",
            "crossed",
            "shallow",
            "update_id_breaks",
            "seq_backwards",
            "long_gaps",
            "stale_ms",
            "negative_latency",
            "snapshot_mismatches",
            "empty_minutes",
        )
        if book[name]
    ]
    if book["snapshot_checks"] == 0:
        warnings.append("no_repeated_snapshot")
    if trades["id_breaks"]:
        warnings.append("trade_id_breaks")
    if trades["empty_minutes"]:
        warnings.append("minutes_without_trades")
    return warnings


def build_day(root, config, symbol, day, *, offline=True):
    params = contract(config)
    folder = partition(root, symbol, day)
    archives = {
        key: fetch(root, config["endpoints"], key, symbol, day, offline=offline)
        for key in HOSTS
    }
    inputs = {k: pair[1] for k, pair in archives.items()}
    identity = {
        "day": day.isoformat(),
        "symbol": symbol,
        "inputs": inputs,
        "contract": params,
    }
    if folder.exists():
        saved = inspect_partition(folder)
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError(
                "Partition inputs or configuration changed. Use a fresh data root."
            )
        return saved
    start = midnight(day)
    books, audit = replay(
        book_messages(archives["spot_ob200"][0]),
        symbol,
        start,
        depth=params["depth"],
        stale_ms=params["stale_ms"],
    )
    trades, stats = aggregate(trade_rows(archives["spot_trades"][0]), start)
    if np.any(books["book_ts"] > books["ts"]):
        raise ValueError("Book from the future")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as staging:
        tmp = Path(staging) / "day"
        tmp.mkdir()
        outputs = {
            "book.parquet": write_table(
                tmp / "book.parquet", books, "publication ts (ms)"
            ),
            "trades.parquet": write_table(
                tmp / "trades.parquet", trades, "archive timestamp (ms), no publish ts"
            ),
        }
        record = {
            **identity,
            "book": audit,
            "trades": stats,
            "outputs": outputs,
            "review": flags(audit, stats),
        }
        write_json(tmp / "manifest.json", record)
        tmp.rename(folder)
    return record
