"""Public spot prints have one archived timestamp, with no separate publish ts."""

import csv
import gzip
from math import isfinite

import numpy as np

from .grid import empty_minutes, grid_times


def trade_rows(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "timestamp", "price", "volume", "side", "rpi"]:
            raise ValueError("Unexpected spot trade header")
        yield from reader


def aggregate(rows, start, *, seconds=86400):
    """Keep prints on their own clock. Never silently join them as published quotes."""
    grid = {
        "trade_time": grid_times(start, seconds),
        "trades": np.zeros(seconds, dtype=np.int32),
        "rpi_trades": np.zeros(seconds, dtype=np.int32),
    }
    for name in ("buy_qty", "sell_qty", "rpi_buy_qty", "rpi_sell_qty"):
        grid[name] = np.zeros(seconds, dtype=np.float64)
    prev = prev_id = None
    outside = id_breaks = 0
    for row in rows:
        ts = int(row["timestamp"])
        if prev is not None and ts < prev:
            raise ValueError("Trade time moved backwards")
        prev = ts
        i = (ts - start) // 1000
        if not 0 <= i < seconds:
            outside += 1
            continue
        trade_id = int(row["id"])
        if prev_id is not None:
            if trade_id <= prev_id:
                raise ValueError("Non-increasing trade ID")
            id_breaks += trade_id != prev_id + 1
        prev_id = trade_id
        side = row["side"].lower()
        qty, price = float(row["volume"]), float(row["price"])
        if not (isfinite(price) and price > 0 and isfinite(qty) and qty > 0):
            raise ValueError("Invalid trade price or volume")
        if side not in ("buy", "sell") or row["rpi"] not in ("0", "1") or None in row:
            raise ValueError("Malformed trade or unsupported side/RPI flag")
        grid["trades"][i] += 1
        grid[side + "_qty"][i] += qty
        if row["rpi"] == "1":
            grid["rpi_trades"][i] += 1
            grid["rpi_" + side + "_qty"][i] += qty
    volume = float((grid["buy_qty"] + grid["sell_qty"]).sum())
    if volume == 0:
        raise ValueError("No trades for this UTC day")
    rpi = float((grid["rpi_buy_qty"] + grid["rpi_sell_qty"]).sum())
    count = int(grid["trades"].sum())
    rpi_count = int(grid["rpi_trades"].sum())
    return grid, {
        "events": count,
        "outside_day": outside,
        "id_breaks": id_breaks,
        "empty_minutes": empty_minutes(grid["trades"]),
        "volume_base": volume,
        "rpi_events": rpi_count,
        "rpi_volume_base": rpi,
        "rpi_share_by_count": rpi_count / count,
        "rpi_share_by_volume": rpi / volume,
        "clock": "timestamp (archive only, publication unverified)",
    }
