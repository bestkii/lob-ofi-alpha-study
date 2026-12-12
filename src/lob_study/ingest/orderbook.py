"""Rebuild L2 books from archive order. Only publication ts advances the clock."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite

Level = tuple[float, float]


def _update(levels: list[Level], changes: list):
    # Keep all 200 levels, even if the output only uses the top few.
    for raw_price, raw_size in changes:
        price, size = float(raw_price), float(raw_size)
        if not (isfinite(price) and price > 0 and isfinite(size) and size >= 0):
            raise ValueError("Invalid price or size")
        at = bisect_left(levels, (price,))
        exists = at < len(levels) and levels[at][0] == price
        if size == 0:
            if exists:
                del levels[at]
        elif exists:
            levels[at] = (price, size)
        else:
            levels.insert(at, (price, size))


@dataclass(slots=True)
class Frame:
    ts: int
    u: int
    seq: int
    bids: list[Level]
    asks: list[Level]
    reset: bool
    trusted: bool

    @property
    def crossed(self):
        return bool(self.bids and self.asks and self.bids[0][0] >= self.asks[0][0])

    def valid(self, k):
        return (
            self.trusted and len(self.bids) == len(self.asks) == k and not self.crossed
        )


class OrderBook:
    def __init__(self, symbol: str, depth: int):
        self.symbol = symbol
        self.depth = depth
        self.bids: list[Level] = []
        self.asks: list[Level] = []
        self.last: Frame | None = None
        self.snapshot_checks = self.snapshot_mismatches = 0

    def apply(self, msg: dict) -> Frame:
        data = msg["data"]
        if data["s"] != self.symbol or msg["topic"] != f"orderbook.200.{self.symbol}":
            raise ValueError("Unexpected order book symbol or depth")
        if msg["type"] not in ("snapshot", "delta"):
            raise ValueError("Unsupported order book message")
        ts, u, seq = int(msg["ts"]), int(data["u"]), int(data["seq"])
        prev = self.last
        if prev and ts < prev.ts:
            raise ValueError("Publication timestamp moved backwards")
        reset = msg["type"] == "snapshot"
        if reset:
            old = self.bids, self.asks
            self.bids, self.asks = [], []
            trusted = True
        else:
            # A seq jump alone is normal across depths. An update-ID discontinuity
            # quarantines this chain until the next complete snapshot.
            trusted = bool(
                prev and prev.trusted and u == prev.u + 1 and seq >= prev.seq and u != 1
            )
        _update(self.bids, data["b"])
        _update(self.asks, data["a"])
        if reset and prev and prev.u == u and prev.seq == seq:
            self.snapshot_checks += 1
            self.snapshot_mismatches += old != (self.bids, self.asks)
        self.last = Frame(
            ts,
            u,
            seq,
            self.bids[-self.depth :][::-1],
            self.asks[: self.depth],
            reset,
            trusted,
        )
        return self.last


def accumulate_ofi(total, before: Frame, after: Frame):
    """Sum rank-wise bid contribution minus ask contribution, including ties."""
    for i, ((bp, bq), (ap, aq), (bp0, bq0), (ap0, aq0)) in enumerate(
        zip(after.bids, after.asks, before.bids, before.asks, strict=True)
    ):
        total[i] += (
            (bq if bp >= bp0 else 0.0)
            - (bq0 if bp <= bp0 else 0.0)
            - (aq if ap <= ap0 else 0.0)
            + (aq0 if ap >= ap0 else 0.0)
        )
