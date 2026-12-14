"""UTC second-end book grid and daily integrity counters."""

from __future__ import annotations

import json
import zipfile
from collections import Counter

import numpy as np

from .bybit_downloader import book_member
from .orderbook import Frame, OrderBook, accumulate_ofi


def book_messages(path):
    with zipfile.ZipFile(path) as archive, archive.open(book_member(archive)) as stream:
        for line in stream:
            yield json.loads(line)


def grid_times(start: int, seconds: int):
    return start + 999 + 1000 * np.arange(seconds, dtype=np.int64)


def empty_minutes(counts):
    return int(
        np.count_nonzero(np.add.reduceat(counts, np.arange(0, len(counts), 60)) == 0)
    )


def quantiles(values):
    pcts = (0, 50, 95, 99, 100)
    return {
        f"p{p}": int(v)
        for p, v in zip(pcts, np.percentile(values, pcts, method="nearest"))
    }


class BookGrid:
    def __init__(self, start, seconds, depth, stale_ms):
        self.depth = depth
        self.stale_ms = stale_ms
        self.end = start + seconds * 1000
        self.start = start
        self.data = {
            "ts": grid_times(start, seconds),
            "book_ts": np.full(seconds, -1, dtype=np.int64),
            "updates": np.zeros(seconds, dtype=np.int32),
            "valid": np.zeros(seconds, dtype=bool),
            "interrupted": np.zeros(seconds, dtype=bool),
        }
        self.levels = [
            tuple(np.full(seconds, np.nan) for _ in range(5)) for _ in range(depth)
        ]
        for i, arrays in enumerate(self.levels, 1):
            for name, a in zip(
                ("bid_px", "bid_qty", "ask_px", "ask_qty", "ofi"), arrays
            ):
                self.data[f"{name}_{i}"] = a
        self.index = 0
        self.prev: Frame | None = None
        self.flow = [0.0] * depth

    def advance(self, until):
        """Seal bins before the next event. A tick at the cutoff still belongs to the bin."""
        prev = self.prev
        while self.index < len(self.data["ts"]) and self.data["ts"][self.index] < until:
            i = self.index
            if prev:
                self.data["book_ts"][i] = prev.ts
                if (
                    prev.valid(self.depth)
                    and self.data["ts"][i] - prev.ts <= self.stale_ms
                ):
                    self.data["valid"][i] = True
                    for j, (bp, bq, ap, aq, ofi) in enumerate(self.levels):
                        bp[i], bq[i] = prev.bids[j]
                        ap[i], aq[i] = prev.asks[j]
                        if not self.data["interrupted"][i]:
                            ofi[i] = self.flow[j]
            self.index += 1
            self.flow = [0.0] * self.depth

    def push(self, frame):
        self.advance(frame.ts)
        prev = self.prev
        self.data["updates"][self.index] += 1
        if (
            frame.reset
            or prev is None
            or frame.ts - prev.ts > self.stale_ms
            or not frame.valid(self.depth)
            or not prev.valid(self.depth)
        ):
            self.data["interrupted"][self.index] = True
        else:
            accumulate_ofi(self.flow, prev, frame)
        self.prev = frame


def replay(messages, symbol, start, *, seconds=86400, depth=10, stale_ms=2000):
    """Read the full archive for integrity. Never feed its next-day tail into the grid."""
    grid = BookGrid(start, seconds, depth, stale_ms)
    book = OrderBook(symbol, depth)
    counts = Counter()
    delays, gaps = [], []
    for message in messages:
        frame = book.apply(message)
        t = frame.ts
        if not start <= t < grid.end:
            counts["outside_day"] += 1
            continue
        prev = grid.prev
        if prev:
            gap = t - prev.ts
            gaps.append(gap)
            counts["stale_ms"] += max(0, gap - stale_ms)
            counts["long_gaps"] += gap > stale_ms
            if not frame.reset:
                counts["seq_jumps"] += frame.seq > prev.seq + 1
                counts["seq_equal"] += frame.seq == prev.seq
                counts["seq_backwards"] += frame.seq < prev.seq
                counts["update_id_breaks"] += frame.u != prev.u + 1
        else:
            counts["leading_ms"] = t - start
        counts["snapshots"] += frame.reset
        counts["crossed"] += frame.crossed
        counts["untrusted"] += not frame.trusted
        counts["shallow"] += min(len(frame.bids), len(frame.asks)) < depth
        delays.append(t - int(message["cts"]))
        grid.push(frame)
    if not delays:
        raise ValueError("No book events for this UTC day")
    grid.advance(grid.end)
    counts["trailing_ms"] = grid.end - grid.prev.ts
    counts["stale_ms"] += max(0, counts["trailing_ms"] - stale_ms)
    result = {
        k: counts[k]
        for k in (
            "snapshots",
            "outside_day",
            "crossed",
            "untrusted",
            "shallow",
            "seq_jumps",
            "seq_equal",
            "seq_backwards",
            "update_id_breaks",
            "leading_ms",
            "trailing_ms",
            "stale_ms",
            "long_gaps",
        )
    }
    result.update(
        events=len(delays),
        latency_ms=quantiles(delays),
        negative_latency=sum(d < 0 for d in delays),
        spacing_ms=quantiles(gaps) if gaps else None,
        snapshot_checks=book.snapshot_checks,
        snapshot_mismatches=book.snapshot_mismatches,
        invalid_seconds=int((~grid.data["valid"]).sum()),
        empty_minutes=empty_minutes(grid.data["updates"]),
    )
    return grid.data, result
