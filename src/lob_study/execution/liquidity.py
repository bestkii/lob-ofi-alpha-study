"""Point-in-time access to the displayed market. Unit of time is one millisecond."""

from __future__ import annotations

import numpy as np


class Book:
    def __init__(self, quotes, depth=10):
        self.ts = quotes["ts"]
        if not len(self.ts) or (np.diff(self.ts) < 0).any():
            raise ValueError("Missing or out-of-order book")
        self.valid = quotes["valid"].copy()
        self.prices, self.sizes, self.total = {}, {}, {}
        for side, name in [(1, "ask"), (-1, "bid")]:
            px, qty = [
                np.column_stack(
                    [quotes[f"{name}_{field}_{i + 1}"] for i in range(depth)]
                )
                for field in ("px", "qty")
            ]
            self.valid &= (
                (px > 0) & (qty > 0) & np.isfinite(px) & np.isfinite(qty)
            ).all(axis=1)
            self.valid &= (np.diff(px, axis=1) * side > 0).all(axis=1)
            self.prices[side] = px
            self.sizes[side] = qty
            self.total[side] = qty.sum(axis=1)
        self.bid = self.prices[-1][:, 0]
        self.ask = self.prices[1][:, 0]
        self.valid &= self.ask > self.bid
        self.mid = (self.bid + self.ask) / 2
        self.last_in_ms = np.r_[np.diff(self.ts) != 0, True]

    def asof(self, when):
        index = np.searchsorted(self.ts, when, side="right") - 1
        valid = (index >= 0) & self.valid[index] & (when - self.ts[index] <= 2000)
        return index, valid

    def midpoint(self, when):
        index, ok = self.asof(when)
        return np.where(ok, self.mid[index], np.nan)

    def touch(self, side, index):
        return np.where(side == 1, self.ask[index], self.bid[index])

    def levels(self, side, index):
        def gather(fields):
            return np.where((side == 1)[:, None], fields[1][index], fields[-1][index])

        return gather(self.prices), gather(self.sizes)

    def open_position(self, side, index, amount):
        """Enter by quote notional, giving base quantity and entry VWAP."""
        if amount <= 0:
            raise ValueError("Non-positive notional")
        px, qty = self.levels(side, index)
        value = px * qty
        prior = np.cumsum(value, axis=1) - value
        base = (np.clip(amount - prior, 0, value) / px).sum(axis=1)
        ok = value.sum(axis=1) >= amount * (1 - 1e-13)
        return ok, base, amount / base

    def later(self, index, side, base):
        """First feasible as-of book strictly after the failed exit attempt."""
        for i in range(index + 1, len(self.ts), 256):
            window = slice(i, i + 256)
            ok = (
                self.valid[window]
                & self.last_in_ms[window]
                & (self.total[side][window] >= base * (1 - 1e-13))
            )
            if ok.any():
                return i + ok.argmax()
        return -1

    def close_position(self, side, when, base, filled):
        """Close by base quantity. Never silently shrink or drop an open position."""
        index, ok = self.asof(when)
        gap = filled & ~ok
        capacity = np.where(side == 1, self.total[1][index], self.total[-1][index])
        shallow = filled & ok & (capacity < base * (1 - 1e-13))
        closed = when.copy()
        for i in np.flatnonzero(gap | shallow):
            index[i] = self.later(index[i], side[i], base[i])
            closed[i] = self.ts[index[i]] if index[i] >= 0 else -1
        px, qty = self.levels(side, index)
        remaining = base[:, None] - (np.cumsum(qty, axis=1) - qty)
        vwap = (np.clip(remaining, 0, qty) * px).sum(axis=1) / base
        return closed, index, vwap, gap, shallow


def first_crossings(book, prints, post, until, side, resting):
    """First strict trade-through or quote-through after posting, including expiry."""
    ts = prints["timestamp"]
    if (np.diff(ts) < 0).any():
        raise ValueError("Unordered prints")
    q0, q1 = np.searchsorted(book.ts, [post, until], side="right")
    p0, p1 = np.searchsorted(ts, [post, until], side="right")
    quote = until + 1
    non_rpi = quote.copy()
    all_trades = quote.copy()
    for i, s in enumerate(side):
        if not np.isfinite(resting[i]):
            continue
        part = slice(q0[i], q1[i])
        through = (
            (book.ask[part] < resting[i]) if s == 1 else (book.bid[part] > resting[i])
        )
        hits = book.valid[part] & through
        if hits.any():
            quote[i] = book.ts[q0[i] + hits.argmax()]
        part = slice(p0[i], p1[i])
        hits = (prints["buy"][part] == (s < 0)) & (
            s * (prints["price"][part] - resting[i]) < 0
        )
        if hits.any():
            all_trades[i] = ts[p0[i] + hits.argmax()]
            hits &= ~prints["rpi"][part]
            if hits.any():
                non_rpi[i] = ts[p0[i] + hits.argmax()]
    return {
        "quote": quote,
        "quote_or_non_rpi": np.minimum(quote, non_rpi),
        "quote_or_all": np.minimum(quote, all_trades),
    }
