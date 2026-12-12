"""Signal-driven counterfactual execution. No forecast can see order outcomes."""

from __future__ import annotations

import numpy as np

from .liquidity import first_crossings

MARKS = (1, 5, 10, 60)


class UnresolvedExit(ValueError):
    def __init__(self, index):
        super().__init__("Unresolved exit")
        self.index = int(index)


def decisions(forecasts, h):
    ts = forecasts["ts"]
    signal = forecasts[f"p{h}"]
    trigger = forecasts[f"trigger{h}"]
    if (
        np.any(np.diff(ts) <= 0)
        or not np.isfinite(signal).all()
        or np.any(signal[trigger] == 0)
    ):
        raise ValueError("Invalid signals")
    t = ts[trigger]
    side = np.sign(signal[trigger]).astype(np.int8)
    reverse = t + 1000 * h
    for s in (-1, 1):
        opposite = np.r_[ts[signal * s < 0], np.iinfo(np.int64).max]
        ix = side == s
        reverse[ix] = np.minimum(
            reverse[ix], opposite[np.searchsorted(opposite, t[ix], side="right")]
        )
    return {
        "ts": t,
        "side": side,
        "signal": signal[trigger],
        "reverse": reverse,
        **{k: forecasts[k][trigger] for k in ("spread", "vol", "mid")},
    }


def reservations(ts, side, release, long_only=False):
    """Apply the one-position constraint, including pending orders."""
    eligible = side > 0 if long_only else np.ones(len(ts), dtype=bool)
    if len(ts) < 2 or np.all((release[:-1] > 0) & (release[:-1] <= ts[1:])):
        chosen = eligible
    else:
        chosen = np.zeros(len(ts), dtype=bool)
        free = -1
        for k in np.flatnonzero(eligible):
            if ts[k] >= free:
                chosen[k] = True
                free = release[k]
    missing = np.flatnonzero(chosen & (release == -1))
    if missing.size:
        raise UnresolvedExit(missing[0])
    if (release[chosen] < ts[chosen]).any():
        raise ValueError("Noncausal release")
    return chosen


class Window:
    def __init__(self, book, signals, h, delay):
        self.book = book
        self.signals = signals
        self.side = signals["side"]
        self.post = signals["ts"] + delay
        self.fixed = self.post + h * 1000
        self.reverse = signals["reverse"] + delay
        self.expiry = self.post + h * 500
        self.index, self.fresh = book.asof(self.post)
        self.touch = book.touch(self.side, self.index)
        self.resting = np.where(self.fresh, book.touch(-self.side, self.index), np.nan)
        self.start_mid = book.mid[self.index]
        self.end_mid = book.midpoint(self.fixed)
        self.raw = (
            self.side
            * 1e4
            * (book.midpoint(signals["ts"] + h * 1000) / signals["mid"] - 1)
        )
        self.delayed = self.side * 1e4 * (self.end_mid / self.start_mid - 1)

    def open_market(self, amount):
        return self.book.open_position(self.side, self.index, amount)

    def passive(self, prints):
        return first_crossings(
            self.book, prints, self.post, self.expiry, self.side, self.resting
        )

    def candidate(self, amount, *, entry=None, reverse=False, first=None):
        """Compute potential outcomes independently. Apply reservations before aggregation."""
        if (entry is None) == (first is None):
            raise ValueError("Specify exactly one entry rule")
        book, side = self.book, self.side
        planned = self.reverse if reverse else self.fixed
        maker = first is not None
        if maker:
            accepted = self.fresh
            filled = accepted & (first <= self.expiry)
            vwap = self.resting
            base = amount / vwap
            price = self.resting
            fill_time = first
            release = np.where(accepted, self.expiry, self.post)
        else:
            deep, base, vwap = entry
            accepted = filled = self.fresh & deep
            price = self.touch
            fill_time = self.post
            release = self.post
        closed, idx, exit_price, gap, depth = book.close_position(
            -side, planned, base, filled
        )
        best_close = book.touch(-side, idx)
        actual = side * 1e4 * (book.mid[idx] / self.start_mid - 1)
        top = side * 1e4 * (best_close / price - 1)
        gross = side * 1e4 * (exit_price / vwap - 1)
        exit_ratio = exit_price / vwap
        result = {
            **self.signals,
            "post_ms": self.post,
            "fresh": self.fresh,
            "accepted": accepted,
            "filled": filled,
            "fill_ms": np.where(filled, fill_time, -1),
            "scheduled_ms": planned,
            "exit_ms": np.where(filled, closed, -1),
            "release_ms": np.where(filled, closed, release),
            "gap_exit": gap,
            "depth_exit": depth,
            "reversed": filled & (planned < self.fixed),
            "opportunity": np.where(accepted & ~filled, self.delayed, np.nan),
        }
        cols = {
            "base": base,
            "entry_price": vwap,
            "exit_price": exit_price,
            "decision_bps": self.raw,
            "delayed_bps": self.delayed,
            "actual_bps": actual,
            "touch_bps": top,
            "gross_bps": gross,
            "exit_ratio": exit_ratio,
            "wait_ms": closed - planned,
            "entry_slip": side * 1e4 * (vwap / price - 1),
            "exit_slip": side * 1e4 * (1 - exit_price / best_close),
        }
        if maker:
            for h in MARKS:
                mark = book.midpoint(fill_time + h * 1000)
                cols[f"mark{h}"] = side * 1e4 * (mark / vwap - 1)
        result.update({k: np.where(filled, v, np.nan) for k, v in cols.items()})
        return result


def select(candidates, long_only=False):
    choice = reservations(
        candidates["ts"], candidates["side"], candidates["release_ms"], long_only
    )
    return {k: v[choice] for k, v in candidates.items()}


def net(gross_bps, exit_ratio, entry_fee, exit_fee):
    return gross_bps - entry_fee - exit_fee * exit_ratio
