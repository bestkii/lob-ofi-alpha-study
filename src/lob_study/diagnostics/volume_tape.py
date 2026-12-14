"""Event-time trade inputs with a hypothetical availability lag. Never used for trading."""

from __future__ import annotations

import numpy as np

from ..features.precision import MICRO, WINDOWS, units

HOUR = 3600000
DELAYS = (0, 25, 50, 100, 150, 200, 250, 500, 1000, 5000)


class VolumeTape:
    """Exact cumulative signed and unsigned base quantities in millionths."""

    def __init__(self, prints, start):
        self.t = prints["timestamp"]
        self.start = start
        qty = units(prints["size"])
        if (
            not len(qty)
            or len(qty) > 8_000_000
            or self.t[0] < start
            or self.t[-1] >= start + 86400000
            or np.any(np.diff(self.t) < 0)
            or np.any(qty <= 0)
        ):
            raise ValueError("Invalid daily prints")
        self.prefix = {}
        for ex in (False, True):
            amount = np.where(prints["rpi"] & ex, 0, qty)
            self.prefix[ex] = (
                np.r_[0, np.cumsum(amount)],
                np.r_[0, np.cumsum(np.where(prints["buy"], amount, -amount))],
            )

    def indices(self, t):
        return np.searchsorted(self.t, t, side="right")

    def reconcile(self, grid):
        cut = grid["trade_time"]
        if not np.array_equal(cut, self.start + np.arange(86400) * 1000 + 999):
            raise ValueError("Expected UTC trade seconds")
        end = np.r_[0, self.indices(cut)]
        np.testing.assert_array_equal(np.diff(end), grid["trades"])
        for ex, (total, signed) in self.prefix.items():
            for side, sign in (("buy", 1), ("sell", -1)):
                expected = grid[side + "_qty"]
                if ex:
                    expected = expected - grid["rpi_" + side + "_qty"]
                actual = (np.diff(total[end]) + sign * np.diff(signed[end])) / (
                    2 * MICRO
                )
                np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-10)

    def features(self, t, lag):
        cutoff = t - lag
        if (
            lag < 0
            or cutoff[0] < self.start + HOUR - 1
            or cutoff[-1] >= self.start + 86400000
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("Expected full prior hour")
        end = self.indices(cutoff)
        begin = self.indices(cutoff - HOUR)
        left = {w: self.indices(cutoff - 1000 * w) for w in WINDOWS}
        out = {}
        for ex, (total, signed) in self.prefix.items():
            prefix = "ex_" if ex else "all_"
            hour = total[end] - total[begin]
            for w in WINDOWS:
                n = total[end] - total[left[w]]
                flow = signed[end] - signed[left[w]]
                out[f"{prefix}tfi_{w}s"] = np.divide(
                    flow, n, out=np.zeros(len(t)), where=n != 0
                )
                average = (hour / MICRO) / 3600
                out[f"{prefix}log_intensity_{w}s"] = np.log1p(n / MICRO) - np.log1p(
                    w * average
                )
        return out
