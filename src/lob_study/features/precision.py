"""Diagnostic fixed-point order flow. Kept outside the frozen training path."""

import numpy as np

MICRO = 1_000_000
WINDOWS = (1, 5, 20, 60)


def units(quantities):
    """The observed quantity grid must be verified before using this transformation."""
    raw = quantities * MICRO
    rounded = np.rint(raw)
    if (
        not np.isfinite(raw).all()
        or np.any(np.abs(raw - rounded) > 1e-4)
        or np.max(np.abs(rounded), initial=0) > 1e12
    ):
        raise ValueError("Off-grid or unsafe base quantity")
    return rounded.astype(np.int64)


def flows(events, book, level):
    """Compute net changes in millionths of a base unit, then sum by UTC second."""
    t = events["ts"]
    if len(t) > 1_000_000 or not events["valid"].all():
        raise ValueError("Expect at most one million complete events a day")
    slots = (t - (book["ts"][0] - 999)) // 1000
    if not (np.all(np.diff(t) >= 0) and slots[0] >= 0 and slots[-1] < len(book["ts"])):
        raise ValueError("Invalid event clock")
    values = np.zeros(len(t) - 1, dtype=np.int64)
    for sign, side in [(1, "bid"), (-1, "ask")]:
        q = units(events[f"{side}_qty_{level}"])
        change = sign * np.diff(events[f"{side}_px_{level}"])
        values += sign * np.where(
            change > 0, q[1:], np.where(change < 0, -q[:-1], np.diff(q))
        )
    grid = np.zeros(len(book["ts"]), dtype=np.int64)
    np.add.at(grid, slots[1:], values)
    source = book[f"ofi_{level}"]
    finite = np.isfinite(source)
    np.testing.assert_array_equal(grid[finite], units(source[finite]))
    grid[~finite] = 0
    return grid


def normalized_windows(grid, idx, denominator):
    """Only complete histories may enter this function. Median is in micro-units."""
    if not np.all(denominator > 0) or np.any(idx < max(WINDOWS) - 1):
        raise ValueError("Invalid OFI history")
    running = np.r_[np.int64(0), np.cumsum(grid, dtype=np.int64)]
    return {
        w: np.clip((running[idx + 1] - running[idx + 1 - w]) / denominator, -5, 5)
        for w in WINDOWS
    }
