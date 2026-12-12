"""Causal one-second transforms. Forward labels and trade-time proxies stay separate."""

from __future__ import annotations

from bisect import bisect_left, insort

import numpy as np


def _sum(x, w):
    out = np.full(len(x), np.nan)
    if not 1 <= w <= len(x):
        return out
    ok = np.isfinite(x)
    prefix = np.r_[0.0, np.cumsum(np.where(ok, x, 0.0))]
    counts = np.r_[0, np.cumsum(ok)]
    out[w - 1 :] = np.where(
        counts[w:] - counts[:-w] == w, prefix[w:] - prefix[:-w], np.nan
    )
    return out


def _median(x, window):
    """Exact trailing median, requiring a complete uninterrupted history."""
    out = np.full(len(x), np.nan)
    ordered = []
    left, right = (window - 1) // 2, window // 2
    for i, v in enumerate(x):
        if not np.isfinite(v):
            ordered.clear()
            continue
        if len(ordered) == window:
            del ordered[bisect_left(ordered, x[i - window])]
        insort(ordered, v)
        if len(ordered) == window:
            out[i] = (ordered[left] + ordered[right]) / 2
    return out


def _trailing_return(mid, w, clean):
    result = np.full(len(mid), np.nan)
    if w < len(mid):
        # The left-hand endpoint can be the opening snapshot.
        valid = _sum(clean.astype(float), w)[w:] == w
        result[w:] = np.where(valid, 1e4 * np.log(mid[w:] / mid[:-w]), np.nan)
    return result


def book_features(book, cfg):
    """Dimensions are ratios or bps. 'interrupted' also masks intrasecond resets and crossings."""
    if not np.all(np.diff(book["ts"]) == 1000) or np.any(book["book_ts"] > book["ts"]):
        raise ValueError("Expected an as-of one-second grid")
    clean = book["valid"] & ~book["interrupted"]
    bid, ask = book["bid_px_1"], book["ask_px_1"]
    mid = (bid + ask) / 2
    spread = ask - bid
    out = {"spread_bps": 1e4 * spread / mid}
    for w in cfg["return_windows_seconds"]:
        out[f"ret_{w}s_bps"] = _trailing_return(mid, w, clean)
    r5 = _trailing_return(mid, 5, clean)
    for w in cfg["vol_windows_seconds"]:
        if w % 5:
            raise ValueError("Realized volatility needs a multiple of five seconds")
        rv = np.full(len(mid), np.nan)
        for phase in range(5):
            rv[phase::5] = np.sqrt(np.maximum(0, _sum(r5[phase::5] ** 2, w // 5)))
        out[f"rv_{w}s_bps"] = rv
    norm = cfg["normalization_window_seconds"]
    limit = cfg["clip_zscore"]
    imbalance, depth = np.zeros(len(mid)), np.zeros(len(mid))
    for level in range(1, 11):
        b, a = book[f"bid_qty_{level}"], book[f"ask_qty_{level}"]
        weight = np.exp(-cfg["depth_decay_alpha"] * (level - 1))
        imbalance += weight * (b - a)
        depth += weight * (b + a)
        if level in (1, 5, 10):
            out[f"qi_{level}"] = imbalance / depth
        denominator = _median(np.where(clean, b + a, np.nan), norm)
        for w in cfg["ofi_windows_seconds"]:
            flow = _sum(book[f"ofi_{level}"], w)
            out[f"ofi_l{level}_{w}s"] = np.clip(flow / denominator, -limit, limit)
    # (microprice - mid) / spread simplifies exactly to half the L1 imbalance.
    out["micro_skew"] = out["qi_1"] / 2
    return out


def trade_proxies(trades, cfg, *, exclude_rpi):
    """Descriptive event-time features only. The CSV cannot verify publication time."""
    if not np.all(np.diff(trades["trade_time"]) == 1000):
        raise ValueError("Expected one-second archive trade bins")
    b, s = trades["buy_qty"], trades["sell_qty"]
    if exclude_rpi:
        b = np.maximum(0, b - trades["rpi_buy_qty"])
        s = np.maximum(0, s - trades["rpi_sell_qty"])
    norm = cfg["normalization_window_seconds"]
    average = _sum(b + s, norm) / norm
    out = {}
    for w in cfg["tfi_windows_seconds"]:
        buy, sell = _sum(b, w), _sum(s, w)
        total = buy + sell
        out[f"tfi_{w}s"] = np.divide(
            buy - sell, total, out=np.zeros_like(total), where=total != 0
        )
        out[f"log_intensity_{w}s"] = np.log1p(total) - np.log1p(w * average)
    return out
