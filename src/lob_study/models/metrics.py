"""Validation metrics in raw basis points. Fixed UTC phases avoid interval overlap."""

import numpy as np


def zero_r2(y, p):
    denom = np.sum(y * y)
    return float(1 - np.sum((y - p) ** 2) / denom) if denom > 0 else None


def nw_mean_t(values, lag, positions=None):
    """Bartlett HAC t for a zero mean. Missing UTC slots contribute zero score."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return None
    center = v - v.mean()
    if positions is not None:
        pos = np.asarray(positions) - positions[0]
        if np.any(np.diff(pos) <= 0):
            raise ValueError("Non-increasing clock slots")
        center = np.zeros(pos[-1] + 1)
        center[pos] = v - v.mean()
    variance = np.sum(center * center)
    for k in range(1, min(lag + 1, len(center))):
        variance += 2 * (1 - k / (lag + 1)) * np.sum(center[:-k] * center[k:])
    if variance <= 0:
        return None
    return float(v.sum() / np.sqrt(variance))


def per_day(ts, y, p):
    days = ts // 86400000
    split = np.flatnonzero(np.diff(days)) + 1
    results = []
    for idx in np.split(np.arange(len(ts)), split):
        a, b = y[idx], p[idx]
        ca, cb = a - a.mean(), b - b.mean()
        denom = np.sqrt(np.sum(ca**2) * np.sum(cb**2))
        ic = float(np.sum(ca * cb) / denom) if denom else None
        results.append(
            {
                "day": str(np.datetime64(int(days[idx[0]]), "D")),
                "n": len(idx),
                "ic": ic,
                "r2": zero_r2(a, b),
                "sse": float(np.sum((a - b) ** 2)),
                "zero_sse": float(np.sum(a**2)),
            }
        )
    return results


def metrics(ts, y, p, horizon, step, daily_lag):
    if len(ts) == 0 or np.any((ts + 1) % (1000 * step)):
        raise ValueError("Empty or off-phase evaluation grid")
    daily = per_day(ts, y, p)
    ics = np.array([r["ic"] for r in daily if r["ic"] is not None])
    gain = y * y - (y - p) ** 2
    lag = max(1, int(np.ceil(horizon / step)))
    return {
        "n": len(y),
        "step_seconds": step,
        "r2": zero_r2(y, p),
        "rmse_bps": float(np.sqrt(np.mean((y - p) ** 2))),
        "zero_rmse_bps": float(np.sqrt(np.mean(y**2))),
        "mean_daily_ic": float(ics.mean()) if len(ics) else None,
        "ic_ir": float(ics.mean() / ics.std(ddof=1))
        if len(ics) > 1 and ics.std() > 0
        else None,
        "ic_days": len(ics),
        "ic_positive_days": sum(int(i > 0) for i in ics),
        "r2_positive_days": sum(
            1 for r in daily if r["r2"] is not None and r["r2"] > 0
        ),
        "ic_nw_t": nw_mean_t(ics, daily_lag),
        "gain_nw_t": nw_mean_t(gain, lag, ts // (step * 1000)),
        "gain_nw_lag": lag,
    }, daily


def deciles(y, p, spread):
    edges = np.quantile(p, np.arange(1, 10) / 10)
    groups = np.searchsorted(edges, p, side="right")
    rows = []
    for i in range(10):
        sel = groups == i
        n = int(sel.sum())
        rows.append(
            {
                "decile": i + 1,
                "n": n,
                "mean_pred_bps": float(p[sel].mean()) if n else None,
                "mean_return_bps": float(y[sel].mean()) if n else None,
                "half_spread_bps": float(np.median(spread[sel]) / 2) if n else None,
            }
        )
    return edges.tolist(), rows


def evaluate(ts, y, p, spread, horizon, cfg):
    if not all(np.isfinite(v).all() for v in (y, p, spread)):
        raise ValueError("Non-finite forecast, label or spread")
    base, daily = metrics(ts, y, p, horizon, 5, cfg["daily_hac_lag"])
    step = max(5, horizon)
    phase = (ts + 1) % (step * 1000) == 0
    strict = (
        base
        if step == 5
        else metrics(
            ts[phase], y[phase], p[phase], horizon, step, cfg["daily_hac_lag"]
        )[0]
    )
    edges, bins = deciles(y, p, spread)
    threshold = float(np.quantile(np.abs(p), cfg["signal_abs_quantile"]))
    extreme = (np.abs(p) >= threshold) & (p != 0)
    return {
        "base": base,
        "nonoverlap": strict,
        "daily": daily,
        "edges_bps": edges,
        "deciles": bins,
        "abs_cut_bps": threshold,
        "extreme_count": int(extreme.sum()),
        "extreme_signed_mid_bps": float(np.mean(np.sign(p[extreme]) * y[extreme]))
        if extreme.any()
        else None,
        "extreme_half_spread_bps": float(np.median(spread[extreme]) / 2)
        if extreme.any()
        else None,
    }
