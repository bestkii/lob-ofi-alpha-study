"""Pre-specified statistics for the frozen forecast and counterfactual execution study."""

from __future__ import annotations

import numpy as np

from ..execution.grid import DIMENSIONS
from ..execution.policy import MARKS
from ..models.holdout import july_bins
from ..models.metrics import metrics, per_day


def divide(x, y):
    return float(x / y) if y else None


def interval(values):
    z = np.asarray(values)
    if not len(z) or not np.isfinite(z).all():
        return [None, None]
    return np.quantile(z, [0.025, 0.975]).tolist()


def day_blocks(n, protocol):
    """Rows give UTC day multiplicities. Reuse across assets, forecasts and fee cases."""
    cfg = protocol["resampling"]
    size = cfg["block_days"]
    if not 1 <= size <= n:
        raise ValueError("Bad block length")
    reps = cfg["repetitions"]
    rng = np.random.default_rng(cfg["seed"])
    starts = rng.integers(n, size=(reps, (n + size - 1) // size))
    draws = ((starts[:, :, None] + np.arange(size)) % n).reshape(reps, -1)[:, :n]
    counts = np.zeros((reps, n))
    np.add.at(counts, (np.arange(reps)[:, None], draws), 1)
    return counts


def ratio_draws(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def forecast_draws(daily, weights):
    v = {
        k: np.array([r[k] for r in daily], dtype=float)
        for k in ("sse", "zero_sse", "ic")
    }
    return {
        "r2": 1 - ratio_draws(weights @ v["sse"], weights @ v["zero_sse"]),
        "ic": weights @ v["ic"] / weights.shape[1],
    }


def calibration(y, p, groups, spread):
    rows = []
    for i in range(1, 11):
        chosen = groups == i
        n = int(chosen.sum())
        rows.append(
            {
                "decile": i,
                "n": n,
                "forecast_bps": float(p[chosen].mean()) if n else None,
                "return_bps": float(y[chosen].mean()) if n else None,
                "half_spread_bps": float(np.median(spread[chosen]) / 2) if n else None,
            }
        )
    return rows


def forecast_stats(data, symbol, rule, lag, weights):
    h = rule["horizon_seconds"]
    ts = data["ts"]
    p = data[f"p{h}"]
    y = data[f"y{h}"]
    b = data[f"bins{h}"]
    hit = data[f"trigger{h}"]
    np.testing.assert_array_equal(b, july_bins(p, rule["decile_edges_bps"]))
    np.testing.assert_array_equal(hit, np.abs(p) > rule["abs_signal_threshold_bps"])
    if not np.isfinite([y, p, data["spread"]]).all():
        raise ValueError("Nonfinite evaluation sample")
    base, daily = metrics(ts, y, p, h, 5, lag)
    step = max(5, h)
    take = (ts + 1) % (step * 1000) == 0
    strict, sub = metrics(ts[take], y[take], p[take], h, step, lag)
    if len(daily) != weights.shape[1] or len(sub) != len(daily):
        raise ValueError("Incomplete days")
    draws = forecast_draws(daily, weights)
    for obj, dist in ((base, draws), (strict, forecast_draws(sub, weights))):
        obj.update({k + "_ci": interval(v) for k, v in dist.items()})
    rows = calibration(y, p, b, data["spread"])
    decay = []
    for k in (1, 5, 10, 30, 60, 300):
        r = data[f"y{k}"]
        ic = np.array([v["ic"] for v in per_day(ts, r, p)], dtype=float)
        decay.append(
            {
                "h": k,
                "mean_daily_ic": float(ic.mean()),
                "ic_ci": interval(weights @ ic / len(ic)),
                "trigger_log_bps": float(np.mean(np.sign(p[hit]) * r[hit]))
                if hit.any()
                else None,
            }
        )
    stats = {
        "symbol": symbol,
        "h": h,
        "base": base,
        "nonoverlap": strict,
        "daily": daily,
        "calibration": rows,
        "decay": decay,
        "threshold_bps": rule["abs_signal_threshold_bps"],
        "n_trigger": int(hit.sum()),
        "n_long": int((hit & (p > 0)).sum()),
        "n_short": int((hit & (p < 0)).sum()),
        "r2_retained": divide(base["r2"], rule["july_r2"]),
        "ic_retained": divide(base["mean_daily_ic"], rule["july_mean_daily_ic"]),
        "reference_july_r2": rule["july_r2"],
        "reference_july_ic": rule["july_mean_daily_ic"],
        "median_half_spread_bps": float(np.median(data["spread"]) / 2),
    }
    return stats, draws


def sum_records(group):
    return {k: sum(r[k] for r in group) for k in group[0] if k not in DIMENSIONS}


def cash_bps(r, entry_fee, exit_fee, prefix=""):
    n = r[prefix + "n"] if prefix else r["filled"]
    return r[prefix + "gross_bps"] - entry_fee * n - exit_fee * r[prefix + "exit_ratio"]


def fee_case(r, entry_fee, exit_fee):
    total = cash_bps(r, entry_fee, exit_fee)
    return {
        "entry_fee_bps": entry_fee,
        "exit_fee_bps": exit_fee,
        "net_bps": divide(total, r["filled"]),
        "per_accepted_bps": divide(total, r["accepted"]),
        "per_attempt_bps": divide(total, r["attempts"]),
        "no_gap_net_bps": divide(
            cash_bps(r, entry_fee, exit_fee, "no_gap_"), r["no_gap_n"]
        ),
        "on_time_net_bps": divide(
            cash_bps(r, entry_fee, exit_fee, "on_time_"), r["on_time_n"]
        ),
        "long_net_bps": divide(cash_bps(r, entry_fee, exit_fee, "long_"), r["long_n"]),
        "short_net_bps": divide(
            cash_bps(r, entry_fee, exit_fee, "short_"), r["short_n"]
        ),
    }


def at_cost(group, entry_fee, exit_fee, weights):
    totals = sum_records(group)
    n = totals["filled"]
    stats = {k: v for k, v in totals.items() if isinstance(v, int)}
    stats["fill_rate"] = divide(n, totals["accepted"])
    stats["taken_rate"] = divide(n, totals["attempts"])
    stats["depth_rejected"] = stats["fresh"] - stats["accepted"]
    stats["depth_rejection_rate"] = divide(stats["depth_rejected"], stats["fresh"])
    stats["depth_delayed_rate"] = divide(stats["depth_exit"], n)
    stats["waiting_ms_per_deferral"] = divide(
        totals["wait_ms"], n - totals["on_time_n"]
    )
    stats["unfilled_move_bps"] = divide(totals["opportunity"], stats["opportunity_n"])
    for h in MARKS:
        stats[f"mark{h}_bps"] = divide(totals[f"mark{h}"], totals[f"mark{h}_n"])
    for key in (
        "decision_bps",
        "delayed_bps",
        "actual_bps",
        "touch_bps",
        "gross_bps",
        "entry_slip",
        "exit_slip",
    ):
        stats[key] = divide(totals[key], n)
    stats.update(fee_case(totals, entry_fee, exit_fee))
    stats["breakeven_equal_bps"] = divide(totals["gross_bps"], n + totals["exit_ratio"])
    stats["breakeven_entry_bps"] = divide(
        totals["gross_bps"] - totals["exit_ratio"] * exit_fee, n
    )
    stats["turnover_multiple"] = divide(n + totals["exit_ratio"], n)
    for label, start, end in [
        ("latency", "decision_bps", "delayed_bps"),
        ("timing", "delayed_bps", "actual_bps"),
        ("touch", "actual_bps", "touch_bps"),
        ("depth", "touch_bps", "gross_bps"),
        ("fees", "gross_bps", "net_bps"),
    ]:
        stats[label + "_change_bps"] = stats[end] - stats[start] if n else None
    daily_cash = np.array([cash_bps(r, entry_fee, exit_fee) for r in group])
    stats["net_positive_days"] = int((daily_cash > 0).sum())
    stats["gross_positive_days"] = sum(int(r["gross_bps"] > 0) for r in group)
    stats["days_with_fills"] = sum(int(r["filled"] > 0) for r in group)
    active = sum(r["filled"] for r in group)
    heavy = sorted(group, key=lambda r: -r["filled"])[:3]
    stats["top3_fill_share"] = divide(sum(r["filled"] for r in heavy), active)
    large = np.argsort(-np.abs(daily_cash))[:3]
    stats["top3_abs_cash_share"] = divide(
        np.abs(daily_cash[large]).sum(), np.abs(daily_cash).sum()
    )
    stats["net_ex_top3_abs_bps"] = divide(
        np.delete(daily_cash, large).sum(),
        active - sum(group[i]["filled"] for i in large),
    )
    filled = weights @ np.array([r["filled"] for r in group])
    accepted = weights @ np.array([r["accepted"] for r in group])
    ratio = weights @ np.array([r["exit_ratio"] for r in group])
    gross = weights @ np.array([r["gross_bps"] for r in group])
    draws = {
        "net_bps": ratio_draws(weights @ daily_cash, filled),
        "gross_bps": ratio_draws(gross, filled),
        "breakeven_equal_bps": ratio_draws(gross, filled + ratio),
        "fill_rate": ratio_draws(filled, accepted),
        "per_accepted_bps": ratio_draws(weights @ daily_cash, accepted),
    }
    for k, samples in draws.items():
        stats[k + "_lo"], stats[k + "_hi"] = interval(samples)
    return stats, draws
