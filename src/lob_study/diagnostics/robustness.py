"""Paired day uncertainty, through-origin forecast calibration and execution tails."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..execution.grid import day_path, verify_source
from ..execution.policy import net
from ..execution.tape import AUGUST, SYMBOLS, read_columns
from ..ingest.bybit_downloader import sha256
from ..models.holdout import read_json
from ..models.secondary import study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import day_blocks, interval

LENGTHS = (1, 3, 5, 7)
LABELS = (
    "r2",
    "mean_ic",
    "slope",
    "trigger_slope",
    "gross_bps",
    "net_bps",
    "taken_rate",
    "breakeven_equal_bps",
)


def calibration(forecast, outcome, chosen):
    p, y = forecast[chosen], outcome[chosen]
    if not np.isfinite([p, y]).all() or not len(p):
        raise ValueError("Empty or invalid calibration group")
    return {
        "n": len(p),
        "p2": float(p @ p),
        "y2": float(y @ y),
        "py": float(p @ y),
        "sse": float((p - y) @ (p - y)),
        "abs_p": float(abs(p).sum()),
        "signed_y": float(np.sign(p) @ y),
        "aligned": int((p * y > 0).sum()),
        "flat": int((y == 0).sum()),
    }


def metrics(f, order, h):
    p, y, trigger = (f[k + str(h)] for k in ("p", "y", "trigger"))
    all_rows = calibration(p, y, np.ones(len(y), bool))
    entered = calibration(p, y, trigger)
    done = order["filled"]
    gross = order["gross_bps"][done]
    result = net(gross, order["exit_ratio"][done], 2, 2)
    if not np.all(np.isfinite(result)):
        raise ValueError("Invalid return")
    evidence = {
        **all_rows,
        **{"trigger_" + k: v for k, v in entered.items()},
        "ic": float(np.corrcoef(p, y)[0, 1]),
        "attempts": len(done),
        "fills": int(done.sum()),
        "turnover": float(done.sum() + order["exit_ratio"][done].sum()),
        "gross": float(gross.sum()),
        "net": float(result.sum()),
    }
    return evidence, (result, gross, order["wait_ms"][done])


def ratios(records, weights):
    def total(k):
        return weights @ np.array([r[k] for r in records], float)

    def div(a, b):
        den = total(b)
        if np.any(den <= 0):
            raise ValueError(f"Undefined statistic for {b}")
        return total(a) / den

    return {
        "r2": 1 - div("sse", "y2"),
        "mean_ic": total("ic") / weights.sum(axis=1),
        "slope": div("py", "p2"),
        "trigger_slope": div("trigger_py", "trigger_p2"),
        "gross_bps": div("gross", "fills"),
        "net_bps": div("net", "fills"),
        "taken_rate": div("fills", "attempts"),
        "breakeven_equal_bps": div("gross", "turnover"),
    }


def forecast_table(records, prefix):
    def total(k):
        return sum(r[prefix + k] for r in records)

    n = total("n")
    p2, y2, py = total("p2"), total("y2"), total("py")
    slope = py / p2
    r2 = 1 - total("sse") / y2
    energy = p2 / y2
    np.testing.assert_allclose(r2, energy * (2 * slope - 1), atol=1e-12, rtol=0)
    return {
        "group": "trigger" if prefix else "all",
        "n": n,
        "forecast_rms_bps": np.sqrt(p2 / n),
        "outcome_rms_bps": np.sqrt(y2 / n),
        "slope": slope,
        "energy_ratio": energy,
        "r2": r2,
        "abs_forecast_bps": total("abs_p") / n,
        "signed_return_bps": total("signed_y") / n,
        "aligned_fraction": total("aligned") / n,
        "flat_fraction": total("flat") / n,
    }


def lower_tail(values, fraction):
    """Average the worst fraction by mass with a fractional observation at the boundary."""
    if not 0 < fraction <= 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Bad lower tail")
    sorted_values = np.sort(values)
    mass = len(values) * fraction
    k = int(mass)
    tail = sorted_values[:k].sum()
    if k < len(values):
        tail += (mass - k) * sorted_values[k]
    return float(tail / mass)


def tail_table(days):
    rtn, gross, wait = [np.concatenate(x) for x in zip(*days, strict=True)]
    delayed = wait > 0
    bound = np.quantile(rtn, [0.01, 0.99])
    count = int(np.ceil(0.01 * len(rtn)))
    worst = np.argsort(rtn, kind="stable")[:count]

    def avg(a):
        return float(a.mean()) if len(a) else None

    return {
        "fills": len(rtn),
        "delayed": int(delayed.sum()),
        "gross_bps": avg(gross),
        "net_bps": avg(rtn),
        "net_win_rate": float((rtn > 0).mean()),
        "gross_win_rate": float((gross > 0).mean()),
        "q01_bps": bound[0],
        "q50_bps": np.median(rtn),
        "q99_bps": bound[1],
        "worst_1pct_bps": lower_tail(rtn, 0.01),
        "best_1pct_bps": -lower_tail(-rtn, 0.01),
        "winsor_net_bps": avg(np.clip(rtn, *bound)),
        "worst_count": count,
        "worst_delayed": int(delayed[worst].sum()),
        "delay_share_in_worst": avg(delayed[worst]),
        "delayed_net_bps": avg(rtn[delayed]),
        "on_schedule_net_bps": avg(rtn[~delayed]),
        "max_wait_ms": int(wait.max()),
    }


def base_evidence(root, study):
    daily = {(s, h): [] for s in SYMBOLS for h in (1, 60)}
    outcomes = {k: [] for k in daily}
    for symbol in SYMBOLS:
        for d in AUGUST:
            verify_source(root, symbol, d)
            folder = day_path(root, symbol, d)
            proof = read_json(folder / "receipt.json")["outputs"]
            f = read_columns(root / "august" / "forecasts" / symbol / f"{d}.parquet")
            for h in (1, 60):
                file = folder / f"taker-fixed-{h}s.parquet"
                if proof[file.name] != sha256(file):
                    raise ValueError("Execution output changed")
                day, tail = metrics(f, read_columns(file), h)
                daily[symbol, h].append(day)
                outcomes[symbol, h].append(tail)
    for (s, h), group in daily.items():
        (forecast,) = [
            r for r in study["forecasts"] if r["symbol"] == s and r["h"] == h
        ]
        for d, original, record in zip(AUGUST, forecast["daily"], group, strict=True):
            if original["day"] != str(d) or original["n"] != record["n"]:
                raise ValueError("Forecast day mismatch")
            for k, t in [("sse", "sse"), ("zero_sse", "y2"), ("ic", "ic")]:
                np.testing.assert_allclose(
                    original[k], record[t], atol=1e-10, rtol=1e-12
                )
    return daily, outcomes


def paired(daily, weights):
    stats = {key: ratios(records, weights) for key, records in daily.items()}
    for h in (1, 60):
        stats["ETH_minus_BTC", h] = {
            name: stats["ETHUSDT", h][name] - stats["BTCUSDT", h][name]
            for name in LABELS
        }
    return stats


def uncertainty(daily, protocol):
    n = len(AUGUST)
    observed = paired(daily, np.ones((1, n)))
    omitted = paired(daily, 1 - np.eye(n))
    rows = []
    for length in LENGTHS:
        cfg = {**protocol["resampling"], "block_days": length}
        weights = day_blocks(n, {"resampling": cfg})
        values = paired(daily, weights)
        for (s, h), draws in values.items():
            for name, x in draws.items():
                estimate = observed[s, h][name][0]
                v = omitted[s, h][name]
                low, high = interval(x)
                rows.append(
                    {
                        "symbol": s,
                        "h": h,
                        "metric": name,
                        "block_days": length,
                        "estimate": estimate,
                        "lo": low,
                        "hi": high,
                        "omit_low": v.min(),
                        "omit_high": v.max(),
                        "most_influential": str(
                            AUGUST[np.argmax(np.abs(v - estimate))]
                        ),
                        "max_abs_shift": np.abs(v - estimate).max(),
                    }
                )
    return rows


def verify_intervals(rows, study):
    checked = 0
    for row in rows:
        s, h, name = row["symbol"], row["h"], row["metric"]
        if (
            row["block_days"] != 3
            or s not in SYMBOLS
            or name in ("slope", "trigger_slope")
        ):
            continue
        if name in ("r2", "mean_ic"):
            (base,) = [
                r["base"] for r in study["forecasts"] if (r["symbol"], r["h"]) == (s, h)
            ]
            key = "r2" if name == "r2" else "mean_daily_ic"
            bounds = base["r2_ci" if name == "r2" else "ic_ci"]
            expected = [base[key], *bounds]
        else:
            (a,) = [
                r
                for r in study["anchors"]
                if (r["symbol"], r["h"], r["style"]) == (s, h, "taker")
            ]
            if name == "taken_rate":
                np.testing.assert_allclose(row["estimate"], a[name], rtol=0, atol=1e-12)
                continue
            expected = [a[name + k] for k in ("", "_lo", "_hi")]
        np.testing.assert_allclose(
            [row[k] for k in ("estimate", "lo", "hi")], expected, rtol=0, atol=1e-12
        )
        checked += 1
    if checked != 20:
        raise ValueError("Incomplete original intervals")


def run(root):
    _, protocol, *_ = study_lock(root)
    study = read_json(root / "august" / "verified" / "study.json")
    daily, outcomes = base_evidence(root, study)
    forecasts, tails = [], []
    for (s, h), group in daily.items():
        meta = {"symbol": s, "h": h}
        for prefix in ("", "trigger_"):
            forecasts.append({**meta, **forecast_table(group, prefix)})
        tails.append({**meta, **tail_table(outcomes[s, h])})
    rows = uncertainty(daily, protocol)
    verify_intervals(rows, study)
    dest = root / "diagnostics" / "robustness"
    csv_file(dest / "uncertainty.csv", rows)
    csv_file(dest / "calibration.csv", forecasts)
    csv_file(dest / "tails.csv", tails)
    print("Matched 20 study estimates and 40 interval endpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
