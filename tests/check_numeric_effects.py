"""Post-freeze implementation sensitivity. Keep all predictions and fees fixed by design."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
from check_august_features import build_inputs, median_window

from lob_study.execution.grid import day_path
from lob_study.execution.liquidity import Book
from lob_study.execution.policy import Window, decisions, net, select
from lob_study.execution.tape import (
    AUGUST,
    SYMBOLS,
    event_path,
    read_columns,
    save_columns,
)
from lob_study.features.precision import WINDOWS, flows, normalized_windows, units
from lob_study.ingest.bybit_downloader import write_json
from lob_study.ingest.pipeline import partition
from lob_study.models.holdout import locked_inputs, read_json
from lob_study.reporting.august import csv_file
from lob_study.reporting.outcomes import day_blocks, interval

VARIANTS = ("prefix", "direct", "integer")


def versions(book, q, idx, names):
    direct, vol, _ = build_inputs(book, idx, names)
    prefix = direct.copy()
    integer = direct.copy()
    for k in range(1, 11):
        source = book[f"ofi_{k}"]
        running = np.r_[0.0, np.cumsum(np.where(np.isfinite(source), source, 0.0))]
        a, b = book[f"ask_qty_{k}"], book[f"bid_qty_{k}"]
        median = median_window(a + b, idx)
        clean = np.isfinite(a + b)
        ticks = np.full(len(clean), np.nan)
        ticks[clean] = units(a[clean]) + units(b[clean])
        denom = median_window(ticks, idx)
        exact = normalized_windows(flows(q, book, k), idx, denom)
        for w in WINDOWS:
            col = names.index(f"ofi_l{k}_{w}s")
            prefix[:, col] = np.clip(
                (running[idx + 1] - running[idx + 1 - w]) / median, -5, 5
            )
            integer[:, col] = exact[w]
    return {"prefix": prefix, "direct": direct, "integer": integer}, vol


def completed(f, h, book):
    w = Window(book, decisions(f, h), h, 200)
    o = select(w.candidate(10000, entry=w.open_market(10000)))
    k = o["filled"]
    return o["ts"][k], net(o["gross_bps"][k], o["exit_ratio"][k], 2, 2)


def evaluate(root, symbol, day, locked, models, ref):
    _, _, freeze, names, _ = locked
    book = read_columns(partition(root, symbol, day) / "book.parquet")
    q = read_columns(event_path(root, symbol, day) / "quotes.parquet")
    f = read_columns(root / "august" / "forecasts" / symbol / f"{day}.parquet")
    idx = np.searchsorted(book["ts"], f["ts"])
    x, vol = versions(book, q, idx, names)
    market = Book(q)
    evidence = {"ts": f["ts"]}
    rows = []
    for h, role in [(1, "primary"), (60, "reference")]:
        threshold = freeze[role]["abs_signal_threshold_bps"]
        base = f[f"p{h}"]
        baseline = f[f"trigger{h}"]
        target = f[f"y{h}"]
        original = read_columns(
            day_path(root, symbol, day) / f"taker-fixed-{h}s.parquet"
        )
        done = original["filled"]
        control = original["ts"][done]
        for kind, features in x.items():
            z = models[h].predict(features, num_threads=2)
            pred = z * np.maximum(1.0, f["vol"])
            if kind == "prefix":
                np.testing.assert_array_equal(base, pred)
            if kind == "direct":
                diff = np.abs(z * np.maximum(1.0, vol) - base)
                assert int((diff > 1e-9).sum()) == ref[f"pred_{h}"]["n_over_1e_minus9"]
            evidence[f"{kind}_{h}"] = pred
            changed = np.abs(pred - base) > 1e-9
            # Restore only the OFI values for which the exact integer numerator is zero.
            reset = features.copy()
            for j, name in enumerate(names):
                if name.startswith("ofi_"):
                    true_zero = x["integer"][:, j] == 0
                    reset[true_zero, j] = x["prefix"][true_zero, j]
            residual = (
                models[h].predict(reset, num_threads=2) * np.maximum(1.0, f["vol"])
                - base
            )
            hit = np.abs(pred) > threshold
            signals = {**f, f"p{h}": pred, f"trigger{h}": hit}
            times, pnl = completed(signals, h, market)
            if kind == "prefix":
                np.testing.assert_array_equal(control, times)
                np.testing.assert_allclose(
                    pnl,
                    net(
                        original["gross_bps"][done], original["exit_ratio"][done], 2, 2
                    ),
                )
            rows.append(
                {
                    "symbol": symbol,
                    "day": str(day),
                    "h": h,
                    "variant": kind,
                    "n": len(base),
                    "changed": int(changed.sum()),
                    "remaining_after_zero_control": int(
                        (np.abs(residual) > 1e-9).sum()
                    ),
                    "max_abs_bps": float(np.abs(pred - base).max()),
                    "sum_abs_bps": float(np.abs(pred - base).sum()),
                    "triggered": int(hit.sum()),
                    "switched": int((hit != baseline).sum()),
                    "lost_fills": len(np.setdiff1d(control, times)),
                    "new_fills": len(np.setdiff1d(times, control)),
                    "sse": float(np.sum((target - pred) ** 2)),
                    "baseline_sse": float(np.sum(target**2)),
                    "filled": len(times),
                    "net_sum": float(pnl.sum()),
                }
            )
    save_columns(root / "august" / "numeric" / symbol / f"{day}.parquet", evidence)
    return rows


def summary(results, weights):
    out = []
    for s in SYMBOLS:
        for h in (1, 60):
            for kind in VARIANTS:
                g = [
                    r
                    for r in results
                    if r["symbol"] == s and r["h"] == h and r["variant"] == kind
                ]
                assert [r["day"] for r in g] == list(map(str, AUGUST))
                v = {
                    k: np.array([r[k] for r in g])
                    for k in g[0]
                    if k not in ("symbol", "h", "variant", "day")
                }
                sums = {k: a.sum().item() for k, a in v.items()}
                dist = weights @ v["net_sum"] / (weights @ v["filled"])
                r2 = 1 - sums["sse"] / sums["baseline_sse"]
                net_bps = sums["net_sum"] / sums["filled"]
                if kind == "prefix":
                    old = dist
                    old_r2 = r2
                    old_net = net_bps
                out.append(
                    {
                        "symbol": s,
                        "h": h,
                        "variant": kind,
                        **sums,
                        "max_abs_bps": float(v["max_abs_bps"].max()),
                        "mae_bps": sums["sum_abs_bps"] / sums["n"],
                        "r2": r2,
                        "delta_r2_pp": 100 * (r2 - old_r2),
                        "net_bps": net_bps,
                        "delta_net_bps": net_bps - old_net,
                        "delta_net_ci": interval(dist - old),
                    }
                )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    root = args.root
    locked = locked_inputs(root)
    models = {h: lgb.Booster(model_file=str(p)) for h, p in locked[-1].items()}
    ref = {
        (r["symbol"], r["day"]): r
        for r in read_json(root / "august" / "independent_features.json")
    }
    output = []
    for symbol in SYMBOLS:
        for day in AUGUST[:1] if args.sample else AUGUST:
            results = evaluate(
                root, symbol, day, locked, models, ref[(symbol, str(day))]
            )
            output.extend(results)
            print(
                symbol,
                day,
                [
                    (r["changed"], r["switched"], r["remaining_after_zero_control"])
                    for r in results
                    if r["variant"] == "integer"
                ],
                flush=True,
            )
    if not args.sample:
        dest = root / "august" / "numeric"
        csv_file(dest / "daily.csv", output)
        write_json(dest / "summary.json", summary(output, day_blocks(31, locked[1])))


if __name__ == "__main__":
    main()
