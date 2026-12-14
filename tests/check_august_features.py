"""Independent August audit using event diffs, direct windows and serialized predictors.

Uses pandas only as an optional rolling median accelerator. The fallback uses NumPy.
No access to the production feature constructor or validation selector is required.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
import yaml
from numpy.lib.stride_tricks import sliding_window_view

try:
    from pandas import Series
except ImportError:
    Series = None


def load(path):
    t = pq.ParquetFile(path).read(use_threads=False)
    return {k: t[k].to_numpy() for k in t.column_names}


def median_window(x, idx):
    if Series is not None:
        return Series(x).rolling(3600).median().to_numpy()[idx]
    view = sliding_window_view(x, 3600)
    return np.concatenate(
        [np.median(view[z - 3599], axis=1) for z in np.array_split(idx, 40)]
    )


def ofi_check(events, book):
    start = book["ts"][0] - 999
    n = len(book["ts"])
    positions = (events["ts"] - start) // 1000
    t = events["ts"]
    assert len(t) and np.all(np.diff(t) >= 0)
    expected = events["reset"] | ~events["valid"]
    expected[1:] |= (~events["valid"][:-1]) | (np.diff(t) > 2000)
    expected[0] = True
    interrupted = np.bincount(positions[expected], minlength=n) > 0
    np.testing.assert_array_equal(interrupted, book["interrupted"])
    clean = book["valid"] & ~interrupted
    worst = 0.0
    for level in range(1, 11):
        net = np.zeros(len(t) - 1)
        for side, sign in [("bid", 1), ("ask", -1)]:
            price = events[f"{side}_px_{level}"]
            qty = events[f"{side}_qty_{level}"]
            delta = sign * np.diff(price)
            change = np.where(
                delta == 0, np.diff(qty), np.where(delta > 0, qty[1:], -qty[:-1])
            )
            net += sign * change
        observed = np.bincount(positions[1:], weights=net, minlength=n)
        original = book[f"ofi_{level}"]
        np.testing.assert_array_equal(np.isfinite(original), clean)
        np.testing.assert_allclose(
            observed[clean], original[clean], rtol=1e-12, atol=1e-10
        )
        worst = max(worst, float(np.abs(observed[clean] - original[clean]).max()))
    return clean, worst


def build_inputs(book, idx, names):
    bid = book["bid_px_1"]
    ask = book["ask_px_1"]
    mid = 0.5 * (ask + bid)
    arrays = {"spread_bps": 1e4 * (ask[idx] - bid[idx]) / mid[idx]}
    for w in [5, 20, 60, 300]:
        arrays[f"ret_{w}s_bps"] = 1e4 * np.log(mid[idx] / mid[idx - w])
    for seconds in [60, 300, 1800]:
        j = idx[:, None] - np.arange(0, seconds, 5)
        arrays[f"rv_{seconds}s_bps"] = 1e4 * np.linalg.norm(
            np.log(mid[j] / mid[j - 5]), axis=1
        )
    buy = sell = 0.0
    for k in range(1, 11):
        scale = np.exp(-0.5 * (k - 1))
        b = book[f"bid_qty_{k}"]
        a = book[f"ask_qty_{k}"]
        buy = buy + scale * b[idx]
        sell = sell + scale * a[idx]
        if k in (1, 5, 10):
            arrays[f"qi_{k}"] = (buy - sell) / (buy + sell)
        denominator = median_window(b + a, idx)
        for w in [1, 5, 20, 60]:
            flow = sliding_window_view(book[f"ofi_{k}"], w)[idx - w + 1].sum(axis=1)
            arrays[f"ofi_l{k}_{w}s"] = np.clip(flow / denominator, -5, 5)
    arrays["micro_skew"] = 0.5 * arrays["qi_1"]
    assert len(names) == 52 and set(names) == set(arrays)
    x = np.asarray(np.column_stack([arrays[k] for k in names]), dtype=np.float32)
    assert np.isfinite(x).all()
    return x, arrays["rv_1800s_bps"], mid


def check_day(root, symbol, d, models, names, freeze):
    tape = root / "execution" / "events" / symbol / d
    book = load(root / "parquet" / f"symbol={symbol}" / f"date={d}" / "book.parquet")
    raw = load(tape / "quotes.parquet")
    f = load(root / "august" / "forecasts" / symbol / f"{d}.parquet")
    history, worst = ofi_check(raw, book)
    idx = np.arange(4, 86400 - 300, 5)
    idx = idx[idx >= 3599]
    last_bad = np.maximum.accumulate(np.where(history, -1, np.arange(len(history))))
    idx = idx[idx - last_bad[idx] >= 3600]
    times = book["ts"][idx]
    # Independently construct both the causal clock and retrospective sample.
    mask = np.ones(len(idx), dtype=bool)
    gaps = np.flatnonzero((np.diff(raw["ts"]) > 2000) | raw["reset"][1:])
    for j in gaps:
        mask &= (times < raw["ts"][j] - 300000) | (times > raw["ts"][j + 1] + 300000)
    for bad in book["ts"][~book["valid"]]:
        mask &= np.abs(times - bad) > 300000
    np.testing.assert_array_equal(f["ts"], times[mask])
    x, vol, mid = build_inputs(book, idx, names)
    np.testing.assert_allclose(vol[mask], f["vol"], rtol=1e-10, atol=1e-9)
    np.testing.assert_array_equal(mid[idx[mask]], f["mid"])
    outcome = {
        "symbol": symbol,
        "day": d,
        "events": len(raw["ts"]),
        "n": len(f["ts"]),
        "ofi_max_abs": worst,
        "causal_extra": int((~mask).sum()),
        "excluded": [],
    }
    for h in (1, 5, 10, 30, 60, 300):
        y = 1e4 * (np.log(mid[idx[mask] + h]) - np.log(mid[idx[mask]]))
        np.testing.assert_allclose(y, f[f"y{h}"], rtol=1e-10, atol=4e-11)
    pred = {}
    for h, role in [(1, "primary"), (60, "reference")]:
        pred[h] = models[h].predict(x, num_threads=2) * np.maximum(1.0, vol)
        pin = freeze[role]
        saved = f[f"p{h}"]
        np.testing.assert_array_equal(
            f[f"trigger{h}"], np.abs(saved) > pin["abs_signal_threshold_bps"]
        )
        np.testing.assert_array_equal(
            f[f"bins{h}"], np.digitize(saved, pin["decile_edges_bps"]) + 1
        )
        diff = np.abs(saved - pred[h][mask])
        # Independent sums can differ from running-prefix arithmetic near a split.
        outcome[f"pred_{h}"] = {
            "max_abs_bps": float(diff.max()),
            "n_over_1e_minus9": int((diff > 1e-9).sum()),
            "trigger_changes": int(
                (
                    (np.abs(pred[h][mask]) > pin["abs_signal_threshold_bps"])
                    != f[f"trigger{h}"]
                ).sum()
            ),
        }
    for pos in np.flatnonzero(~mask):
        j = idx[pos]
        outcome["excluded"].append(
            {
                "ts": int(times[pos]),
                "p1": float(pred[1][pos]),
                "p60": float(pred[60][pos]),
                "mid": float(mid[j]),
                "vol": float(vol[pos]),
                "spread": float(
                    1e4 * (book["ask_px_1"][j] - book["bid_px_1"][j]) / mid[j]
                ),
            }
        )
    return outcome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    root = args.root
    run = root / "week2/runs/b97745654dd79de7"
    names = json.loads((run / "features.json").read_text(encoding="utf8"))["gb_book"]
    freeze = yaml.safe_load((run / "freeze.yaml").read_text(encoding="utf8"))
    models = {
        h: lgb.Booster(model_file=str(run / "gb_book" / f"model-{h}s.txt"))
        for h in [1, 60]
    }
    records = []
    for s in ("BTCUSDT", "ETHUSDT"):
        for i in [1, 12] if args.sample else range(1, 32):
            d = f"2025-08-{i:02d}"
            source = root / "august" / "forecasts" / s / f"{d}.json"
            until = time.monotonic() + args.wait_seconds
            while not source.is_file():
                if time.monotonic() >= until:
                    raise FileNotFoundError(source)
                time.sleep(3)
            rec = check_day(root, s, d, models, names, freeze)
            records.append(rec)
            print(
                s,
                d,
                rec["n"],
                rec["causal_extra"],
                rec["pred_1"]["n_over_1e_minus9"],
                rec["pred_60"]["n_over_1e_minus9"],
                flush=True,
            )
    if not args.sample:
        (root / "august" / "independent_features.json").write_text(
            json.dumps(records, allow_nan=False, indent=2), encoding="utf8"
        )
    print(
        "Max independent score difference in bps",
        max(r[f"pred_{h}"]["max_abs_bps"] for r in records for h in (1, 60)),
    )


if __name__ == "__main__":
    main()
