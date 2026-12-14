"""Secondary Monday-only refits. Never write to the locked static paths."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np

from ..execution.grid import day_path
from ..execution.liquidity import Book
from ..execution.policy import Window, decisions, net, select
from ..execution.tape import AUGUST, SYMBOLS, event_path, read_columns, save_columns
from ..ingest.bybit_downloader import atomic_path, sha256, write_json
from ..ingest.pipeline import midnight
from ..reporting.august import csv_file
from ..reporting.episodes import stack
from ..reporting.outcomes import day_blocks, forecast_draws, interval
from .holdout import read_json
from .metrics import metrics
from .secondary import STUDY_SHA, checked_table, study_lock

DAY = timedelta(days=1)
HORIZONS = (1, 60)


def folds():
    monday = AUGUST[0] - AUGUST[0].weekday() * DAY
    while monday <= AUGUST[-1]:
        yield (monday - 14 * DAY, monday, monday + 7 * DAY)
        monday += 7 * DAY


def purge_check(ts, begin, cut):
    if not len(ts) or np.any(np.diff(ts) <= 0):
        raise ValueError("Missing or unordered training data")
    if ts[0] < midnight(begin) + 300000 or ts[-1] + 300000 >= midnight(cut):
        raise ValueError("Training window or target crosses a boundary")
    days = np.unique(ts // 86400000)
    if len(days) != 14 or (np.diff(days) != 1).any():
        raise ValueError("Expected 14 consecutive complete days")


def matrix(t, names):
    return np.ascontiguousarray(
        np.column_stack([t[k] for k in names]), dtype=np.float32
    )


def get_block(root, folder, manifest, symbol, begin, end, names):
    days = [begin + i * DAY for i in range((end - begin).days)]
    keys = ["ts", "scale", "y_1", "y_60", *names]
    items = []
    for d in days:
        if d < AUGUST[0]:
            if symbol != "BTCUSDT":
                raise ValueError("No ETH fitting panel")
            path = folder / f"{d}.parquet"
            if sha256(path) != manifest[str(d)]:
                raise ValueError("Development panel changed")
            values = read_columns(path, keys)
        else:
            values = checked_table(root, symbol, d)
        items.append(values)
    return {name: np.concatenate([v[name] for v in items]) for name in keys}


def params_for(run, freeze, settings):
    base = run / "gb_book"
    files = read_json(base / "complete.json")
    for name in ("weekly.npy", "tuning.json"):
        if sha256(base / name) != files[name]:
            raise ValueError("July walk-forward record changed")
    hp = read_json(base / "tuning.json")
    params = hp["parameters"]
    for k, v in settings.items():
        if k not in ("patience", "max_rounds") and params[k] != v:
            raise ValueError("Parameter drift")
    rounds = {
        h: freeze[role]["selected_rounds_or_penalty"]
        for h, role in zip(HORIZONS, ("primary", "reference"))
    }
    if [hp["selected"][i] for i in (0, 4)] != list(rounds.values()):
        raise ValueError("Iteration count drift")
    return params, rounds


def monday_models(t, names, params, rounds, folder):
    import lightgbm as lgb

    x = matrix(t, names)
    y = {h: t[f"y_{h}"] / t["scale"] for h in HORIZONS}
    data = lgb.Dataset(x, label=y[1], params=params).construct()
    estimators = {}
    for h in HORIZONS:
        data.set_label(y[h])
        model = lgb.train(params, data, num_boost_round=rounds[h])
        if model.current_iteration() != rounds[h]:
            raise ValueError("Unexpected fit length")
        with atomic_path(folder / f"{h}s.txt") as tmp:
            model.save_model(str(tmp))
        estimators[h] = model
    return estimators


def score(models, t, names):
    x = matrix(t, names)
    return {
        f"p{h}": m.predict(x, num_threads=4) * t["scale"] for h, m in models.items()
    }


def fit_predict(root):
    cfg, protocol, freeze, names, _ = study_lock(root)
    run = root / "week2" / "runs" / protocol["run_id"]
    ident = read_json(run / "identity.json")
    folder = root / "week2" / "panel" / ident["panel"][:16]
    if sha256(folder / "manifest.json") != ident["manifest"]:
        raise ValueError("Panel hash mismatch")
    manifest = {
        r["day"]: r["sha256"] for r in read_json(folder / "manifest.json")["records"]
    }
    params, rounds = params_for(run, freeze, cfg["development"]["gbdt"])
    out = root / "diagnostics" / "weekly"
    receipts = []
    for begin, cut, end in folds():
        t = get_block(root, folder, manifest, "BTCUSDT", begin, cut, names)
        purge_check(t["ts"], begin, cut)
        destination = out / str(cut)
        models = monday_models(t, names, params, rounds, destination)
        if cut < AUGUST[0]:
            first = get_block(root, folder, manifest, "BTCUSDT", cut, AUGUST[0], names)
            july = score(models, first, names)
            target = read_columns(run / "july.parquet", ["ts"])["ts"]
            old = np.load(run / "gb_book" / "weekly.npy", mmap_mode="r")
            ids = target >= midnight(cut)
            np.testing.assert_array_equal(target[ids], first["ts"])
            for h, j in [(1, 0), (60, 4)]:
                np.testing.assert_array_equal(july[f"p{h}"], old[ids, j])
            print("July overlap exact at both horizons", int(ids.sum()), flush=True)
        for symbol in SYMBOLS:
            table = get_block(
                root, folder, manifest, symbol, max(cut, AUGUST[0]), end, names
            )
            p = score(models, table, names)
            if not (
                t["ts"][-1] + 300000 < table["ts"][0]
                and table["ts"][-1] < midnight(end)
            ):
                raise ValueError("Training and prediction overlap")
            signature = save_columns(
                destination / f"{symbol}.parquet", {"ts": table["ts"], **p}
            )
            receipts.append(
                {
                    "symbol": symbol,
                    "train_symbol": "BTCUSDT",
                    "train_start": str(begin),
                    "monday": str(cut),
                    "stop_exclusive": str(end),
                    "train_n": len(t["ts"]),
                    "last_train_ms": int(t["ts"][-1]),
                    "first_test_ms": int(table["ts"][0]),
                    "test_n": len(table["ts"]),
                    "forecasts": signature,
                    "models": {
                        f"{h}s": sha256(destination / f"{h}s.txt") for h in HORIZONS
                    },
                }
            )
        print(begin, cut, end, len(t["ts"]), "fitting rows", flush=True)
    write_json(out / "manifest.json", {"static": STUDY_SHA, "folds": receipts})
    return receipts


def trade_counts(root, symbol, weekly, freeze):
    output = []
    for day in AUGUST:
        src = read_columns(root / "august" / "forecasts" / symbol / f"{day}.parquet")
        tape = Book(read_columns(event_path(root, symbol, day) / "quotes.parquet"))
        idx = np.searchsorted(weekly["ts"], src["ts"])
        np.testing.assert_array_equal(src["ts"], weekly["ts"][idx])
        for h, role in [(1, "primary"), (60, "reference")]:
            rule = freeze[role]
            po = weekly[f"p{h}"][idx]
            f = {
                **src,
                f"p{h}": po,
                f"trigger{h}": np.abs(po) > rule["abs_signal_threshold_bps"],
            }
            w = Window(tape, decisions(f, h), h, 200)
            orders = select(w.candidate(10000, entry=w.open_market(10000)))
            fixed = read_columns(
                day_path(root, symbol, day) / f"taker-fixed-{h}s.parquet"
            )
            row = {"symbol": symbol, "day": str(day), "h": h}
            for mode, v in (("weekly", orders), ("static", fixed)):
                m = v["filled"]
                row[mode + "_fills"] = int(m.sum())
                row[mode + "_net"] = float(
                    net(v["gross_bps"][m], v["exit_ratio"][m], 2, 2).sum()
                )
            output.append(row)
    return output


def compare(root):
    cfg, protocol, freeze, *_ = study_lock(root)
    out = root / "diagnostics" / "weekly"
    manifest = read_json(out / "manifest.json")
    weights = day_blocks(31, protocol)
    results = []
    records = []
    for symbol in SYMBOLS:
        files = []
        for r in manifest["folds"]:
            if r["symbol"] == symbol:
                path = out / r["monday"] / f"{symbol}.parquet"
                if sha256(path) != r["forecasts"]:
                    raise ValueError("Weekly forecast changed")
                files.append(path)
        rolling = stack(files)
        original = stack(
            [root / "august" / "forecasts" / symbol / f"{d}.parquet" for d in AUGUST]
        )
        np.testing.assert_array_equal(original["ts"], rolling["ts"])
        counts = trade_counts(root, symbol, rolling, freeze)
        for h in HORIZONS:
            days = [v for v in counts if v["h"] == h]
            row = {"symbol": symbol, "h": h}
            paths = {}
            for mode, d in (("static", original), ("weekly", rolling)):
                base, daily = metrics(
                    d["ts"],
                    original[f"y{h}"],
                    d[f"p{h}"],
                    h,
                    5,
                    cfg["development"]["daily_hac_lag"],
                )
                dist = forecast_draws(daily, weights)
                fills = np.array([z[mode + "_fills"] for z in days])
                pnl = np.array([z[mode + "_net"] for z in days])
                dist["net"] = weights @ pnl / (weights @ fills)
                paths[mode] = dist
                row[mode + "_r2"] = base["r2"]
                row[mode + "_ic"] = base["mean_daily_ic"]
                row[mode + "_n"] = int(fills.sum())
                row[mode + "_net"] = float(pnl.sum() / fills.sum())
                for s, z in zip(days, daily, strict=True):
                    if s["day"] != z["day"]:
                        raise ValueError("Misaligned comparison")
                    for key in ("r2", "ic"):
                        s[mode + "_" + key] = z[key]
            for k in ("ic", "r2", "net"):
                row["delta_" + k] = row["weekly_" + k] - row["static_" + k]
                row["delta_" + k + "_ci"] = interval(
                    paths["weekly"][k] - paths["static"][k]
                )
            row["r2_better_days"] = sum(
                int(d["weekly_r2"] > d["static_r2"]) for d in days
            )
            results.append(row)
            records.extend(days)
        print(symbol, "matched", len(rolling["ts"]), flush=True)
    write_json(out / "summary.json", results)
    csv_file(out / "daily.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if not args.compare_only:
        fit_predict(args.root)
    compare(args.root)
