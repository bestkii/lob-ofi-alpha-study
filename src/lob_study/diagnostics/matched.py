"""Equal-budget June fits at multiple hypothetical public-print delays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..execution.tape import read_columns
from ..ingest.bybit_downloader import sha256, write_json
from ..models.dataset import DATES, HORIZONS
from ..models.holdout import read_json
from ..models.secondary import checked_table
from .availability import LAGS, PERIODS, WINDOWS, identity, work_items
from .controls import score
from .trade_clock import sources

EVAL = ("july_btc", "august_btc", "august_eth")
VARIANTS = ("all", "non_rpi", "imbalance", "intensity", "unit_activity")


def columns(kind):
    if kind == "book":
        return []
    if kind not in VARIANTS:
        raise ValueError("Unknown input variant")
    prefix = "ex_" if kind == "non_rpi" else "all_"
    result = []
    for w in WINDOWS:
        if kind != "intensity":
            result.append(f"{prefix}tfi_{w}s")
        if kind != "imbalance":
            result.append(
                f"unit_activity_{w}s"
                if kind == "unit_activity"
                else f"{prefix}log_intensity_{w}s"
            )
    return result


def matrix(t, kind, lag):
    if kind == "book":
        return t["book"]
    return np.ascontiguousarray(
        np.column_stack([t["book"], *(t[f"d{lag}_{k}"] for k in columns(kind))]),
        dtype=np.float32,
    )


def collect(root, run, names):
    extra = root / "diagnostics" / "available"
    manifest = read_json(extra / "manifest.json")
    if manifest["id"] != identity():
        raise ValueError("Rebuild lagged inputs")
    expected = {row["key"]: row["sha256"] for row in manifest["files"]}
    jobs = work_items(root, run)
    panels = {}
    for name in PERIODS:
        pieces = []
        for _, period, symbol, d, parent, reference in jobs:
            if name != period:
                continue
            if d in DATES:
                path = parent / f"{d}.parquet"
                if sha256(path) != reference:
                    raise ValueError("Development data changed")
                values = read_columns(path, [*names, "ts", "scale", "y_1", "y_60"])
            else:
                values = checked_table(root, symbol, d)
            key = f"{name}/{d}.parquet"
            if sha256(extra / key) != expected[key]:
                raise ValueError("Lagged trades changed")
            t = read_columns(extra / key)
            np.testing.assert_array_equal(t["ts"], values["ts"])
            t["book"] = np.column_stack([values[k] for k in names]).astype(np.float32)
            for k in ("scale", "y_1", "y_60"):
                t[k] = values[k]
            pieces.append(t)
        panel = {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}
        if any(not np.isfinite(v).all() for v in panel.values()) or np.any(
            np.diff(panel["ts"]) <= 0
        ):
            raise ValueError("Incomplete panel")
        panels[name] = panel
    if any(
        panels["june_btc"]["ts"][-1] + 60000 >= panels[name]["ts"][0] for name in EVAL
    ):
        raise ValueError("Training-label overlap")
    return panels


def daily(t, h, p):
    time = t["ts"]
    day = time // 86400000
    dates, starts = np.unique(day, return_index=True)
    if len(dates) != 31 or np.any(np.diff(dates) != 1):
        raise ValueError("Incomplete calendar")
    out = {}
    for spec in ("full", "disjoint"):
        selected = np.ones(len(time), bool)
        if spec == "disjoint":
            selected = (time + 1) % (max(5, h) * 1000) == 0
        results = []
        for first, last in zip(starts, np.r_[starts[1:], len(time)], strict=True):
            ix = np.flatnonzero(selected[first:last]) + first
            results.append(score(p[ix], t[f"y_{h}"][ix]).tolist())
        out[spec] = results
    return out


def verify_controls(root, run, h, period, predictions):
    if period == "july_btc":
        all_values = np.load(run / "gb_book" / "static.npy", allow_pickle=False)
        target = all_values[:, HORIZONS.index(h)]
    else:
        symbol, dates = PERIODS[period]
        columns = []
        for d in dates:
            path = root / "august" / "forecasts" / symbol / f"{d}.parquet"
            if sha256(path) != read_json(path.with_suffix(".json"))["sha256"]:
                raise ValueError("Original forecast changed")
            columns.append(read_columns(path, [f"p{h}"])[f"p{h}"])
        target = np.concatenate(columns)
    np.testing.assert_array_equal(target, predictions)


def cases():
    yield "book", 0, (1, 60)
    for kind in VARIANTS:
        for train_lag in LAGS:
            yield kind, train_lag, ((1, 60) if kind in ("all", "non_rpi") else (1,))


def evaluate(root, panels, run, params, rounds, kind, train_lag, horizons):
    import lightgbm as lgb

    learn = panels["june_btc"]
    x = matrix(learn, kind, train_lag)
    tr = lgb.Dataset(x, label=learn["y_1"] / learn["scale"], params=params).construct()
    outputs = []
    delays = LAGS if kind in ("all", "non_rpi") else (train_lag,)
    for h in horizons:
        tr.set_label(learn[f"y_{h}"] / learn["scale"])
        model = lgb.train(params, tr, num_boost_round=rounds[h])
        for period in EVAL:
            table = panels[period]
            for test_lag in delays:
                values = matrix(table, kind, test_lag)
                p = model.predict(values, num_threads=4) * table["scale"]
                if kind == "book":
                    verify_controls(root, run, h, period, p)
                rows = daily(table, h, p)
                outputs.append(
                    {
                        "period": period,
                        "h": h,
                        "kind": kind,
                        "columns": values.shape[1],
                        "fit_lag": train_lag,
                        "eval_lag": test_lag,
                        "rounds": rounds[h],
                        **rows,
                    }
                )
    return outputs


def run_all(root):
    _, run, names = sources(root)
    panels = collect(root, run, names["gb_book"])
    tuning = read_json(run / "gb_book" / "tuning.json")
    params = tuning["parameters"]
    rounds = {h: tuning["selected"][HORIZONS.index(h)] for h in (1, 60)}
    if rounds != {1: 200, 60: 134}:
        raise ValueError("Unexpected iteration budgets")
    folder = root / "diagnostics" / "matched"
    tag = {
        "available": sha256(root / "diagnostics" / "available" / "manifest.json"),
        "code": sha256(Path(__file__)),
    }
    rows = []
    for kind, lag, horizons in cases():
        path = folder / f"{kind}-{lag}.json"
        if path.exists():
            saved = read_json(path)
            if saved["tag"] != tag:
                raise ValueError("Refit inputs changed")
            batch = saved["rows"]
        else:
            batch = evaluate(root, panels, run, params, rounds, kind, lag, horizons)
            write_json(path, {"tag": tag, "rows": batch})
        print(kind, lag, len(batch), "evaluations", flush=True)
        rows.extend(batch)
    if len(rows) != 141:
        raise ValueError("Incomplete fit grid")
    write_json(folder / "matched.json", {"tag": tag, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run_all(parser.parse_args().root)
