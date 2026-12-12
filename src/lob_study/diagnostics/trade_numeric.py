"""Separate training-input rounding from delayed print availability."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..execution.tape import read_columns
from ..ingest.bybit_downloader import sha256
from ..models.holdout import read_json
from ..models.secondary import study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import interval
from .availability import work_items
from .controls import aggregate, weights
from .matched import EVAL, collect, daily, matrix
from .trade_clock import sources


def restore(exact, old, names):
    if exact.shape != old.shape or len(names) != exact.shape[1]:
        raise ValueError("Unmatched training inputs")
    np.testing.assert_array_equal(exact[:, :52], old[:, :52])
    differences = []
    amended = exact.copy()
    for j in range(52, len(names)):
        changed = exact[:, j] != old[:, j]
        zeros = (exact[:, j] == 0) & changed
        if "_tfi_" in names[j]:
            amended[zeros, j] = old[zeros, j]
        differences.append(
            {
                "feature": names[j],
                "n": len(old),
                "changed": int(changed.sum()),
                "changed_at_zero": int(zeros.sum()),
                "max_abs": float(np.max(np.abs(exact[:, j] - old[:, j]))),
            }
        )
    return amended, differences


def original_matrix(root, run, cols, panels, period):
    pieces = []
    for _, kind, _, d, parent, digest in work_items(root, run):
        if kind != period:
            continue
        path = parent / f"{d}.parquet"
        if sha256(path) != digest:
            raise ValueError("Changed development matrix")
        values = read_columns(path, cols)
        pieces.append(np.column_stack([values[k] for k in cols]))
    x = np.ascontiguousarray(np.vstack(pieces), dtype=np.float32)
    np.testing.assert_array_equal(x[:, :52], panels[period]["book"])
    return x


def run(root):
    import lightgbm as lgb

    _, protocol, *_ = study_lock(root)
    _, folder, names = sources(root)
    panels = collect(root, folder, names["gb_book"])
    gb = folder / "gb4"
    params = read_json(gb / "tuning.json")
    if (
        params["selected"][0] != 200
        or params["parameters"]
        != read_json(folder / "gb_book" / "tuning.json")["parameters"]
    ):
        raise ValueError("Unequal archived iteration budgets")
    columns = names["gb4"]
    train = panels["june_btc"]
    orig = original_matrix(root, folder, columns, panels, "june_btc")
    july = original_matrix(root, folder, columns, panels, "july_btc")
    exact = matrix(train, "all", 0)
    zero, changes = restore(exact, orig, columns)
    metrics = []
    w = weights(31, protocol)
    baseline = {}
    for key, inputs in [
        ("archived", orig),
        ("fixed_point", exact),
        ("restore_zero", zero),
    ]:
        ds = lgb.Dataset(
            inputs, label=train["y_1"] / train["scale"], params=params["parameters"]
        )
        model = lgb.train(params["parameters"], ds, num_boost_round=200)
        if key == "archived":
            july_pred = model.predict(july, num_threads=4) * panels["july_btc"]["scale"]
            np.testing.assert_array_equal(
                july_pred, np.load(gb / "static.npy", allow_pickle=False)[:, 0]
            )
        for name in EVAL:
            table = panels[name]
            pred = (
                model.predict(matrix(table, "all", 0), num_threads=4) * table["scale"]
            )
            rec = daily(table, 1, pred)["full"]
            if key == "fixed_point":
                saved = read_json(root / "diagnostics" / "matched" / "all-0.json")[
                    "rows"
                ]
                (row,) = [
                    r
                    for r in saved
                    if r["period"] == name and r["h"] == 1 and r["eval_lag"] == 0
                ]
                np.testing.assert_allclose(rec, row["full"], atol=1e-10, rtol=1e-12)
            stat = aggregate(w, rec)
            if key == "archived":
                baseline[name] = pred, stat
            ref, ctrl = baseline[name]
            error = np.abs(pred - ref)
            contrast = stat["r2"] - ctrl["r2"]
            lo, hi = interval(contrast[1:])
            metrics.append(
                {
                    "fit": key,
                    "period": name,
                    "n": len(pred),
                    "changed": int((error > 1e-9).sum()),
                    "mean_abs_bps": float(error.mean()),
                    "max_abs_bps": float(error.max()),
                    "r2": float(stat["r2"][0]),
                    "delta_r2": float(contrast[0]),
                    "lo": lo,
                    "hi": hi,
                }
            )
        print(key, "complete", flush=True)
    dest = root / "diagnostics" / "matched"
    csv_file(dest / "training-inputs.csv", changes)
    csv_file(dest / "training-arithmetic.csv", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
