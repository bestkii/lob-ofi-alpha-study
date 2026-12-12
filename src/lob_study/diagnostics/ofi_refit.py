"""Refit controlled book-only estimators with alternate OFI arithmetic."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..execution.tape import read_columns
from ..ingest.bybit_downloader import sha256
from ..models.dataset import HORIZONS
from ..models.holdout import read_json
from ..models.secondary import study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import interval
from .availability import PERIODS, work_items
from .controls import aggregate, weights
from .matched import EVAL, daily, verify_controls
from .ofi_grid import identity, load_panel
from .trade_clock import sources


def apply_edits(matrix, edits, names):
    row, col, old, fixed = [edits[k] for k in ("row", "column", "archived", "fixed")]
    if (
        not (len(row) == len(col) == len(old) == len(fixed))
        or np.any(old == fixed)
        or not np.isfinite(fixed).all()
    ):
        raise ValueError("Invalid change records")
    if (
        np.any(row < 0)
        or np.any(col < 0)
        or np.any(col >= len(names))
        or np.any(row >= len(matrix))
    ):
        raise ValueError("Change index out of bounds")
    if len(set(zip(row, col, strict=True))) != len(row) or any(
        not names[k].startswith("ofi_l") for k in col
    ):
        raise ValueError("Repeated or unrelated change")
    np.testing.assert_array_equal(matrix[row, col], old)
    altered = matrix.copy()
    altered[row, col] = fixed
    return altered


def get_period(root, jobs, records, names, period):
    base = root / "diagnostics" / "ofi_grid" / period
    pieces = []
    edits = []
    for job, rec in zip(jobs, records, strict=True):
        if job[1] != period:
            continue
        day = str(job[3])
        file = base / f"{day}.parquet"
        if (rec["period"], rec["day"], rec["sha256"]) != (period, day, sha256(file)):
            raise ValueError("Unexpected OFI edits")
        panel = load_panel(job, names)
        diff = read_columns(file)
        if rec["rows"] != len(panel["ts"]) or rec["cells"] != len(diff["row"]):
            raise ValueError("Edit support mismatch")
        edits.append(diff)
        original = np.column_stack([panel[name] for name in names]).astype(np.float32)
        part = {k: panel[k] for k in ("ts", "scale", "y_1", "y_60")}
        part["old"] = original
        part["new"] = apply_edits(original, diff, names)
        pieces.append(part)
    obj = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    if len(pieces) != len(PERIODS[period][1]) or np.any(np.diff(obj["ts"]) <= 0):
        raise ValueError("Unexpected time support")
    changes = {k: np.concatenate([x[k] for x in edits]) for k in edits[0]}
    rows = []
    for j, name in enumerate(names):
        if not name.startswith("ofi_l"):
            continue
        chosen = changes["column"] == j
        a, b = changes["archived"][chosen], changes["fixed"][chosen]
        rows.append(
            {
                "period": period,
                "feature": name,
                "n": len(obj["ts"]),
                "changed": len(b),
                "at_zero": int(np.sum(b == 0)),
                "max_abs": float(np.max(np.abs(a - b), initial=0)),
            }
        )
    return obj, rows


def refit_inputs(t, kind):
    if kind == "archived":
        return t["old"]
    if kind == "matched":
        return t["new"]
    if kind != "restore_zero":
        raise ValueError("Unknown training arithmetic")
    return np.where(t["new"] == 0, t["old"], t["new"])


def decisions(ref, p, threshold):
    def direction(x):
        return np.where(np.abs(x) > threshold, np.sign(x), 0)

    a = direction(ref)
    b = direction(p)
    return {
        "control_triggers": int(np.count_nonzero(a)),
        "triggers": int(np.count_nonzero(b)),
        "lost": int(np.sum((a != 0) & (b == 0))),
        "gained": int(np.sum((a == 0) & (b != 0))),
        "reversed": int(np.sum(a * b < 0)),
        "same_sign": int(np.sum(a * b > 0)),
    }


def contrast(t, h, p, ref, threshold, w):
    def scores(x):
        return aggregate(w, daily(t, h, x)["full"])

    a = scores(ref)
    b = scores(p)
    error = np.abs(p - ref)
    result = {
        "n": len(p),
        "changed": int(np.sum(error > 1e-9)),
        "mean_abs_bps": float(error.mean()),
        "max_abs_bps": float(error.max()),
        **decisions(ref, p, threshold),
    }
    for k in ("r2", "ic"):
        delta = b[k] - a[k]
        result[k] = float(b[k][0])
        result[f"delta_{k}"] = float(delta[0])
        result[f"delta_{k}_lo"], result[f"delta_{k}_hi"] = interval(delta[1:])
    return result


def run(root):
    import lightgbm as lgb

    _, protocol, freeze, names, _ = study_lock(root)
    _, folder, _ = sources(root)
    jobs = work_items(root, folder)
    manifest = read_json(root / "diagnostics" / "ofi_grid" / "index.json")
    if manifest["id"] != identity():
        raise ValueError("OFI transform changed")
    tables = {}
    inputs = []
    for period in PERIODS:
        tables[period], rows = get_period(root, jobs, manifest["files"], names, period)
        inputs.extend(rows)
        print(
            period,
            "rows",
            len(tables[period]["ts"]),
            "changes",
            sum(r["changed"] for r in rows),
            "zeros",
            sum(r["at_zero"] for r in rows),
            flush=True,
        )
    train = tables["june_btc"]
    if any(train["ts"][-1] + 60000 >= tables[p]["ts"][0] for p in EVAL):
        raise ValueError("Label overlap")
    tuning = read_json(folder / "gb_book" / "tuning.json")
    params = tuning["parameters"]
    w = weights(31, protocol)
    results = []
    reference = {}
    inference = {}
    for fit in ("archived", "matched", "restore_zero"):
        x = refit_inputs(train, fit)
        ds = lgb.Dataset(
            x, label=train["y_1"] / train["scale"], params=params
        ).construct()
        for h, role, rounds in ((1, "primary", 200), (60, "reference", 134)):
            if tuning["selected"][HORIZONS.index(h)] != rounds:
                raise ValueError("Wrong budget")
            cutoff = freeze[role]["abs_signal_threshold_bps"]
            ds.set_label(train[f"y_{h}"] / train["scale"])
            model = lgb.train(params, ds, num_boost_round=rounds)
            for label in ("archived", "inference") if fit == "archived" else (fit,):
                for period in EVAL:
                    t = tables[period]
                    m = t["old"] if label == "archived" else t["new"]
                    p = model.predict(m, num_threads=4) * t["scale"]
                    if label == "archived":
                        verify_controls(root, folder, h, period, p)
                        reference[h, period] = p
                    elif label == "inference":
                        inference[h, period] = p
                    elif label == "restore_zero":
                        np.testing.assert_array_equal(inference[h, period], p)
                    delta = contrast(t, h, p, reference[h, period], cutoff, w)
                    results.append(
                        {
                            "period": period,
                            "h": h,
                            "variant": label,
                            "rounds": rounds,
                            **delta,
                        }
                    )
                print(label, h, "checked", flush=True)
    output = root / "diagnostics" / "ofi_grid"
    csv_file(output / "ofi-inputs.csv", inputs)
    csv_file(output / "ofi-precision.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
