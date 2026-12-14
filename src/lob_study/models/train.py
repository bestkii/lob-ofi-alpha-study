"""June-only tuning followed by fixed or weekly-refitted July predictions."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..ingest.bybit_downloader import atomic_path, sha256, write_json
from ..ingest.pipeline import midnight
from .dataset import DATES, HORIZONS

BOOK_MODELS = ("ridge0", "ridge1", "ridge2", "gb_book")
PROXIES = ("ridge3", "ridge3_ex", "gb4", "gb4_ex")
MODEL_NAMES = BOOK_MODELS + PROXIES


def feature_sets(names):
    base = [
        c
        for c in names
        if c in ("spread_bps", "micro_skew") or c.startswith(("ret_", "rv_"))
    ]
    l1 = base + [c for c in names if c == "qi_1" or c.startswith("ofi_l1_")]
    book = l1 + [c for c in names if c.startswith(("qi_", "ofi_")) and c not in l1]
    all_prints = book + [c for c in names if c.startswith("all_")]
    strict = book + [c for c in names if c.startswith("ex_")]
    if list(map(len, (base, l1, book, all_prints, strict))) != [9, 14, 52, 60, 60]:
        raise ValueError("Unexpected feature dimensions")
    return dict(
        zip(
            MODEL_NAMES,
            (base, l1, book, book, all_prints, strict, all_prints, strict),
            strict=True,
        )
    )


def schedules(mode):
    first = DATES[30]
    end = DATES[-1] + timedelta(days=1)
    if mode == "static":
        return [(DATES[0], first, end)]
    if mode != "weekly":
        raise ValueError("Unexpected training mode")
    boundaries = [first] + [d for d in DATES[31:] if d.weekday() == 0] + [end]
    return [
        (d - timedelta(days=14), d, stop) for d, stop in itertools.pairwise(boundaries)
    ]


@dataclass
class Panel:
    x: np.ndarray
    y: np.ndarray
    ts: np.ndarray
    scale: np.ndarray
    spread: np.ndarray

    def at(self, day):
        return int(np.searchsorted(self.ts, midnight(day)))


def load_panel(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    files = []
    for d, r in zip(DATES, manifest["records"], strict=True):
        path = folder / f"{d}.parquet"
        if r["day"] != str(d) or sha256(path) != r["sha256"]:
            raise ValueError("Panel manifest mismatch")
        files.append(path)
    table = pq.read_table(files)
    sets = feature_sets(table.column_names)
    names = sets["ridge3"] + sets["ridge3_ex"][52:]
    x = np.column_stack([table[c].to_numpy() for c in names])
    y = np.column_stack([table[f"y_{h}"].to_numpy() for h in HORIZONS])
    ts = table["ts"].to_numpy()
    if (
        not np.all(np.diff(ts) > 0)
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
    ):
        raise ValueError("Non-finite or unordered panel")
    return (
        Panel(x, y, ts, table["scale"].to_numpy(), table["spread_bps"].to_numpy()),
        sets,
        names,
    )


def ridge_fit(x, y, penalties):
    """Minimize mean squared loss plus lambda times squared standardized weights."""
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-12] = 1
    z = (x - mean) / std
    intercept = y.mean(axis=0)
    gram = (z.T @ z) / len(x)
    rhs = (z.T @ (y - intercept)) / len(x)
    models = []
    for penalty in penalties:
        w = np.linalg.solve(gram + penalty * np.eye(len(mean)), rhs) / std[:, None]
        models.append((w, intercept - mean @ w))
    return models


def fit_ridge(panel, features, spec, mode, hp=None):
    y = panel.y / panel.scale[:, None]
    if hp is None:
        split = panel.at(DATES[30 - spec["tune_tail_days"]])
        end = panel.at(DATES[30])
        penalties = spec["ridge_penalties"]
        models = ridge_fit(features[:split], y[:split], penalties)
        errors = np.array(
            [
                np.mean((features[split:end] @ w + b - y[split:end]) ** 2, axis=0)
                for w, b in models
            ]
        )
        hp = {
            "selected": [penalties[k] for k in errors.argmin(axis=0)],
            "penalties": penalties,
            "inner_mse": errors.tolist(),
        }
    forecasts = []
    last = None
    for begin, cut, stop in schedules(mode):
        a, b, c = map(panel.at, (begin, cut, stop))
        selected = hp["selected"]
        grid = sorted(set(selected))
        fits = ridge_fit(features[a:b], y[a:b], grid)
        w = np.column_stack(
            [fits[grid.index(p)][0][:, j] for j, p in enumerate(selected)]
        )
        offset = np.array([fits[grid.index(p)][1][j] for j, p in enumerate(selected)])
        forecasts.append((features[b:c] @ w + offset) * panel.scale[b:c, None])
        last = (w, offset)
    return np.vstack(forecasts), hp, last


def fit_tree(panel, features, spec, mode, folder, hp=None):
    import lightgbm as lgb

    params = spec["gbdt"].copy()
    rounds = params.pop("max_rounds")
    patience = params.pop("patience")
    params.update(
        objective="regression",
        metric="l2",
        deterministic=True,
        force_col_wise=True,
        num_threads=4,
        verbosity=-1,
        feature_pre_filter=False,
    )
    y = panel.y / panel.scale[:, None]
    x = np.ascontiguousarray(features, dtype=np.float32)

    def dataset(a, b, ref=None):
        return lgb.Dataset(
            x[a:b], label=y[a:b, 0], reference=ref, params=params
        ).construct()

    if hp is None:
        split = panel.at(DATES[30 - spec["tune_tail_days"]])
        end = panel.at(DATES[30])
        tr = dataset(0, split)
        va = dataset(split, end, tr)
        hp = {"selected": [], "inner_mse": [], "parameters": params}
        for j in range(len(HORIZONS)):
            tr.set_label(y[:split, j])
            va.set_label(y[split:end, j])
            history = {}
            m = lgb.train(
                params,
                tr,
                num_boost_round=rounds,
                valid_sets=[va],
                callbacks=[
                    lgb.early_stopping(patience, verbose=False),
                    lgb.record_evaluation(history),
                ],
            )
            hp["selected"].append(int(m.best_iteration))
            hp["inner_mse"].append(history["valid_0"]["l2"])
        del tr, va
    forecasts = []
    for begin, cut, stop in schedules(mode):
        a, b, c = map(panel.at, (begin, cut, stop))
        train = dataset(a, b)
        block = []
        for j, h in enumerate(HORIZONS):
            train.set_label(y[a:b, j])
            m = lgb.train(params, train, num_boost_round=hp["selected"][j])
            block.append(m.predict(x[b:c], num_threads=4) * panel.scale[b:c])
            if mode == "static":
                with atomic_path(folder / f"model-{h}s.txt") as tmp:
                    m.save_model(str(tmp))
        forecasts.append(np.column_stack(block))
    return np.vstack(forecasts), hp


def run_models(panel_dir, cfg, run):
    from threadpoolctl import threadpool_limits

    panel, sets, names = load_panel(panel_dir)
    spec = cfg["development"]
    cut = panel.at(DATES[30])
    valid = {"ts": panel.ts[cut:], "spread_bps": panel.spread[cut:]}
    valid.update({f"y_{h}": panel.y[cut:, i] for i, h in enumerate(HORIZONS)})
    with atomic_path(run / "july.parquet") as tmp:
        pq.write_table(pa.table(valid), tmp, compression="zstd")
    write_json(run / "features.json", sets)
    print(f"Aligned rows: June {cut:,}, July {len(panel.ts) - cut:,}", flush=True)
    for key, cols in sets.items():
        dest = run / key
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / "complete.json").is_file():
            check = json.loads((dest / "complete.json").read_text(encoding="utf8"))
            if all(sha256(dest / k) == v for k, v in check.items()):
                print(f"Verified cached {key}", flush=True)
                continue
            raise ValueError(f"Changed model outputs: {key}")
        inputs = panel.x[:, [names.index(k) for k in cols]]
        hp = None
        for mode in ("static", "weekly"):
            if key.startswith("ridge"):
                with threadpool_limits(limits=2, user_api="blas"):
                    pred, hp, (w, offset) = fit_ridge(panel, inputs, spec, mode, hp)
                if mode == "static":
                    write_json(
                        dest / "weights.json",
                        {"w": w.tolist(), "bias": offset.tolist(), "columns": cols},
                    )
            else:
                pred, hp = fit_tree(panel, inputs, spec, mode, dest, hp)
            if pred.shape != panel.y[cut:].shape or not np.isfinite(pred).all():
                raise ValueError(f"Bad prediction array {key}")
            with atomic_path(dest / f"{mode}.npy") as tmp, tmp.open("wb") as f:
                np.save(f, pred, allow_pickle=False)
            print(key, mode, hp["selected"], flush=True)
        write_json(dest / "tuning.json", hp)
        write_json(
            dest / "complete.json",
            {
                p.name: sha256(p)
                for p in dest.iterdir()
                if p.is_file() and p.suffix != ".part"
            },
        )
