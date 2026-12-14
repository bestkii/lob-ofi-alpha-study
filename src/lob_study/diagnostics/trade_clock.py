"""Re-score archived tree models, with trade clocks varied independently."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..execution.grid import verify_source
from ..execution.tape import AUGUST, SYMBOLS, event_path, read_columns
from ..features.microstructure import trade_proxies
from ..ingest.bybit_downloader import sha256, write_json
from ..ingest.pipeline import midnight, partition
from ..models.dataset import HORIZONS
from ..models.holdout import read_json
from ..models.secondary import STUDY_SHA, checked_table, study_lock
from . import volume_tape
from .controls import score
from .volume_tape import DELAYS, VolumeTape

# The non-primary manifest digests were recorded before this extension.
MANIFESTS = {
    "gb_book": "123ee68882108435106adca597223e6dd454985c3513257b83bdec90cd974295",
    "gb4": "0e5c6e8a8d0053d61885d12021fdd07b5256bef2a6fcb90ac3a32604169f120e",
    "gb4_ex": "78b1ed745823e8bc0665ecdcdf987222d16ddd4ad08a8d39b02bd7544c61bc03",
}
_STATE = None


def sources(root):
    cfg, protocol, _, names, _ = study_lock(root)
    run = root / "week2" / "runs" / protocol["run_id"]
    features = read_json(run / "features.json")
    trials = read_json(run / "trials.json")
    for k, digest in MANIFESTS.items():
        folder = run / k
        file = folder / "complete.json"
        if sha256(file) != digest or features[k][:52] != names:
            raise ValueError("Unexpected static tree input")
        proof = read_json(file)
        if any(sha256(folder / p) != v for p, v in proof.items()):
            raise ValueError("Training artifact changed")
        for row in trials:
            if (
                row["model"] == k
                and row["mode"] == "static"
                and row["prediction_sha256"] != proof["static.npy"]
            ):
                raise ValueError("Prediction history changed")
    if (
        tuple(cfg["features"]["tfi_windows_seconds"]) != volume_tape.WINDOWS
        or cfg["features"]["normalization_window_seconds"] != 3600
    ):
        raise ValueError("Unexpected window specification")
    return cfg["features"], run, {k: features[k] for k in MANIFESTS}


def initialize(params):
    import lightgbm as lgb

    global _STATE
    cfg, run, names = params
    models = {}
    for k in MANIFESTS:
        for h in HORIZONS:
            models[k, h] = lgb.Booster(model_file=str(run / k / f"model-{h}s.txt"))
            if models[k, h].num_feature() != len(names[k]):
                raise ValueError("Feature order mismatch")
    _STATE = (cfg, names, models)


def original(trades, cfg, ts):
    slots = np.searchsorted(trades["trade_time"], ts)
    np.testing.assert_array_equal(trades["trade_time"][slots], ts)
    out = {}
    for prefix, ex in [("all_", False), ("ex_", True)]:
        group = trade_proxies(trades, cfg, exclude_rpi=ex)
        out.update({prefix + k: v[slots] for k, v in group.items()})
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Incomplete trade history")
    return out


def predict(model, x, scale):
    return model.predict(x, num_threads=1) * scale


def calculate(root, symbol, day, inputs):
    cfg, names, models = inputs
    ft = checked_table(root, symbol, day)
    t = ft["ts"]
    static = read_columns(root / "august" / "forecasts" / symbol / f"{day}.parquet")
    np.testing.assert_array_equal(t, static["ts"])
    for h in HORIZONS:
        np.testing.assert_array_equal(static[f"y{h}"], ft[f"y_{h}"])
    x = np.ascontiguousarray(
        np.column_stack([ft[k] for k in names["gb_book"]]), dtype=np.float32
    )
    panel = partition(root, symbol, day)
    saved = panel / "trades.parquet"
    if (
        sha256(saved)
        != read_json(panel / "manifest.json")["outputs"][saved.name]["sha256"]
    ):
        raise ValueError("Trade grid changed")
    trade_grid = read_columns(saved)
    tape = VolumeTape(
        read_columns(event_path(root, symbol, day) / "prints.parquet"), midnight(day)
    )
    tape.reconcile(trade_grid)
    baseline = original(trade_grid, cfg, t)
    exact = tape.features(t, 0)
    max_error = {
        key: float(np.max(np.abs(exact[key] - v))) for key, v in baseline.items()
    }
    if max(max_error.values()) > 1e-5:
        raise ValueError("Unexpected trade feature discrepancy")
    rows = []

    def add(model, h, lag, method, p):
        y = ft[f"y_{h}"]
        keep = (t + 1) % (1000 * max(5, h)) == 0
        row = {
            "model": model,
            "h": h,
            "delay_ms": lag,
            "method": method,
            "daily": score(p, y).tolist(),
            "disjoint": score(p[keep], y[keep]).tolist(),
        }
        rows.append(row)

    for h in HORIZONS:
        p = predict(models["gb_book", h], x, ft["scale"])
        if h in (1, 60):
            np.testing.assert_array_equal(p, static[f"p{h}"])
        add("gb_book", h, 0, "book", p)
    zero = {}
    changes = []
    for delay in (None, *DELAYS):
        values = (
            baseline
            if delay is None
            else (exact if delay == 0 else tape.features(t, delay))
        )
        for model in ("gb4", "gb4_ex"):
            matrix = np.ascontiguousarray(
                np.column_stack([x, *(values[k] for k in names[model][52:])]),
                dtype=np.float32,
            )
            for h in HORIZONS if delay in (0, None) else (1, 60):
                p = predict(models[model, h], matrix, ft["scale"])
                add(model, h, delay or 0, "grid" if delay is None else "event", p)
                if delay is None:
                    zero[model, h] = p
                elif delay == 0:
                    diff = np.abs(p - zero[model, h])
                    changes.append(
                        {
                            "model": model,
                            "h": h,
                            "changed": int((diff > 1e-9).sum()),
                            "max_abs_bps": float(diff.max()),
                            "sum_abs_bps": float(diff.sum()),
                        }
                    )
    return {"rows": rows, "errors": max_error, "numeric": changes}


def identity():
    return {
        "study": STUDY_SHA,
        "code": sha256(Path(__file__)),
        "volume": sha256(Path(volume_tape.__file__)),
    }


def compute(job):
    root, symbol, day = job
    check = verify_source(root, symbol, day)
    target = root / "diagnostics" / "trade-flow" / symbol / f"{day}.json"
    tag = {**identity(), "symbol": symbol, "day": str(day), "reference": check}
    if target.exists():
        if read_json(target)["tag"] != tag:
            raise ValueError("Inconsistent trade experiment")
    else:
        result = calculate(root, symbol, day, _STATE)
        write_json(target, {"tag": tag, **result})
    return sha256(target)


def run(root, jobs):
    params = sources(root)
    work = [(root, s, d) for s in SYMBOLS for d in AUGUST]
    outputs = {}
    with ProcessPoolExecutor(
        max_workers=jobs, initializer=initialize, initargs=(params,)
    ) as pool:
        for (_, s, d), digest in zip(work, pool.map(compute, work), strict=True):
            print(s, d, "book locked and trade inputs verified", flush=True)
            outputs[f"{s}/{d}.json"] = digest
    write_json(
        root / "diagnostics" / "trade-flow" / "manifest.json",
        {"id": identity(), "days": outputs},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
