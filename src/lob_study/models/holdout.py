"""Locked August inference. No estimator fitting, threshold estimation, or score tuning."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from ..execution.tape import AUGUST, SYMBOLS, event_path, read_columns, save_columns
from ..features.microstructure import book_features
from ..ingest.bybit_downloader import sha256, write_json
from ..ingest.pipeline import midnight, partition
from ..reporting.development import DAY_MS, merged_windows
from .dataset import eligibility, fingerprint, forward

PIN = "0d0ae42fcaca8bbade627f941058b40547a6dcf6527e7436e0cd9fd4c174edb8"


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def locked_inputs(root):
    cfg = yaml.safe_load(Path("configs/study_v2.yaml").read_text(encoding="utf8"))
    protocol = yaml.safe_load(
        Path("configs/august_protocol.yaml").read_text(encoding="utf8")
    )
    if protocol["symbols"] != list(SYMBOLS) or protocol["horizons_seconds"] != [1, 60]:
        raise ValueError("Protocol drift")
    folder = root / "week2" / "runs" / protocol["run_id"]
    if not sha256(folder / "freeze.yaml") == protocol["freeze_sha256"] == PIN:
        raise ValueError("Unknown model selection")
    freeze = yaml.safe_load((folder / "freeze.yaml").read_text(encoding="utf8"))
    for name, k in [
        ("features.json", "feature_order_sha256"),
        ("identity.json", "identity_sha256"),
        ("trials.json", "trials_sha256"),
    ]:
        if sha256(folder / name) != freeze[k]:
            raise ValueError("Training evidence changed")
    if fingerprint(cfg, root) != read_json(folder / "identity.json")["panel"]:
        raise ValueError("Feature or configuration hash mismatch")
    models = {}
    for k in ("primary", "reference"):
        f = freeze[k]
        h = f["horizon_seconds"]
        path = folder / f["model"] / f"model-{h}s.txt"
        if sha256(path) != f["model_sha256"]:
            raise ValueError(f"Changed model for {h}s")
        models[h] = path
    names = read_json(folder / "features.json")["gb_book"]
    if len(names) != 52 or any(k.startswith(("all_", "ex_", "y_")) for k in names):
        raise ValueError("Unexpected predictors")
    return cfg, protocol, freeze, names, models


def day_windows(start, book, evidence, leading_ms):
    spans = [tuple(g) for g in evidence["breaks_ms"]]
    spans.extend((t, t) for t in book["ts"][~book["valid"]].tolist())
    spans.append((start, start + max(0, leading_ms - 1)))
    end = start + DAY_MS
    spans.append((end, end))
    return merged_windows(spans, start, end, 300000)


def july_bins(pred, edges):
    if len(edges) != 9 or np.any(np.diff(edges) < 0):
        raise ValueError("Expected ordered frozen edges")
    return np.searchsorted(edges, pred, side="right").astype(np.int8) + 1


def predictions(book, windows, features, ordered, models, freeze):
    arrays = book_features(book, features)
    if set(arrays) != set(ordered):
        raise ValueError("Feature set changed since fitting")
    eligible = eligibility(book["ts"], book["valid"], windows)
    base = np.arange(4, len(eligible), 5)
    take = eligible[base] & (base + 300 < len(eligible))
    for name in ordered:
        take &= np.isfinite(arrays[name][base])
    idx = base[take]
    if not len(idx):
        raise ValueError("No eligible decision points")
    x = np.ascontiguousarray(
        np.column_stack([arrays[k][idx] for k in ordered]), dtype=np.float32
    )
    mid = (book["bid_px_1"] + book["ask_px_1"]) / 2
    vol = arrays["rv_1800s_bps"][idx]
    scale = np.maximum(1.0, vol)
    values = {
        "ts": book["ts"][idx],
        "mid": mid[idx],
        "spread": arrays["spread_bps"][idx],
        "vol": vol,
    }
    for k in ("primary", "reference"):
        rule = freeze[k]
        h = rule["horizon_seconds"]
        pred = models[h].predict(x, num_threads=2) * scale
        if not np.all(np.isfinite(pred)):
            raise ValueError("Invalid forecast")
        values[f"p{h}"] = pred
        values[f"bins{h}"] = july_bins(pred, rule["decile_edges_bps"])
        values[f"trigger{h}"] = np.abs(pred) > rule["abs_signal_threshold_bps"]
    # Targets are kept separate until every frozen forecast is final.
    for h in (1, 5, 10, 30, 60, 300):
        values[f"y{h}"] = forward(mid, idx, h)
        if not np.all(np.isfinite(values[f"y{h}"])):
            raise ValueError("Invalid evaluation target")
    return values


def evaluate_one(root, symbol, day, locked, models):
    cfg, _, freeze, names, _ = locked
    event = event_path(root, symbol, day) / "verified.json"
    evidence = read_json(event)
    source = partition(root, symbol, day)
    meta = read_json(source / "manifest.json")
    if evidence["manifest"] != sha256(source / "manifest.json") or meta["outputs"][
        "book.parquet"
    ]["sha256"] != sha256(source / "book.parquet"):
        raise ValueError("Source changed since replay")
    dest = root / "august" / "forecasts" / symbol
    path = dest / f"{day}.parquet"
    marker = path.with_suffix(".json")
    identity = {
        "freeze": PIN,
        "day": str(day),
        "symbol": symbol,
        "events": sha256(event),
        "inference_code": sha256(Path(__file__)),
        "protocol": sha256(Path("configs/august_protocol.yaml")),
    }
    if marker.is_file():
        saved = read_json(marker)
        if saved["identity"] != identity or sha256(path) != saved["sha256"]:
            raise ValueError("Existing forecasts do not match the protocol")
        return saved
    book = read_columns(source / "book.parquet")
    start = midnight(day)
    np.testing.assert_array_equal(book["ts"], start + np.arange(86400) * 1000 + 999)
    windows = day_windows(start, book, evidence, meta["book"]["leading_ms"])
    values = predictions(book, windows, cfg["features"], names, models, freeze)
    signature = save_columns(path, values)
    saved = {
        "identity": identity,
        "exclusions_ms": windows,
        "rows": len(values["ts"]),
        "sha256": signature,
    }
    write_json(marker, saved)
    return saved


def run(root, wait):
    import lightgbm as lgb

    locked = locked_inputs(root)
    models = {h: lgb.Booster(model_file=str(path)) for h, path in locked[-1].items()}
    seen = []
    for sym in SYMBOLS:
        last = None
        for day in AUGUST:
            marker = event_path(root, sym, day) / "verified.json"
            deadline = time.monotonic() + wait
            while not marker.is_file():
                if time.monotonic() > deadline:
                    raise FileNotFoundError(marker)
                time.sleep(4)
            e = read_json(marker)
            if last is not None and last != e["first"]:
                raise ValueError(f"Cross-day discrepancy at {sym} {day}")
            last = e["last"]
            rec = evaluate_one(root, sym, day, locked, models)
            print(sym, day, rec["rows"], "scored", flush=True)
            seen.append(rec)
    write_json(root / "august" / "forecast_manifest.json", seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    run(args.root, args.wait_seconds)
