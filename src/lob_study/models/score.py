"""Prespecified validation selection and a locked record for a later test."""

import json

import numpy as np
import pyarrow.parquet as pq
import yaml

from ..ingest.bybit_downloader import atomic_path, sha256, write_json
from .dataset import HORIZONS
from .metrics import evaluate, nw_mean_t, per_day
from .train import BOOK_MODELS, MODEL_NAMES


def choose(rows):
    eligible = [
        r
        for r in rows
        if r["mode"] == "static"
        and r["model"] in BOOK_MODELS
        and r["base"]["r2"] > 0
        and r["nonoverlap"]["r2"] > 0
        and (r["base"]["mean_daily_ic"] or 0) > 0
    ]
    return max(eligible, key=lambda r: r["base"]["r2"], default=None)


def snapshot(run, row):
    m, h = row["model"], row["horizon"]
    model = run / m / (f"model-{h}s.txt" if m.startswith("gb") else "weights.json")
    tune = json.loads((run / m / "tuning.json").read_text(encoding="utf8"))
    return {
        "model": m,
        "mode": "static",
        "horizon_seconds": h,
        "model_sha256": sha256(model),
        "selected_rounds_or_penalty": tune["selected"][HORIZONS.index(h)],
        "july_r2": row["base"]["r2"],
        "july_mean_daily_ic": row["base"]["mean_daily_ic"],
        "decile_edges_bps": row["edges_bps"],
        "abs_signal_threshold_bps": row["abs_cut_bps"],
    }


def fixed_profile(run, selected, labels, ts):
    """Descriptive decay of ONE frozen forecast, without reselection across horizons."""
    if selected is None:
        return []
    h0 = selected["horizon"]
    predictions = np.load(run / selected["model"] / "static.npy", allow_pickle=False)
    p = predictions[:, HORIZONS.index(h0)]
    side = np.sign(p)
    active = (np.abs(p) >= selected["abs_cut_bps"]) & (side != 0)
    series = []
    for h in HORIZONS:
        y = labels[f"y_{h}"].to_numpy()
        daily = per_day(ts, y, p)
        series.append(
            {
                "horizon": h,
                "ic": float(np.mean([d["ic"] for d in daily])),
                "signed_mid_bps": float(np.mean(side[active] * y[active])),
            }
        )
    return series


def score(run, panel_dir, cfg):
    spec = cfg["development"]
    valid = pq.ParquetFile(run / "july.parquet").read()
    ts = valid["ts"].to_numpy()
    spread = valid["spread_bps"].to_numpy()
    baseline = np.load(run / "ridge0" / "static.npy", allow_pickle=False)
    rows = []
    log = []
    for m in MODEL_NAMES:
        saved = json.loads((run / m / "complete.json").read_text(encoding="utf8"))
        if not all(sha256(run / m / k) == v for k, v in saved.items()):
            raise ValueError("Changed stored forecasts")
        for mode in ("static", "weekly"):
            pred = np.load(run / m / f"{mode}.npy", allow_pickle=False)
            for j, h in enumerate(HORIZONS):
                y = valid[f"y_{h}"].to_numpy()
                r = evaluate(ts, y, pred[:, j], spread, h, spec)
                paired = (y - baseline[:, j]) ** 2 - (y - pred[:, j]) ** 2
                r["vs_static_ridge0_nw_t"] = nw_mean_t(
                    paired, max(1, h // 5), ts // 5000
                )
                entry = {
                    "model": m,
                    "mode": mode,
                    "horizon": h,
                    "proxy": m not in BOOK_MODELS,
                }
                rows.append({**entry, **r})
                log.append(
                    {
                        **entry,
                        "tuning_sha256": saved["tuning.json"],
                        "prediction_sha256": saved[f"{mode}.npy"],
                        "july_r2": r["base"]["r2"],
                        "strict_r2": r["nonoverlap"]["r2"],
                        "july_abs_cut_bps": r["abs_cut_bps"],
                        "edges_bps": r["edges_bps"],
                    }
                )
        print("Scored", m, flush=True)
    selected = choose(rows)
    reference = next(
        (
            r
            for r in rows
            if selected
            and r["mode"] == "static"
            and r["model"] == selected["model"]
            and r["horizon"] == spec["reference_seconds"]
        ),
        None,
    )
    manifest = json.loads((panel_dir / "manifest.json").read_text(encoding="utf8"))
    write_json(run / "trials.json", log)
    freeze = {
        "run": run.name,
        "period": "2025-06 training / 2025-07 validation",
        "holdout": "unopened for modeling",
        "selection": spec["selection"],
        "eligible_models": list(BOOK_MODELS),
        "grid_seconds": 5,
        "trial_count": len(log),
        "abs_quantile": spec["signal_abs_quantile"],
        "identity_sha256": sha256(run / "identity.json"),
        "trials_sha256": sha256(run / "trials.json"),
        "feature_order_sha256": sha256(run / "features.json"),
        "primary": snapshot(run, selected) if selected else None,
        "reference": snapshot(run, reference) if reference else None,
        "test_retention_ratio": None,
    }
    with atomic_path(run / "freeze.yaml") as tmp:
        tmp.write_text(yaml.safe_dump(freeze, sort_keys=False), encoding="utf8")
    result = {
        "freeze": freeze,
        "scores": rows,
        "panel": manifest["records"],
        "fixed_profile": fixed_profile(run, selected, valid, ts),
    }
    write_json(run / "validation.json", result)
    return result
