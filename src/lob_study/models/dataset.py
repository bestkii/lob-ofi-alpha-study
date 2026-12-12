"""Build a common five-second panel from verified June/July partitions only."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..features.causality import PROBE
from ..features.microstructure import book_features, trade_proxies
from ..ingest.bybit_downloader import atomic_path, sha256, write_json
from ..ingest.pipeline import midnight, partition

DATES = [date(2025, 6, 1) + timedelta(days=i) for i in range(61)]
HORIZONS = [1, 5, 10, 30, 60, 300]


def validate(cfg, report, gate):
    if (
        cfg["splits"]["btc_train"] != ["2025-06-01", "2025-06-30"]
        or cfg["splits"]["btc_val"] != ["2025-07-01", "2025-07-31"]
        or cfg["targets"]["horizons_seconds"] != HORIZONS
        or cfg["targets"]["base_grid_seconds"] != 5
        or cfg["targets"]["price_definition"] != "mid_price"
        or cfg["targets"]["vol_scaling_window_seconds"] != 1800
    ):
        raise ValueError(
            "Expected BTC June/July, the fixed grid and six mid-price horizons"
        )
    if [(d["symbol"], d["day"]) for d in report["days"]] != [
        ("BTCUSDT", str(day)) for day in DATES
    ]:
        raise ValueError("Invalid development dates")
    if (
        gate.get("probe") != PROBE
        or gate["features"] != cfg["features"]
        or gate["outputs"] != report["days"][0]["outputs"]
        or gate["checks"]["book_features"]["changed_suffix_columns"] != 52
    ):
        raise ValueError("Causality evidence missing or inconsistent")
    summary = report["summary"]
    if (
        summary["matching_boundaries"] != 60
        or summary["snapshot_mismatches"]
        or summary["buffer_seconds"] != cfg["splits"]["purge_gap_seconds"]
        or summary["buffer_seconds"] < max(HORIZONS)
        or cfg["data"]["timestamp_alignment"] != "ts"
    ):
        raise ValueError("Inconsistent data audit")
    for d in report["days"]:
        for gap in d["interruptions"]:
            if not any(
                lo <= gap["last_ms"] - 300000 and hi >= gap["next_ms"] + 300000
                for lo, hi in report["exclusions_ms_inclusive"]
            ):
                raise ValueError("Interrupted interval was not embargoed")
        if (
            set(d["review"]) - {"long_gaps", "stale_ms", "empty_minutes"}
            or sum(x["stale_ms"] for x in d["interruptions"]) != d["book"]["stale_ms"]
        ):
            raise ValueError(f"Unresolved source issue on {d['day']}")


def fingerprint(cfg, root):
    h = hashlib.sha256()
    h.update(json.dumps(cfg, sort_keys=True).encode())
    for path in (
        root / "audit" / "btc-development.json",
        root / "audit" / "causality.json",
        Path(__file__),
        Path(__file__).parents[1] / "features" / "microstructure.py",
    ):
        h.update(path.read_bytes())
    return h.hexdigest()


def eligibility(ts, valid, windows):
    excluded = covered(ts, windows)
    if np.any((~valid) & ~excluded):
        raise ValueError("An invalid grid row lacks a predeclared exclusion")
    return valid & ~excluded


def covered(ts, windows):
    out = np.zeros(len(ts), dtype=bool)
    for lo, hi in windows:
        out[np.searchsorted(ts, lo) : np.searchsorted(ts, hi, side="right")] = True
    return out


def forward(mid, indices, h):
    if h <= 0 or np.any(indices < 0) or np.any(indices + h >= len(mid)):
        raise ValueError("Label exceeds the current day")
    return 10000 * np.log(mid[indices + h] / mid[indices])


def panel(book, trades, cfg, windows):
    ts = book["ts"]
    use = eligibility(ts, book["valid"], windows)
    if not np.array_equal(ts, trades["trade_time"]):
        raise ValueError("Different book and archive bin cuts")
    # Only contemporaneous and trailing inputs. Future-aware exclusions operate
    # on eligibility, never on the historical observations in a rolling window.
    values = book_features(book, cfg["features"])
    for prefix, exclude in (("all_", False), ("ex_", True)):
        values.update(
            {
                prefix + k: v
                for k, v in trade_proxies(
                    trades, cfg["features"], exclude_rpi=exclude
                ).items()
            }
        )
    base = np.arange(4, len(ts), 5)
    candidates = base[use[base]]
    keep = candidates + max(HORIZONS) < len(ts)
    for v in values.values():
        keep &= np.isfinite(v[candidates])
    idx = candidates[keep]
    if not len(idx):
        raise ValueError("Empty daily panel")
    mid = (book["bid_px_1"] + book["ask_px_1"]) / 2
    out = {
        "ts": ts[idx],
        "scale": np.maximum(
            cfg["development"]["volatility_floor_bps"], values["rv_1800s_bps"][idx]
        ),
    }
    out.update({k: v[idx] for k, v in values.items()})
    for h in HORIZONS:
        y = forward(mid, idx, h)
        if not np.all(np.isfinite(y)):
            raise ValueError("Invalid forward mid-price")
        out[f"y_{h}"] = y
    return out, {
        "base": len(base),
        "purged": len(base) - len(candidates),
        "warmup_or_tail": len(candidates) - len(idx),
        "kept": len(idx),
    }


def _read(path):
    t = pq.ParquetFile(path).read(use_threads=False)
    return {name: t[name].to_numpy() for name in t.column_names}


def _one(args):
    root, cfg, d, windows, folder = args
    day = date.fromisoformat(d["day"])
    if day not in DATES or d["symbol"] != "BTCUSDT":
        raise ValueError("Holdout reads prohibited")
    original = partition(root, "BTCUSDT", day)
    for name in ("book.parquet", "trades.parquet"):
        if sha256(original / name) != d["outputs"][name]["sha256"]:
            raise ValueError(f"Changed partition {day} {name}")
    path = folder / f"{day}.parquet"
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        record = json.loads(meta.read_text(encoding="utf8"))
        if record["sha256"] != sha256(path):
            raise ValueError("Panel cache content changed")
        return record
    b = _read(original / "book.parquet")
    if not np.array_equal(b["ts"], midnight(day) + np.arange(86400) * 1000 + 999):
        raise ValueError("Wrong UTC partition")
    out, info = panel(b, _read(original / "trades.parquet"), cfg, windows)
    with atomic_path(path) as tmp:
        pq.write_table(pa.table(out), tmp, compression="zstd")
    record = {**info, "day": day.isoformat(), "sha256": sha256(path)}
    write_json(meta, record)
    return record


def prepare(root, cfg, workers=1):
    report = json.loads(
        (root / "audit" / "btc-development.json").read_text(encoding="utf8")
    )
    gate = json.loads((root / "audit" / "causality.json").read_text(encoding="utf8"))
    validate(cfg, report, gate)
    key = fingerprint(cfg, root)
    folder = root / "week2" / "panel" / key[:16]
    jobs = [
        (root, cfg, r, report["exclusions_ms_inclusive"], folder)
        for r in report["days"]
    ]
    manifest = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(_one, jobs), 1):
            manifest.append(row)
            if i % 10 == 0 or i == 61:
                print(f"Panel {i}/61 through {row['day']}", flush=True)
    write_json(folder / "manifest.json", {"key": key, "records": manifest})
    return folder
