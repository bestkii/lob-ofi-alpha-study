"""Compare an archived training day with a replay in which only its future is changed."""

import hashlib
from datetime import date

import numpy as np
import pyarrow.parquet as pq

from ..ingest.bybit_downloader import fetch
from ..ingest.grid import book_messages, replay
from ..ingest.pipeline import build_day, midnight, partition
from ..ingest.trades import aggregate, trade_rows
from .microstructure import book_features, trade_proxies

PROBE = "future-ts375ms-cts-10s-bid2-ask3-flip-triple-v2"


def perturb_books(stream, cutoff):
    for event in stream:
        if int(event["ts"]) > cutoff:
            levels = event["data"].copy()
            for key, factor in (("b", 2), ("a", 3)):
                levels[key] = [
                    (price, factor * float(size)) for price, size in levels[key]
                ]
            # Delay delivery to exercise price-only features too. Never advance
            # future messages across the cutoff, even as their engine clocks move.
            event = dict(
                event,
                data=levels,
                ts=int(event["ts"]) + 375,
                cts=int(event["cts"]) - 10000,
            )
        yield event


def perturb_trades(stream, cutoff):
    for row in stream:
        if int(row["timestamp"]) > cutoff:
            row = dict(
                row,
                volume=3 * float(row["volume"]),
                side="sell" if row["side"].lower() == "buy" else "buy",
            )
        yield row


def compare_prefix(reference, changed, n):
    """Require exact bytes, a real observation per column and an effective mutation."""
    if not reference or reference.keys() != changed.keys():
        raise ValueError("Different or empty comparison schema")
    digest = hashlib.sha256()
    altered = 0
    for key in sorted(reference):
        left, right = reference[key], changed[key]
        if (
            left.dtype != right.dtype
            or left.shape != right.shape
            or not 0 < n < len(left)
        ):
            raise ValueError(f"Incompatible prefix comparison: {key}")
        prefix = left[:n].tobytes()
        if not np.isfinite(left[:n]).any():
            raise ValueError(f"Vacuous all-missing prefix: {key}")
        if prefix != right[:n].tobytes():
            raise ValueError(f"Future perturbation changed prefix: {key}")
        digest.update(
            key.encode("ascii")
            + b"\0"
            + left.dtype.str.encode("ascii")
            + b"\0"
            + prefix
        )
        altered += left[n:].tobytes() != right[n:].tobytes()
    if not altered:
        raise ValueError("Positive control failed: no future values changed")
    return {
        "columns": len(reference),
        "rows_compared": n,
        "changed_suffix_columns": altered,
        "prefix_sha256": digest.hexdigest(),
    }


def _read(path):
    table = pq.ParquetFile(path).read()
    return {name: table[name].to_numpy() for name in table.column_names}


def verify_training_day(root, cfg):
    """Scope is fixed. Do not run feature diagnostics on validation or held-out dates."""
    symbol, day = "BTCUSDT", date(2025, 6, 1)
    start = midnight(day)
    n = 12 * 3600
    cutoff = start + n * 1000 - 1
    data = cfg["data"]
    if data["top_k_levels"] != 10:
        raise ValueError("The feature gate requires ten levels")
    saved = build_day(root, data, symbol, day, offline=True)
    if saved["review"]:
        raise ValueError("Resolve training-day integrity flags before testing features")
    folder = partition(root, symbol, day)

    def raw(kind):
        return fetch(root, data["endpoints"], kind, symbol, day, offline=True)[0]

    baseline = _read(folder / "book.parquet")
    altered, _ = replay(
        perturb_books(book_messages(raw("spot_ob200")), cutoff),
        symbol,
        start,
        depth=10,
        stale_ms=data["stale_quote_threshold_ms"],
    )
    features = cfg["features"]
    checks = {
        "book_grid": compare_prefix(baseline, altered, n),
        "book_features": compare_prefix(
            book_features(baseline, features), book_features(altered, features), n
        ),
    }
    baseline = _read(folder / "trades.parquet")
    altered, _ = aggregate(
        perturb_trades(trade_rows(raw("spot_trades")), cutoff), start
    )
    checks["trade_grid"] = compare_prefix(baseline, altered, n)
    for exclude in (False, True):
        checks["archive_proxy_ex_rpi" if exclude else "archive_proxy_all"] = (
            compare_prefix(
                trade_proxies(baseline, features, exclude_rpi=exclude),
                trade_proxies(altered, features, exclude_rpi=exclude),
                n,
            )
        )
    for key in ("book_features", "archive_proxy_all", "archive_proxy_ex_rpi"):
        if checks[key]["columns"] != checks[key]["changed_suffix_columns"]:
            raise ValueError(f"Insufficient perturbation coverage in {key}")
    return {
        "probe": PROBE,
        "symbol": symbol,
        "day": str(day),
        "cutoff_ms": cutoff,
        "checks": checks,
        "inputs": saved["inputs"],
        "outputs": saved["outputs"],
        "features": features,
        "contract": saved["contract"],
        "trade_caveat": "Archive timestamp only. No claim of trade publication causality.",
    }
