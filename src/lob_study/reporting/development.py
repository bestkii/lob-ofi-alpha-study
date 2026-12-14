"""Offline completeness and interruption audit for BTC June and July.

No labels enter this module. Exclusions are retrospective research metadata only.
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..ingest.bybit_downloader import atomic_path, sha256, write_json
from ..ingest.grid import book_messages
from ..ingest.pipeline import build_day, midnight
from ..ingest.trades import trade_rows

DAY_MS = 86400000


def iso(ts):
    return (
        datetime.fromtimestamp(ts / 1000, UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def interruptions(events, start, stale_ms):
    """Locate update gaps and in-day resets, including a long final silence."""
    end = start + DAY_MS
    result = []
    prev = None
    for msg in events:
        ts = int(msg["ts"])
        if not start <= ts < end:
            continue
        if prev is not None:
            before = int(prev["ts"])
            gap = ts - before
            reset = msg["type"] == "snapshot"
            broken = not reset and int(msg["data"]["u"]) != int(prev["data"]["u"]) + 1
            if gap > stale_ms or reset or broken:
                result.append(
                    {
                        "last_ms": before,
                        "next_ms": ts,
                        "duration_ms": gap,
                        "stale_ms": max(gap - stale_ms, 0),
                        "recovery": "snapshot" if reset else "delta",
                        "update_id_break": broken,
                        "next_update_id": int(msg["data"]["u"]),
                    }
                )
        prev = msg
    if prev and end - int(prev["ts"]) > stale_ms:
        before = int(prev["ts"])
        result.append(
            {
                "last_ms": before,
                "next_ms": end,
                "duration_ms": end - before,
                "stale_ms": end - before - stale_ms,
                "recovery": "end_of_file",
                "update_id_break": False,
                "next_update_id": None,
            }
        )
    return result


def annotate_prints(events, rows):
    """Count archive prints strictly inside each interval, for diagnostics only."""
    times = np.fromiter((int(r["timestamp"]) for r in rows), dtype=np.int64)
    if np.any(np.diff(times) < 0):
        raise ValueError("Trade archive is not chronological")
    for event in events:
        left = np.searchsorted(times, event["last_ms"], side="right")
        right = np.searchsorted(times, event["next_ms"], side="left")
        event["prints_inside"] = max(int(right - left), 0)


def merged_windows(intervals, start, end, buffer_ms):
    """Expand closed intervals, clip to [start, end), then take their union."""
    windows = []
    for left, right in sorted(intervals):
        if right < left:
            raise ValueError("Unordered exclusion interval")
        lo, hi = max(left - buffer_ms, start), min(right + buffer_ms, end - 1)
        if hi < lo:
            continue
        if windows and lo <= windows[-1][1] + 1:
            windows[-1][1] = max(windows[-1][1], hi)
        else:
            windows.append([lo, hi])
    return windows


def _daily(root, data, symbol, day):
    folder = root / "parquet" / f"symbol={symbol}" / f"date={day}"
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing daily partition {day}")
    rec = build_day(root, data, symbol, day, offline=True)
    proof = root / "audit" / "reference" / f"{day}.json"
    ref = json.loads(proof.read_text(encoding="utf-8"))
    book = rec["book"]
    if (
        ref["manifest_sha256"] != sha256(manifest)
        or ref["day"] != str(day)
        or ref["valid_seconds"] != 86400 - book["invalid_seconds"]
        or ref["book_events"] != book["events"]
        or ref["trades"] != rec["trades"]["events"]
    ):
        raise ValueError(f"Reference replay and saved partition disagree on {day}")
    events = []
    if book["stale_ms"] or book["snapshots"] > 1 or book["update_id_breaks"]:
        archive = (
            root / "raw_cache" / symbol / Path(rec["inputs"]["spot_ob200"]["url"]).name
        )
        events = interruptions(
            book_messages(archive), midnight(day), rec["contract"]["stale_ms"]
        )
        if sum(g["stale_ms"] for g in events) != book["stale_ms"]:
            raise ValueError(f"Stale intervals do not reconcile on {day}")
        trade_file = (
            root / "raw_cache" / symbol / Path(rec["inputs"]["spot_trades"]["url"]).name
        )
        annotate_prints(events, trade_rows(trade_file))
    table = pq.ParquetFile(folder / "book.parquet").read(
        columns=["ts", "valid", "book_ts"]
    )
    times, valid, quote = (col.to_numpy() for col in table.columns)
    initial = quote == -1
    if (
        np.any(initial & valid)
        or np.any(quote > times)
        or np.count_nonzero(initial) != book["leading_ms"] // 1000
    ):
        raise ValueError(f"Invalid as-of alignment on {day}")
    return {
        **rec,
        "reference": ref,
        "interruptions": events,
        "opening_invalid_seconds": int(initial.sum()),
    }, times[~valid]


def summarize(records):
    b = [row["book"] for row in records]
    t = [row["trades"] for row in records]

    def size(group):
        return sum(file["bytes"] for r in records for file in r[group].values())

    return {
        "days": len(records),
        "book_events": sum(x["events"] for x in b),
        "trade_events": sum(x["events"] for x in t),
        "trade_volume_btc": sum(x["volume_base"] for x in t),
        "rpi_volume_share": sum(x["rpi_volume_base"] for x in t)
        / sum(x["volume_base"] for x in t),
        "rpi_count_share": sum(x["rpi_events"] for x in t)
        / sum(x["events"] for x in t),
        "raw_bytes": size("inputs"),
        "parquet_bytes": size("outputs"),
        "book_empty_minutes": sum(x["empty_minutes"] for x in b),
        "trade_empty_minutes": sum(x["empty_minutes"] for x in t),
        "matching_boundaries": sum(
            r["reference"]["boundary_matches"] is True for r in records
        ),
        "opening_invalid_seconds": sum(r["opening_invalid_seconds"] for r in records),
        "flagged_days": [r["day"] for r in records if r["review"]],
        **{
            k: sum(x[k] for x in b)
            for k in (
                "stale_ms",
                "long_gaps",
                "invalid_seconds",
                "crossed",
                "snapshot_checks",
                "snapshot_mismatches",
                "outside_day",
                "update_id_breaks",
                "seq_backwards",
                "negative_latency",
            )
        },
    }


def audit(root, cfg, days):
    start, end = midnight(date(2025, 6, 1)), midnight(date(2025, 8, 1))
    if len(days) != 61 or any(
        symbol != "BTCUSDT" or midnight(day) != start + j * DAY_MS
        for j, (symbol, day) in enumerate(days)
    ):
        raise ValueError("Expected all 61 BTC days in order")
    records, excluded = [], []
    for symbol, day in days:
        row, invalid = _daily(root, cfg["data"], symbol, day)
        if records and (
            not row["reference"]["boundary_matches"]
            or row["reference"]["first"] != records[-1]["reference"]["last"]
        ):
            row["review"] = [*row["review"], "boundary_mismatch"]
        records.append(row)
        excluded.extend((ts, ts) for ts in invalid.tolist())
        excluded.extend((g["last_ms"], g["next_ms"]) for g in row["interruptions"])
        # A daily file can start a fraction of a second after midnight.
        if row["book"]["leading_ms"] > 0:
            excluded.append(
                (midnight(day), midnight(day) + row["book"]["leading_ms"] - 1)
            )
    # The outer edges and the June/July train-validation split are fixed ex ante.
    split = midnight(date(2025, 7, 1))
    excluded.extend((edge, edge) for edge in (start, split, end))
    buffer = cfg["splits"]["purge_gap_seconds"] * 1000
    if buffer < 1000 * max(cfg["targets"]["horizons_seconds"]):
        raise ValueError("Purging buffer shorter than maximum horizon")
    windows = merged_windows(excluded, start, end, buffer)
    summary = summarize(records)
    summary["buffer_seconds"] = buffer // 1000
    summary["excluded_grid_seconds"] = sum(
        (hi + 1 - start) // 1000 - (lo - start) // 1000 for lo, hi in windows
    )
    return {"summary": summary, "days": records, "exclusions_ms_inclusive": windows}


def save_audit(root, result):
    directory = root / "audit"
    write_json(directory / "btc-development.json", result)
    with (
        atomic_path(directory / "exclusions.csv") as tmp,
        tmp.open("w", encoding="utf8", newline="") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(["first_excluded_utc_inclusive", "last_excluded_utc_inclusive"])
        writer.writerows(
            (iso(lo), iso(hi)) for lo, hi in result["exclusions_ms_inclusive"]
        )
