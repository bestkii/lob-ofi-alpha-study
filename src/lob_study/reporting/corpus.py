"""Check the 123 source partitions and 121 adjacent midnight handoffs offline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pc

from ..execution.tape import AUGUST, SYMBOLS, event_path
from ..ingest.bybit_downloader import HOSTS, fetch, sha256, write_json
from ..ingest.pipeline import inspect_partition, midnight, partition
from ..models.dataset import DATES
from ..models.holdout import read_json
from ..models.secondary import study_lock
from .august import csv_file


def inspect_ids(path, day, count):
    tab = pc.read_csv(
        path,
        read_options=pc.ReadOptions(use_threads=False),
        convert_options=pc.ConvertOptions(
            column_types={"timestamp": pa.int64(), "id": pa.int64()},
            include_columns=["timestamp", "id"],
        ),
    )
    t = tab["timestamp"].to_numpy()
    start = midnight(day)
    sel = (t >= start) & (t < start + 86400000)
    ids = tab["id"].to_numpy()[sel]
    if (
        not len(ids)
        or len(ids) != count
        or ids[0] != 1
        or ids[-1] != count
        or not (np.diff(ids) == 1).all()
        or (np.diff(t) < 0).any()
    ):
        raise ValueError(f"Non-consecutive print stream at {day}")
    return (
        int(ids[0]),
        int(ids[-1]),
        int(t[sel][0] - start),
        int(start + 86400000 - t[sel][-1]),
    )


def corpus(root):
    cfg, *_ = study_lock(root)
    dev = {
        d["day"]: d["reference"]
        for d in read_json(root / "audit" / "btc-development.json")["days"]
    }
    source = cfg["data"]["endpoints"]
    rows = []
    checksums = []
    for symbol in SYMBOLS:
        dates = (DATES if symbol == SYMBOLS[0] else []) + AUGUST
        prior = last_tail = None
        for day in dates:
            folder = partition(root, symbol, day)
            m = inspect_partition(folder)
            if m["day"] != str(day) or m["symbol"] != symbol:
                raise ValueError("Unexpected source")
            manifest = sha256(folder / "manifest.json")
            tape_bytes = 0
            if day in AUGUST:
                ep = event_path(root, symbol, day)
                e = read_json(ep / "verified.json")
                if manifest != e["manifest"]:
                    raise ValueError("Changed August source")
                for k, v in e["artifacts"].items():
                    if sha256(ep / k) != v:
                        raise ValueError("Changed August event tape")
                    tape_bytes += (ep / k).stat().st_size
                checked = bool(e.get("boundary_proof"))
            else:
                e = dev[str(day)]
                if manifest != e["manifest_sha256"]:
                    raise ValueError("Changed development source")
                checked = False
            if prior is not None and e["first"] != prior:
                raise ValueError("Book handoff failure")
            prior = e["last"]
            paths = {}
            for kind in HOSTS:
                path, info = fetch(root, source, kind, symbol, day, offline=True)
                if info != m["inputs"][kind]:
                    raise ValueError("Archive receipt mismatch")
                paths[kind] = path
                checksums.append(
                    {"symbol": symbol, "day": str(day), "kind": kind, **info}
                )
            b, t = m["book"], m["trades"]
            if (
                b["snapshot_mismatches"]
                or (not b["snapshot_checks"] and not checked)
                or b["untrusted"]
                or b["update_id_breaks"]
                or b["crossed"]
                or t["id_breaks"]
            ):
                raise ValueError("Unresolved source status")
            first, end, lead, tail = inspect_ids(paths["spot_trades"], day, t["events"])
            rows.append(
                {
                    "symbol": symbol,
                    "day": str(day),
                    "book_events": b["events"],
                    "trades": t["events"],
                    "rpi_prints": t["rpi_events"],
                    "volume_base": t["volume_base"],
                    "rpi_base": t["rpi_volume_base"],
                    "long_gaps": b["long_gaps"],
                    "stale_ms": b["stale_ms"],
                    "book_empty_minutes": b["empty_minutes"],
                    "print_empty_minutes": t["empty_minutes"],
                    "invalid_seconds": b["invalid_seconds"],
                    "outside_book": b["outside_day"],
                    "outside_prints": t["outside_day"],
                    "checked_alt_boundary": int(checked),
                    "first_id": first,
                    "last_id": end,
                    "elapsed_between_files_ms": lead + last_tail
                    if last_tail is not None
                    else None,
                    "first_print_ms_after_midnight": lead,
                    "last_print_ms_to_midnight": tail,
                    "archive_bytes": sum(v["bytes"] for v in m["inputs"].values()),
                    "grid_bytes": sum(v["bytes"] for v in m["outputs"].values()),
                    "august_tape_bytes": tape_bytes,
                }
            )
            last_tail = tail
            if len(rows) % 10 == 0 or day == dates[-1]:
                print(len(rows), symbol, day, flush=True)
    if len(rows) != 123 or len(checksums) != 246:
        raise ValueError("Incomplete inventory")
    summary = {
        k: sum(r[k] for r in rows)
        for k in rows[0]
        if k
        not in (
            "day",
            "symbol",
            "volume_base",
            "rpi_base",
            "first_id",
            "last_id",
            "elapsed_between_files_ms",
            "first_print_ms_after_midnight",
            "last_print_ms_to_midnight",
        )
    }
    summary.update(
        archives=len(checksums),
        symbol_days=len(rows),
        book_boundaries=len(rows) - len(SYMBOLS),
        file_local_print_sequences=sum(
            r["first_id"] == 1 and r["last_id"] == r["trades"] for r in rows
        ),
        chronological_print_boundaries=sum(
            (r["elapsed_between_files_ms"] or 0) > 0 for r in rows
        ),
        print_id_scope="File-local row numbers. Cross-day completeness is unverified.",
    )
    dest = root / "audit" / "corpus"
    write_json(dest / "summary.json", summary)
    csv_file(dest / "daily.csv", rows)
    csv_file(dest / "archives.csv", checksums)
    print("Consecutive file-local print ID sets", summary["file_local_print_sequences"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    corpus(args.root)
