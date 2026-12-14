"""Audit the arithmetic of 40 OFI inputs without changing the frozen book pipeline."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..execution.tape import read_columns, save_columns
from ..features import precision
from ..features.microstructure import _median
from ..features.precision import WINDOWS, normalized_windows, units
from ..ingest.bybit_downloader import sha256, write_json
from ..ingest.pipeline import partition
from ..models.holdout import read_json
from ..models.secondary import STUDY_SHA, checked_table
from .availability import work_items
from .trade_clock import sources


def median(values):
    try:
        from pandas import Series
    except ImportError:
        return _median(values, 3600)
    return Series(values).rolling(3600).median().to_numpy()


def scaled(book, k, which):
    source = book[f"ofi_{k}"]
    valid = book["valid"] & ~book["interrupted"]
    if not np.array_equal(valid, np.isfinite(source)):
        raise ValueError("Flow support changed")
    combined = np.full(len(source), np.nan)
    bid = units(book[f"bid_qty_{k}"][valid])
    ask = units(book[f"ask_qty_{k}"][valid])
    if np.any(bid <= 0) or np.any(ask <= 0):
        raise ValueError("Empty depth")
    combined[valid] = bid + ask
    den = median(combined)[which]
    if not np.isfinite(den).all():
        raise ValueError("Incomplete one-hour window")
    grid = np.zeros(len(valid), np.int64)
    grid[valid] = units(source[valid])
    if len(grid) > 86400:
        raise ValueError("Unexpected daily length")
    return normalized_windows(grid, which, den)


def load_panel(job, names):
    root, _, s, d, parent, checksum = job
    if checksum is None:
        return checked_table(root, s, d)
    path = parent / f"{d}.parquet"
    if sha256(path) != checksum:
        raise ValueError("Panel checksum")
    return read_columns(path, ["ts", "scale", "y_1", "y_60", *names])


def deltas(book, panel, names):
    which = np.searchsorted(book["ts"], panel["ts"])
    if (
        len(which) == 0
        or np.any(np.diff(which) <= 0)
        or np.any(which < 3599)
        or which[-1] >= len(book["ts"])
    ):
        raise ValueError("Invalid panel positions")
    np.testing.assert_array_equal(book["ts"][which], panel["ts"])
    pieces = []
    for level in range(1, 11):
        case = scaled(book, level, which)
        for w in WINDOWS:
            col = f"ofi_l{level}_{w}s"
            archived = panel[col].astype(np.float32)
            fixed = case[w].astype(np.float32)
            if not np.isfinite(archived).all() or not np.isfinite(fixed).all():
                raise ValueError("Incomplete OFI column")
            ids = np.flatnonzero(archived != fixed)
            pieces.append(
                (
                    ids,
                    np.full(len(ids), names.index(col), dtype=np.int16),
                    archived[ids],
                    fixed[ids],
                )
            )
    return {
        k: np.concatenate(items)
        for k, items in zip(
            ("row", "column", "archived", "fixed"),
            zip(*pieces, strict=True),
            strict=True,
        )
    }


def one_day(args):
    job, names = args
    root, period, s, d, *_ = job
    folder = partition(root, s, d)
    digest = read_json(folder / "manifest.json")["outputs"]["book.parquet"]["sha256"]
    if sha256(folder / "book.parquet") != digest:
        raise ValueError("Book grid changed")
    book = read_columns(folder / "book.parquet")
    panel = load_panel(job, names)
    edits = deltas(book, panel, names)
    dest = root / "diagnostics" / "ofi_grid" / period / f"{d}.parquet"
    return {
        "period": period,
        "day": str(d),
        "rows": len(panel["ts"]),
        "cells": len(edits["row"]),
        "source": digest,
        "sha256": save_columns(dest, edits),
    }


def identity():
    return {
        "static": STUDY_SHA,
        "code": sha256(Path(__file__)),
        "precision": sha256(Path(precision.__file__)),
    }


def run(root, workers):
    _, folder, columns = sources(root)
    names = columns["gb_book"]
    jobs = work_items(root, folder)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(one_day, [(job, names) for job in jobs]), 1):
            results.append(r)
            if i % 10 == 0 or i == len(jobs):
                print(i, r["period"], r["day"], "checked", flush=True)
    write_json(
        root / "diagnostics" / "ofi_grid" / "index.json",
        {"id": identity(), "files": results},
    )
    print("Input values changed", sum(r["cells"] for r in results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    run(args.root, args.workers)
