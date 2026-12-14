"""Verify and materialize a read-only diagnostic copy of the August feature rows."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..execution.grid import verify_source
from ..execution.tape import AUGUST, SYMBOLS, read_columns, save_columns
from ..features.microstructure import book_features
from ..ingest.bybit_downloader import sha256, write_json
from ..ingest.pipeline import partition
from .holdout import locked_inputs, read_json

STUDY_SHA = "a07917d49646240c23d241a983cd373943e31b296e11bd9a70cded5ad1d19276"


def study_lock(root):
    if sha256(root / "august" / "verified" / "study.json") != STUDY_SHA:
        raise ValueError("Static study absent or changed")
    return locked_inputs(root)


def row_path(root, symbol, day):
    return root / "diagnostics" / "features" / symbol / f"{day}.parquet"


def checked_table(root, symbol, day):
    path = row_path(root, symbol, day)
    meta = read_json(path.with_suffix(".json"))
    if meta["sha256"] != sha256(path) or meta["static"] != STUDY_SHA:
        raise ValueError("Feature cache changed")
    return read_columns(path)


def materialize(args):
    import lightgbm as lgb

    root, symbol, day, locked = args
    cfg, _, _, names, paths = locked
    path = row_path(root, symbol, day)
    src = root / "august" / "forecasts" / symbol / f"{day}.parquet"
    marker = path.with_suffix(".json")
    check = verify_source(root, symbol, day)
    folder = partition(root, symbol, day)
    if read_json(folder / "manifest.json")["outputs"]["book.parquet"][
        "sha256"
    ] != sha256(folder / "book.parquet"):
        raise ValueError("Source book changed")
    key = {
        "static": STUDY_SHA,
        "symbol": symbol,
        "day": str(day),
        "id": check["forecast"],
    }
    if marker.exists():
        prior = read_json(marker)
        if {k: prior[k] for k in key} != key or sha256(path) != prior["sha256"]:
            raise ValueError("Inconsistent intermediate table")
        return prior
    f = read_columns(src)
    book = read_columns(folder / "book.parquet")
    idx = np.searchsorted(book["ts"], f["ts"])
    np.testing.assert_array_equal(book["ts"][idx], f["ts"])
    arrays = book_features(book, cfg["features"])
    x = np.ascontiguousarray(
        np.column_stack([arrays[k][idx] for k in names]), dtype=np.float32
    )
    scale = np.maximum(1.0, f["vol"])
    for h, file in paths.items():
        m = lgb.Booster(model_file=str(file))
        np.testing.assert_array_equal(m.predict(x, num_threads=2) * scale, f[f"p{h}"])
    values = {
        "ts": f["ts"],
        "scale": scale,
        **{k: x[:, j] for j, k in enumerate(names)},
    }
    values.update({f"y_{h}": f[f"y{h}"] for h in (1, 5, 10, 30, 60, 300)})
    output = {**key, "rows": len(idx), "sha256": save_columns(path, values)}
    write_json(marker, output)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=2)
    args = parser.parse_args()
    locked = study_lock(args.root)
    jobs = [(args.root, s, d, locked) for s in SYMBOLS for d in AUGUST]
    seen = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(materialize, jobs), 1):
            seen.append(row)
            if i % 5 == 0 or i == len(jobs):
                print(i, "days, both static models reproduced", flush=True)
    write_json(args.root / "diagnostics" / "features" / "manifest.json", seen)


if __name__ == "__main__":
    main()
