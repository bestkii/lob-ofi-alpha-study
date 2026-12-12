"""Offline cross-check against one-second source prices and serialized static models."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

H = (1, 5, 10, 30, 60, 300)


def read(path, columns=None):
    table = pq.ParquetFile(path).read(columns=columns)
    return {k: table[k].to_numpy() for k in table.column_names}


def check_inputs(root, run):
    identity = json.loads((run / "identity.json").read_text(encoding="utf8"))
    panel = root / "week2" / "panel" / identity["panel"][:16]
    audit = json.loads((root / "audit/btc-development.json").read_text(encoding="utf8"))
    valid = read(run / "july.parquet")
    count = offset = 0
    for i in range(61):
        day = date(2025, 6, 1) + timedelta(days=i)
        data = read(panel / f"{day}.parquet", ["ts", *[f"y_{h}" for h in H]])
        book = read(
            root / "parquet" / "symbol=BTCUSDT" / f"date={day}" / "book.parquet",
            ["ts", "valid", "bid_px_1", "ask_px_1"],
        )
        ts = data["ts"]
        k = np.searchsorted(book["ts"], ts)
        np.testing.assert_array_equal(book["ts"][k], ts)
        assert np.all((ts + 1) % 5000 == 0) and np.all(np.diff(ts) > 0)
        for lo, hi in audit["exclusions_ms_inclusive"]:
            assert not ((ts >= lo) & (ts <= hi)).any()
        mid = 0.5 * (book["bid_px_1"] + book["ask_px_1"])
        invalid = np.cumsum(~book["valid"])
        assert (book["valid"][k]).all()
        assert np.array_equal(invalid[k + 300], invalid[k])
        for h in H:
            expected = 10000 * (np.log(mid[k + h]) - np.log(mid[k]))
            np.testing.assert_allclose(data[f"y_{h}"], expected, atol=3e-11, rtol=1e-11)
        if day.month == 7:
            for col, v in data.items():
                np.testing.assert_array_equal(valid[col][offset : offset + len(ts)], v)
            offset += len(ts)
        count += len(ts)
    assert offset == len(valid["ts"])
    print(
        "All source midpoints, exclusions and six forward targets reconciled",
        count,
        offset,
        flush=True,
    )
    return panel, valid


def verify_static(panel, run, valid):
    columns = json.loads((run / "features.json").read_text(encoding="utf8"))
    tables = [read(panel / f"2025-07-{k:02d}.parquet") for k in range(1, 32)]
    scales = np.concatenate([d["scale"] for d in tables])
    # Check a fixed stratified sample for every model and horizon, then all
    # validation forecasts for the frozen primary model.
    record = json.loads((run / "validation.json").read_text(encoding="utf8"))
    selected = record["freeze"]["primary"]
    for model, features in columns.items():
        assert not any(k.startswith("y_") for k in features)
        if model in ("gb_book", "ridge0", "ridge1", "ridge2"):
            assert not any(k.startswith(("ex_", "all_")) for k in features)
        step = 1 if selected and model == selected["model"] else 83
        x = np.column_stack(
            [np.concatenate([day[k] for day in tables])[::step] for k in features]
        )
        directory = run / model
        scores = np.load(directory / "static.npy", allow_pickle=False)
        if model.startswith("gb"):
            pred = np.column_stack(
                [
                    lgb.Booster(model_file=str(directory / f"model-{h}s.txt")).predict(
                        x.astype(np.float32), num_threads=3
                    )
                    for h in H
                ]
            )
        else:
            params = json.loads((directory / "weights.json").read_text(encoding="utf8"))
            assert features == params["columns"]
            pred = x @ np.asarray(params["w"]) + np.asarray(params["bias"])
        np.testing.assert_allclose(
            scores[::step], pred * scales[::step, None], rtol=1e-10, atol=1e-10
        )
        print(model, "saved model reload", len(x), flush=True)
    assert len(record["scores"]) == 96
    for result in record["scores"]:
        h = result["horizon"]
        forecasts = np.load(
            run / result["model"] / (result["mode"] + ".npy"), mmap_mode="r"
        )
        p = forecasts[:, H.index(h)]
        y = valid[f"y_{h}"]
        for grid, step in [("base", 5), ("nonoverlap", max(5, h))]:
            which = ((valid["ts"] + 1) // 1000) % step == 0
            expected = (
                1
                - np.linalg.norm(y[which] - p[which]) ** 2
                / np.linalg.norm(y[which]) ** 2
            )
            assert abs(expected - result[grid]["r2"]) < 1e-12
            assert int(which.sum()) == result[grid]["n"]
        starts = np.flatnonzero(np.diff(valid["ts"] // 86400000)) + 1
        ics = [
            np.corrcoef(a, b)[0, 1]
            for a, b in zip(np.split(p, starts), np.split(y, starts), strict=True)
        ]
        assert (
            len(ics) == 31
            and abs(np.mean(ics) - result["base"]["mean_daily_ic"]) < 1e-12
        )
    print("All 96 comparisons and 192 grid scores reconciled")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2, user_api="blas"):
        panel, valid = check_inputs(Path("data"), args.run)
        verify_static(panel, args.run, valid)
