"""Opt-in, offline reference replay. No production parsers, bins or order-book helpers."""

import argparse
import csv
import gzip
import hashlib
import json
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

ROOT = Path(__file__).parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/study_v2.yaml").read_text(encoding="utf-8"))
CASES = [(s, d) for s, days in CONFIG["data"]["audit_sample"].items() for d in days]
PRICE = lru_cache(maxsize=4096)(Decimal)


def _read(symbol, day, kind):
    folder = ROOT / "data" / "parquet" / f"symbol={symbol}" / f"date={day}"
    table = pq.ParquetFile(folder / f"{kind}.parquet").read()
    start = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()) * 1000
    grid = np.arange(start + 999, start + 86400000, 1000)
    clock = "ts" if kind == "book" else "trade_time"
    np.testing.assert_array_equal(table[clock].to_numpy(), grid)
    return (
        ROOT / "data" / "raw_cache" / symbol,
        start,
        {name: table[name].to_numpy() for name in table.column_names},
    )


def reference_book(symbol, day):
    cache, start, data = _read(symbol, day, "book")
    sides = {"b": {}, "a": {}}
    price_qty = {
        key: [(data[f"{name}_px_{i}"], data[f"{name}_qty_{i}"]) for i in range(1, 11)]
        for key, name in [("b", "bid"), ("a", "ask")]
    }
    with (
        zipfile.ZipFile(cache / f"{day}_{symbol}_ob200.data.zip") as z,
        z.open(z.namelist()[0]) as raw,
    ):
        messages = map(json.loads, raw)
        msg = next(messages, None)
        first = msg
        assert first["type"] == "snapshot"
        last = -1
        for i, cut in enumerate(data["ts"].tolist()):
            events = 0
            while msg and msg["ts"] <= cut:
                if msg["type"] == "snapshot":
                    sides = {"b": {}, "a": {}}
                for key, levels in sides.items():
                    for raw_p, q in msg["data"][key]:
                        p = PRICE(raw_p)
                        if Decimal(q):
                            levels[p] = q
                        else:
                            levels.pop(p, None)
                last = msg["ts"]
                events += last >= start
                msg = next(messages, None)
            assert data["updates"][i] == events
            assert data["book_ts"][i] == last
            if last == -1 or cut - last > 2000:
                assert not data["valid"][i]
                assert np.isnan(data["bid_px_1"][i])
                continue
            # Never silently skip a missing or unexpectedly invalid second.
            assert data["valid"][i] and 0 <= cut - last <= 2000
            for key, levels in sides.items():
                best = sorted(levels, reverse=key == "b")[:10]
                for p, (px, qty) in zip(best, price_qty[key], strict=True):
                    assert float(p) == px[i] and float(levels[p]) == qty[i]
        final = msg
        for message in messages:
            final = message
        assert final and final["type"] == "snapshot"

        def signature(m):
            body = json.dumps(m, sort_keys=True, separators=(",", ":")).encode()
            return hashlib.sha256(body).hexdigest()

        return {
            "first": signature(first),
            "last": signature(final),
            "valid_seconds": int(data["valid"].sum()),
            "book_events": int(data["updates"].sum()),
        }


@pytest.mark.parametrize(("symbol", "day"), CASES)
def test_full_second_end_reference(symbol, day):
    reference_book(symbol, day)


def reference_trades(symbol, day):
    cache, start, data = _read(symbol, day, "trades")
    # Accumulate base units exactly before conversion to the stored float representation.
    expected = {key: [0] * 86400 for key in data if key != "trade_time"}
    with gzip.open(cache / f"{symbol}_{day}.csv.gz", "rt") as raw:
        rows = csv.reader(raw)
        assert next(rows) == ["id", "timestamp", "price", "volume", "side", "rpi"]
        for _, t, _, qty, side, rpi in rows:
            i = (int(t) - start) // 1000
            if 0 <= i < 86400:
                for prefix in ["", "rpi_"] if int(rpi) else [""]:
                    expected[prefix + side + "_qty"][i] += Decimal(qty)
                    expected[prefix + "trades"][i] += 1
    for key, v in expected.items():
        if key.endswith("trades"):
            np.testing.assert_array_equal(v, data[key])
        else:
            np.testing.assert_allclose(
                np.asarray(v, dtype=float), data[key], rtol=1e-12, atol=1e-13
            )
    return sum(expected["trades"])


@pytest.mark.parametrize(("symbol", "day"), CASES)
def test_decimal_trade_totals_every_second(symbol, day):
    reference_trades(symbol, day)


def verify_development(wait_seconds):
    """Record replay evidence as partitions arrive, with no network requests."""
    if not __debug__:
        raise RuntimeError("Reference checks need Python assertions enabled")
    records = ROOT / "data" / "audit" / "reference"
    records.mkdir(exist_ok=True, parents=True)
    last = None
    for i in range(61):
        day = str(date(2025, 6, 1) + timedelta(days=i))
        manifest = (
            ROOT
            / "data"
            / "parquet"
            / "symbol=BTCUSDT"
            / f"date={day}"
            / "manifest.json"
        )
        deadline = time.monotonic() + wait_seconds
        while not manifest.is_file():
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f"Waiting for daily partition {day}")
            time.sleep(5)
        evidence = records / f"{day}.json"
        key = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if evidence.exists():
            check = json.loads(evidence.read_text(encoding="utf-8"))
            if check["manifest_sha256"] != key:
                raise ValueError(f"Daily manifest changed for {day}")
        else:
            check = reference_book("BTCUSDT", day)
            check["trades"] = reference_trades("BTCUSDT", day)
            check["manifest_sha256"] = key
            check["day"] = day
            check["boundary_matches"] = None if last is None else check["first"] == last
            tmp = evidence.with_suffix(".part")
            tmp.write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
            tmp.replace(evidence)
        assert check["day"] == day
        assert check["boundary_matches"] == (
            None if last is None else check["first"] == last
        )
        last = check["last"]
        print(
            day,
            "verified",
            check["valid_seconds"],
            "valid seconds, boundary",
            check["boundary_matches"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline 61-day reference replay")
    parser.add_argument(
        "--wait-seconds", type=int, default=0, help="Maximum wait per missing partition"
    )
    verify_development(parser.parse_args().wait_seconds)
