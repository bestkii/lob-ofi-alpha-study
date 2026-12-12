"""Independent direct-slice audit of changes to OFI values, using the one-second cache."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def read(path, columns=None):
    table = pq.ParquetFile(path).read(columns=columns, use_threads=False)
    return {k: table[k].to_numpy() for k in table.column_names}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def direct(book, level, w, end):
    hour = slice(end - 3599, end + 1)
    assert (
        end >= 3599
        and np.all(book["valid"][hour])
        and not np.any(book["interrupted"][hour])
    )
    q = np.rint(1e6 * book[f"bid_qty_{level}"][hour]) + np.rint(
        1e6 * book[f"ask_qty_{level}"][hour]
    )
    denominator = float(np.median(q))
    flow = book[f"ofi_{level}"][end - w + 1 : end + 1]
    numerator = sum(round(v * 1_000_000) for v in flow)
    return np.float32(min(5.0, max(-5.0, numerator / denominator)))


def verify(root):
    run = root / "week2" / "runs" / "b97745654dd79de7"
    panel = root / "week2" / "panel" / load(run / "identity.json")["panel"][:16]
    names = load(run / "features.json")["gb_book"]
    calculated = 0
    samples = 0
    for prefix, symbol, start, days in [
        ("june_btc", "BTCUSDT", date(2025, 6, 1), 30),
        ("july_btc", "BTCUSDT", date(2025, 7, 1), 31),
        ("august_btc", "BTCUSDT", date(2025, 8, 1), 31),
        ("august_eth", "ETHUSDT", date(2025, 8, 1), 31),
    ]:
        for offset in range(days):
            day = start + timedelta(days=offset)
            book = read(
                root / "parquet" / f"symbol={symbol}" / f"date={day}" / "book.parquet"
            )
            folder = (
                panel if day.month < 8 else root / "diagnostics" / "features" / symbol
            )
            x = read(folder / f"{day}.parquet", ["ts", *names])
            edited = read(root / "diagnostics" / "ofi_grid" / prefix / f"{day}.parquet")
            idx = np.searchsorted(book["ts"], x["ts"])
            np.testing.assert_array_equal(book["ts"][idx], x["ts"])
            cases = {
                (i, j): v
                for i, j, v in zip(
                    edited["row"], edited["column"], edited["fixed"], strict=True
                )
            }
            assert len(cases) == len(edited["row"])
            calculated += len(cases)
            for col, name in enumerate(names):
                if name.startswith("ofi_l"):
                    for i in (0, len(idx) // 2, len(idx) - 1):
                        if (i, col) not in cases:
                            cases[i, col] = np.float32(x[name][i])
                            samples += 1
            for (i, j), expected in cases.items():
                feature = names[j]
                assert feature.startswith("ofi_l")
                level, span = feature[5:-1].split("_")
                value = direct(book, int(level), int(span), idx[i])
                assert value == expected, (prefix, day, i, j, value, expected)
        print(
            prefix,
            calculated,
            "changes and",
            samples,
            "controls checked cumulatively",
            flush=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    verify(parser.parse_args().root)
