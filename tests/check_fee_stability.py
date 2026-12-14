"""Direct day-index resampling on all 16 published anchor ledgers. Offline only."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DIMS = ("symbol", "h", "style", "rule", "direction", "delay", "amount")


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return tuple(r[k] for k in DIMS)


def stress(n, paid, days):
    mean = paid.sum() / n.sum()
    omitted = []
    for width in (1, 7):
        candidates = []
        for begin in range(len(paid) - width + 1):
            idx = [i for i in range(len(paid)) if not begin <= i < begin + width]
            candidates.append(paid[idx].sum() / n[idx].sum())
        omitted.append(min(candidates))
    vals = paid[days].sum(axis=1) / n[days].sum(axis=1)
    return {
        "net_bps": mean,
        "first_bps": paid[:15].sum() / n[:15].sum(),
        "second_bps": paid[15:].sum() / n[15:].sum(),
        "min_drop_day_bps": omitted[0],
        "min_drop_week_bps": omitted[1],
        "positive_days": int((paid > 0).sum()),
        "days_with_fills": int((n > 0).sum()),
        "point_lo": np.percentile(vals, 2.5),
        "point_hi": np.percentile(vals, 97.5),
        "dispersion": vals.std(ddof=1),
    }, np.abs(vals - mean) / vals.std(ddof=1)


def check(root):
    folder = root / "august" / "verified"
    destination = root / "diagnostics" / "fee_stability"
    config = json.loads((folder / "study.json").read_text(encoding="utf8"))[
        "resampling"
    ]
    draws = config["repetitions"]
    length = config["block_days"]
    assert draws == 10000 and length == 3
    gen = np.random.default_rng(config["seed"])
    first = gen.integers(0, 31, size=(draws, 11))
    days = np.array(
        [
            [int(t + j) % 31 for t in starts for j in range(length)][:31]
            for starts in first
        ]
    )
    daily = defaultdict(list)
    for row in read(folder / "daily.csv"):
        daily[key(row)].append(row)
    assert len(daily) == 16
    arrays = {}
    for k, rows in daily.items():
        assert [v["day"] for v in rows] == [f"2025-08-{i:02d}" for i in range(1, 32)]
        arrays[k] = tuple(
            np.array([float(v[field]) for v in rows])
            for field in ("filled", "gross_sum_bps", "exit_ratio_sum")
        )
    counter = 0
    peak = np.zeros(draws)
    for r in read(destination / "fee-bands.csv"):
        if key(r) not in arrays:
            continue
        n, g, value = arrays[key(r)]
        f0, f1 = map(float, (r["entry_fee_bps"], r["exit_fee_bps"]))
        values, dev = stress(n, g - (f0 * n + f1 * value), days)
        for field, observed in values.items():
            np.testing.assert_allclose(
                float(r[field]), observed, atol=1e-10, rtol=0, err_msg=field
            )
        peak = np.maximum(peak, dev)
        counter += 1
    assert counter == 208
    (master,) = [
        v for v in read(destination / "fee-blocks.csv") if v["block_days"] == "3"
    ]
    bound = float(np.percentile(peak, 95))
    assert bound <= float(master["critical"]) + 1e-10
    print(
        len(daily),
        "paths",
        counter,
        "cases",
        draws,
        "draws",
        round(bound, 6),
        "anchor maximum cutoff",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    check(parser.parse_args().root)
