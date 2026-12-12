"""Joint calendar stress for every scenario in the historical fee table."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..execution.carry import resolve
from ..ingest.bybit_downloader import sha256
from ..models.holdout import read_json
from ..models.secondary import study_lock
from ..reporting.august import (
    DATES,
    KEY,
    csv_file,
    fee_pairs,
    group_paths,
    read_evidence,
)
from ..reporting.outcomes import day_blocks

FEES = ("entry_fee_bps", "exit_fee_bps")
BLOCKS = (1, 3, 5, 7)


def identify(row):
    return tuple(str(row[k]) for k in KEY + FEES)


def reconcile(root, cfg, protocol):
    directory = root / "august" / "verified"
    manifest = read_json(directory / "manifest.json")
    path = directory / "fees.csv"
    if sha256(path) != manifest["results"]["fees.csv"]:
        raise ValueError("Fee table changed")
    with path.open(encoding="utf8", newline="") as stream:
        original = {identify(r): r for r in csv.DictReader(stream)}
    if len(original) != 5120:
        raise ValueError("Incomplete fees")
    _, daily, unresolved = read_evidence(root)
    daily, unresolved, _ = resolve(root, daily, unresolved)
    keys = []
    completed = []
    cash = []
    omitted = 0
    for key, group, failed in group_paths(daily, unresolved):
        n = np.array([r["filled"] for r in group], dtype=np.float64)
        gross = np.array([r["gross_bps"] for r in group])
        ratio = np.array([r["exit_ratio"] for r in group])
        for left, right in fee_pairs(cfg, protocol, key["style"] == "maker"):
            meta = {**key, "entry_fee_bps": left, "exit_fee_bps": right}
            expected = original.pop(identify(meta))
            if failed:
                if expected["status"] != "unresolved" or expected["net_bps"] != "":
                    raise ValueError("Priced open exposure")
                omitted += 1
                continue
            if (
                expected["status"] != "ok"
                or n.sum() != int(expected["filled"])
                or [r["day"] for r in group] != DATES
            ):
                raise ValueError("Different daily fee ledger")
            paid = gross - n * left - ratio * right
            np.testing.assert_allclose(
                paid.sum() / n.sum(), float(expected["net_bps"]), rtol=0, atol=1e-10
            )
            keys.append(meta)
            completed.append(n)
            cash.append(paid)
    if original or omitted != 480 or len(keys) != 4640:
        raise ValueError("Unreconciled fee cases")
    return keys, np.stack(completed), np.stack(cash)


def profile_ids(n, cash):
    """Exact equality of counts and net sums by day. Equal means alone do not qualify."""
    if (
        n.shape != cash.shape
        or n.ndim != 2
        or not np.isfinite(n).all()
        or not np.isfinite(cash).all()
    ):
        raise ValueError("Invalid profile")
    if np.any(n < 0) or np.any(n != np.floor(n)) or np.any((n == 0) & (cash != 0)):
        raise ValueError("Invalid fill count or cash without fills")
    seen = {}
    return np.array(
        [seen.setdefault(tuple(r), len(seen) + 1) for r in np.column_stack((n, cash))]
    )


def ratio(paid, filled):
    if (
        not np.isfinite(paid).all()
        or not np.isfinite(filled).all()
        or np.any(filled <= 0)
    ):
        raise ValueError("Missing support")
    return paid / filled


def leave_minimum(n, cash, length):
    """Delete each whole span without wrapping at either edge of the study."""

    def remaining(x):
        windows = np.lib.stride_tricks.sliding_window_view(x, length, axis=1)
        return x.sum(axis=1, keepdims=True) - windows.sum(axis=-1)

    return ratio(remaining(cash), remaining(n)).min(axis=1)


def split_checks(n, cash):
    def subset(s):
        return ratio(cash[:, s].sum(axis=1), n[:, s].sum(axis=1))

    return {
        "net_bps": subset(slice(None)),
        "first_bps": subset(slice(0, 15)),
        "second_bps": subset(slice(15, None)),
        "min_drop_day_bps": leave_minimum(n, cash, 1),
        "min_drop_week_bps": leave_minimum(n, cash, 7),
        "positive_days": (cash > 0).sum(axis=1),
        "days_with_fills": (n > 0).sum(axis=1),
    }


def joint(n, cash, w, chunk=64):
    if (
        w.ndim != 2
        or w.shape[1] != n.shape[1]
        or len(w) < 2
        or (w < 0).any()
        or (w.sum(axis=1) != n.shape[1]).any()
    ):
        raise ValueError("Broken calendar block weights")
    estimate = ratio(cash.sum(axis=1), n.sum(axis=1))
    maxima = np.zeros(len(w))
    scale = np.zeros(len(n))
    point = np.empty((2, len(n)))
    for start in range(0, len(n), chunk):
        sl = slice(start, start + chunk)
        draws = ratio(w @ cash[sl].T, w @ n[sl].T)
        point[:, sl] = np.quantile(draws, [0.025, 0.975], axis=0)
        scale[sl] = draws.std(axis=0, ddof=1)
        if (scale[sl] <= 0).any() or not np.isfinite(scale[sl]).all():
            raise ValueError("Unidentified dispersion")
        deviation = np.abs(draws - estimate[sl]) / scale[sl]
        maxima = np.maximum(maxima, deviation.max(axis=1))
    multiplier = float(np.quantile(maxima, 0.95))
    return multiplier, {
        "point_lo": point[0],
        "point_hi": point[1],
        "dispersion": scale,
        "joint_lo": estimate - multiplier * scale,
        "joint_hi": estimate + multiplier * scale,
    }


def totals(profiles, stats, indices):
    i = np.asarray(indices)
    positive = stats["net_bps"][i] > 0

    def count(mask):
        return int(np.sum(mask))

    def distinct(mask):
        return len(np.unique(profiles[i][mask]))

    point = positive & (stats["point_lo"][i] > 0)
    family = positive & (stats["joint_lo"][i] > 0)
    halves = positive & (stats["first_bps"][i] > 0) & (stats["second_bps"][i] > 0)
    day = positive & (stats["min_drop_day_bps"][i] > 0)
    week = positive & (stats["min_drop_week_bps"][i] > 0)
    all_checks = family & point & halves & day & week
    return {
        "priced": len(i),
        "profiles": len(np.unique(profiles[i])),
        "positive": count(positive),
        "positive_profiles": distinct(positive),
        "both_halves": count(halves),
        "all_drop_day": count(day),
        "all_drop_week": count(week),
        "point_positive": count(point),
        "joint_positive": count(family),
        "joint_profiles": distinct(family),
        "all_checks": count(all_checks),
        "all_profiles": distinct(all_checks),
    }


def run(root):
    cfg, protocol, *_ = study_lock(root)
    keys, n, cash = reconcile(root, cfg, protocol)
    profiles = profile_ids(n, cash)
    stats = split_checks(n, cash)
    groups = defaultdict(list)
    fields = ("symbol", "h", "style", *FEES)
    for i, row in enumerate(keys):
        groups[tuple(row[k] for k in fields)].append(i)
    base = protocol["resampling"]["block_days"]
    output = root / "diagnostics" / "fee_stability"
    blocks = []
    for length in BLOCKS:
        options = {
            **protocol,
            "resampling": {**protocol["resampling"], "block_days": length},
        }
        w = day_blocks(len(DATES), options)
        cutoff, draws = joint(n, cash, w)
        values = {**stats, **draws}
        summary = {
            "block_days": length,
            "draws": len(w),
            "critical": cutoff,
            **totals(profiles, values, np.arange(len(n))),
        }
        blocks.append(summary)
        print(summary, flush=True)
        if length == base:
            panels = [
                {**dict(zip(fields, k, strict=True)), **totals(profiles, values, v)}
                for k, v in groups.items()
            ]
            cases = [
                {
                    **r,
                    "profile": int(profiles[i]),
                    **{k: v[i].item() for k, v in values.items()},
                }
                for i, r in enumerate(keys)
            ]
    csv_file(output / "fee-bands.csv", cases)
    csv_file(output / "fee-panels.csv", panels)
    csv_file(output / "fee-blocks.csv", blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
