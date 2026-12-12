"""Reconcile signed records and export the frozen evaluation with full denominators."""

from __future__ import annotations

import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from ..execution.carry import resolve
from ..execution.grid import DIMENSIONS, PROTOCOL_SHA, anchor, day_path, replay_identity
from ..execution.tape import AUGUST, SYMBOLS, event_path
from ..ingest.bybit_downloader import atomic_path, sha256, write_json
from ..ingest.pipeline import partition
from ..models.holdout import PIN, locked_inputs, read_json
from .episodes import contexts, order_panel, slices, stack
from .outcomes import (
    at_cost,
    day_blocks,
    fee_case,
    forecast_stats,
    interval,
    sum_records,
)

KEY = tuple(k for k in DIMENSIONS if k != "day")
DATES = [str(d) for d in AUGUST]


def csv_file(path, rows):
    if not rows:
        raise ValueError(f"No evidence for {path}")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with atomic_path(path) as tmp, tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_evidence(root):
    aug = root / "august"
    scores = read_json(aug / "forecast_manifest.json")
    replay = read_json(aug / "execution_manifest.json")
    counts = read_json(aug / "independent_paths.json")
    if len(scores) != len(replay) or len(scores) != len(counts) or len(scores) != 62:
        raise ValueError("Missing symbol-days")
    coverage = []
    daily = []
    unresolved = []
    for i, (symbol, day) in enumerate(itertools.product(SYMBOLS, AUGUST)):
        event = read_json(event_path(root, symbol, day) / "verified.json")
        manifest = partition(root, symbol, day) / "manifest.json"
        meta = read_json(manifest)
        dest = day_path(root, symbol, day)
        rec = read_json(dest / "receipt.json")
        if (
            event["manifest"] != sha256(manifest)
            or rec != replay[i]
            or rec["identity"] != replay_identity(root, symbol, day)
        ):
            raise ValueError("Input chain changed")
        if scores[i] != read_json(aug / "forecasts" / symbol / f"{day}.json"):
            raise ValueError("Forecast metadata does not match")
        if any(sha256(dest / name) != v for name, v in rec["outputs"].items()):
            raise ValueError("Tampered execution outputs")
        key = {"symbol": symbol, "day": str(day)}
        table = pq.ParquetFile(dest / "daily.parquet").read().to_pylist()
        cases = counts[f"{symbol}/{day}"]
        verified = 0
        for r in table:
            if any(r[k] != v for k, v in key.items()):
                raise ValueError("Scenario index mismatch")
            if (r["direction"], r["delay"], r["amount"]) == (
                "symmetric",
                200,
                10000,
            ) and r["rule"] != "reversal":
                if cases[f"{r['rule']}-{r['h']}s"] != [r["attempts"], r["filled"]]:
                    raise ValueError("Independent reconciliation failed")
                verified += 1
        if verified != 8 or len(table) + len(rec["unresolved"]) != 280:
            raise ValueError("Missing scenarios")
        daily.extend(table)
        unresolved.extend({**key, **r} for r in rec["unresolved"])
        b = meta["book"]
        coverage.append(
            {
                **key,
                "books": event["book_count"],
                "trades": event["trade_count"],
                "valid_seconds": event["valid_seconds"],
                "interruptions": len(event["breaks_ms"]),
                "stale_ms": b["stale_ms"],
                "crossed": b["crossed"],
                "id_breaks": b["update_id_breaks"],
                "archive_bytes": sum(v["bytes"] for v in meta["inputs"].values()),
                "decisions": scores[i]["rows"],
                "verified_attempts": sum(v[0] for v in cases.values()),
                "verified_fills": sum(v[1] for v in cases.values()),
            }
        )
    return coverage, daily, unresolved


def group_paths(daily, unresolved):
    groups = defaultdict(list)
    failures = defaultdict(list)
    for table, dest in [(daily, groups), (unresolved, failures)]:
        for r in table:
            dest[tuple(r[k] for k in KEY)].append(r)
    keys = set(groups) | set(failures)
    if len(keys) != 560:
        raise ValueError("Unexpected number of paths")
    for values in sorted(keys):
        group = groups[values]
        failed = failures[values]
        if sorted([r["day"] for r in group + failed]) != DATES:
            raise ValueError("Missing or duplicate scenario-day")
        yield dict(zip(KEY, values)), sorted(group, key=lambda r: r["day"]), failed


def fee_pairs(cfg, protocol, maker):
    fees = cfg["execution"]
    if maker:
        yield from itertools.product(
            fees["maker_fee_bps_per_side"], protocol["maker"]["exit_fee_bps"]
        )
    else:
        for cost in fees["taker_fee_bps_per_side"]:
            yield cost, cost


def execution_table(cfg, protocol, weights, daily, unresolved):
    rows, fees, anchors, draws = [], [], [], {}
    for key, group, failures in group_paths(daily, unresolved):
        maker = key["style"] == "maker"
        combos = list(fee_pairs(cfg, protocol, maker))
        if failures:
            unavailable = {**key, "status": "unresolved", "failed_days": len(failures)}
            rows.append(unavailable)
            fees.extend(
                {**unavailable, "entry_fee_bps": x, "exit_fee_bps": y}
                for x, y in combos
            )
            continue
        a = protocol["anchor"]
        f = a["taker_fee_bps"]
        entry = a["maker_fee_bps"] if maker else f
        aggregates = sum_records(group)
        for left, right in combos:
            fees.append(
                {
                    **key,
                    "status": "ok",
                    "filled": aggregates["filled"],
                    **fee_case(aggregates, left, right),
                }
            )
        stats, dist = at_cost(group, entry, f, weights)
        rows.append({**key, "status": "ok", **stats})
        if anchor(key, protocol):
            draws[(key["symbol"], key["h"], key["rule"])] = dist
            for r in group:
                by_day = {
                    k: r[k]
                    for k in (
                        "day",
                        "triggers",
                        "attempts",
                        "accepted",
                        "filled",
                        "gap_exit",
                        "depth_exit",
                        "overnight",
                    )
                }
                anchors.append(
                    {
                        **key,
                        **by_day,
                        "gross_sum_bps": r["gross_bps"],
                        "exit_ratio_sum": r["exit_ratio"],
                        **fee_case(r, entry, f),
                    }
                )
    if len(rows) != 560 or len(fees) != 5120 or len(anchors) != 496:
        raise ValueError("Missing anchor or fee sensitivity cases")
    return rows, fees, anchors, draws


def paired(results, draws):
    """Aligned ETH minus BTC, descriptive in a common market regime."""
    comparisons = []
    for h in (1, 60):
        for label in ("forecast", "fixed", "quote", "quote_or_non_rpi", "quote_or_all"):
            a, b = [(s, h, label) for s in SYMBOLS]
            for k in draws[a]:
                stats = [results[idx] for idx in (a, b)]
                name = "mean_daily_ic" if k == "ic" else k
                delta = stats[1][name] - stats[0][name]
                bounds = interval(draws[b][k] - draws[a][k])
                comparisons.append(
                    {
                        "rule": label,
                        "h": h,
                        "metric": name,
                        "eth_minus_btc": delta,
                        "difference_lo": bounds[0],
                        "difference_hi": bounds[1],
                    }
                )
    return comparisons


def analyze(root):
    cfg, protocol, freeze, *_ = locked_inputs(root)
    weights = day_blocks(len(AUGUST), protocol)
    coverage, daily, unresolved = read_evidence(root)
    daily, unresolved, settlements = resolve(root, daily, unresolved)
    print("All event, forecast and execution receipts reconciled", flush=True)
    rows, fees, anchors, draws = execution_table(
        cfg, protocol, weights, daily, unresolved
    )
    estimated = {
        (r["symbol"], r["h"], r["rule"]): r for r in rows if anchor(r, protocol)
    }
    forecasts = []
    regimes = []
    episodes = []
    folder = root / "august"
    for symbol in SYMBOLS:
        data = stack(
            [folder / "forecasts" / symbol / f"{day}.parquet" for day in AUGUST]
        )
        for role in protocol["roles"]:
            stat, dist = forecast_stats(
                data, symbol, freeze[role], cfg["development"]["daily_hac_lag"], weights
            )
            forecasts.append(stat)
            key = symbol, stat["h"], "forecast"
            draws[key] = dist
            estimated[key] = stat["base"]
            if [d["day"] for d in stat["daily"]] != DATES:
                raise ValueError("Incorrect forecast index")
            if stat["n_trigger"] != estimated[(symbol, stat["h"], "fixed")]["triggers"]:
                raise ValueError("Execution and signal counts differ")
        o = order_panel(root, symbol, "taker", "fixed", 1)
        f = protocol["anchor"]["taker_fee_bps"]
        regimes.extend({"symbol": symbol, **r} for r in slices(o, f))
        episodes.extend(contexts(root, symbol, o, f))
        print(symbol, "primary and reference diagnostics complete", flush=True)
    differences = paired(estimated, draws)
    summary = {
        "freeze_sha256": PIN,
        "protocol_sha256": PROTOCOL_SHA,
        "resampling": protocol["resampling"],
        "anchor": protocol["anchor"],
        "forecasts": forecasts,
        "coverage": coverage,
        "anchors": [r for r in rows if anchor(r, protocol)],
        "terciles": regimes,
        "episodes": episodes,
        "paired": differences,
        "unresolved": unresolved,
        "settlements": settlements,
    }
    exports = {
        "execution": rows,
        "fees": fees,
        "daily": anchors,
        "regimes": regimes,
        "worst": episodes,
        "paired": differences,
        "coverage": coverage,
        "deciles": [
            {"symbol": s["symbol"], "h": s["h"], **d}
            for s in forecasts
            for d in s["calibration"]
        ],
        "forecast-daily": [
            {"symbol": s["symbol"], "h": s["h"], **d}
            for s in forecasts
            for d in s["daily"]
        ],
    }
    if settlements:
        exports["settlements"] = settlements
    dest = folder / "verified"
    write_json(dest / "study.json", summary)
    for name, table in exports.items():
        csv_file(dest / f"{name}.csv", table)
    sources = [
        "forecast_manifest.json",
        "execution_manifest.json",
        "independent_paths.json",
    ]
    write_json(
        dest / "manifest.json",
        {
            "sources": {name: sha256(folder / name) for name in sources},
            "results": {
                name: sha256(dest / name)
                for name in ["study.json", *(k + ".csv" for k in exports)]
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    analyze(args.root)
