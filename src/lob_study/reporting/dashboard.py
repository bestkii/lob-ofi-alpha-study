"""Render the local audit JSON as a self-contained report and a daily CSV."""

import argparse
import csv
import json
from datetime import date, timedelta
from pathlib import Path

from ..features.causality import PROBE
from ..ingest.bybit_downloader import atomic_path
from .development import iso

HEADERS = (
    "date_utc",
    "book_events",
    "trade_count",
    "trade_volume_btc",
    "invalid_grid_seconds",
    "before_first_snapshot_seconds",
    "max_book_interval_ms",
    "stale_ms",
    "gaps_over_threshold",
    "book_latency_p50_ms",
    "book_latency_p95_ms",
    "book_latency_p99_ms",
    "rpi_count_pct",
    "rpi_volume_pct",
    "outside_day_book_events",
    "crossed_books",
    "u_breaks",
    "empty_book_minutes",
    "empty_trade_minutes",
    "boundary_match",
    "review_flags",
)


def csv_row(day):
    b, t = day["book"], day["trades"]
    return (
        day["day"],
        b["events"],
        t["events"],
        round(t["volume_base"], 8),
        b["invalid_seconds"],
        day["opening_invalid_seconds"],
        b["spacing_ms"]["p100"],
        b["stale_ms"],
        b["long_gaps"],
        b["latency_ms"]["p50"],
        b["latency_ms"]["p95"],
        b["latency_ms"]["p99"],
        round(100 * t["rpi_share_by_count"], 6),
        round(100 * t["rpi_share_by_volume"], 6),
        b["outside_day"],
        b["crossed"],
        b["update_id_breaks"],
        b["empty_minutes"],
        t["empty_minutes"],
        day["reference"]["boundary_matches"],
        "|".join(day["review"]),
    )


def render(result, gate, template):
    if (
        gate.get("probe") != PROBE
        or gate["outputs"] != result["days"][0]["outputs"]
        or gate["inputs"] != result["days"][0]["inputs"]
    ):
        raise ValueError("Run the matching training-day causality check first")
    model = {
        "summary": result["summary"],
        "checks": gate["checks"],
        "days": [
            {
                k: v
                for k, v in day.items()
                if k not in ("inputs", "outputs", "contract", "reference")
            }
            for day in result["days"]
        ],
    }
    payload = json.dumps(
        model, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    if template.count("/*AUDIT_DATA*/") != 1:
        raise ValueError("Expected one audit placeholder")
    return template.replace("/*AUDIT_DATA*/", payload)


def export(source, destination, template):
    result = json.loads((source / "btc-development.json").read_text(encoding="utf8"))
    gate = json.loads((source / "causality.json").read_text(encoding="utf8"))
    expected = [str(date(2025, 6, 1) + timedelta(days=i)) for i in range(61)]
    if (
        [row["day"] for row in result["days"]] != expected
        or any(row["symbol"] != "BTCUSDT" for row in result["days"])
        or result["summary"]["days"] != 61
    ):
        raise ValueError("Export requires the complete development period")
    html = render(result, gate, template.read_text(encoding="utf8"))
    with atomic_path(destination / "BTC-audit.html") as tmp:
        tmp.write_text(html, encoding="utf8")
    with (
        atomic_path(destination / "BTC-daily.csv") as tmp,
        tmp.open("w", encoding="utf-8-sig", newline="") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(HEADERS)
        writer.writerows(csv_row(d) for d in result["days"])
    with atomic_path(destination / "BTC-exclusions.csv") as tmp:
        tmp.write_bytes((source / "exclusions.csv").read_bytes())
    with (
        atomic_path(destination / "BTC-interruptions.csv") as tmp,
        tmp.open("w", encoding="utf-8-sig", newline="") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "last_book_utc",
                "recovery_or_end_utc",
                "interval_ms",
                "stale_ms",
                "archive_prints_strictly_inside",
                "recovery",
                "next_update_id",
            ]
        )
        for d in result["days"]:
            for e in d["interruptions"]:
                writer.writerow(
                    [
                        iso(e["last_ms"]),
                        iso(e["next_ms"]),
                        e["duration_ms"],
                        e["stale_ms"],
                        e["prints_inside"],
                        e["recovery"],
                        e["next_update_id"],
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export offline BTC data audit")
    parser.add_argument("--source", type=Path, default=Path("data/audit"))
    parser.add_argument(
        "--template", type=Path, default=Path("report/dashboard.zh.html")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output, args.template)
