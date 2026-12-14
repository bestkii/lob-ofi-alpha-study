"""Build the offline Chinese diagnostic viewer from sanitized aggregate tables."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .summary_check import check, read

TABLES = (
    "latency",
    "clock",
    "support",
    "partial",
    "tails",
    "uncertainty",
    "calibration",
    "scale",
    "stale",
    "rotations",
    "phase-scores",
    "phase-execution",
    "nested",
    "trade-clock",
    "refit",
    "size-effects",
    "size-depth",
    "fee-panels",
    "fee-blocks",
)
TEXT = (
    "symbol",
    "clock",
    "phase",
    "volume",
    "rule",
    "metric",
    "method",
    "group",
    "mode",
    "most_influential",
    "model",
    "sample",
    "kind",
    "period",
    "status",
    "style",
)
OMIT = (
    "none_gross",
    "partial_gross",
    "full_gross",
    "total_share",
    "net",
    "gross",
    "long_size",
    "short_size",
    "size",
)
FORBID = {
    "ts",
    "price",
    "quantity",
    "entry_price",
    "exit_price",
    "fill_ms",
    "base",
    "order_id",
    "multiplier",
    "prediction",
}


def sanitize(rows):
    safe = []
    for r in rows:
        if FORBID.intersection(r):
            raise ValueError("Unexpected observation in aggregate view")
        item = {}
        for k, v in r.items():
            if not re.fullmatch("[a-z][a-z0-9_]*", k):
                raise ValueError("Unexpected field name")
            if isinstance(v, str) and (
                k not in TEXT or not re.fullmatch("[A-Za-z0-9_-]{1,32}", v)
            ):
                raise ValueError("Unexpected text")
            if k not in OMIT:
                item[k] = v
        safe.append(item)
    return safe


def render(template, data):
    slot = "/*DATASET*/"
    if template.count(slot) != 1 or set(data) != set(TABLES):
        raise ValueError("Incomplete view")
    values = {k: sanitize(v) for k, v in data.items()}
    text = json.dumps(
        values, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return template.replace(slot, text.replace("<", "\\u003c"))


def build(root, layout):
    check(root)
    return render(
        layout.read_text(encoding="utf8"), {name: read(root, name) for name in TABLES}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("report/results"))
    parser.add_argument(
        "--layout", type=Path, default=Path("report/diagnostics.zh.html")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("report/results/diagnostics.html")
    )
    args = parser.parse_args()
    html = build(args.root, args.layout)
    args.output.write_text(html, encoding="utf8", newline="\n")
    print("Wrote", args.output, len(html.encode("utf8")), "bytes")
