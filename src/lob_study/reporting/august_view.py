"""Verify the evidence bundle and render the offline August research view."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from ..ingest.bybit_downloader import atomic_path, sha256
from ..models.holdout import read_json
from ..models.secondary import STUDY_SHA

IDENTIFIERS = ("symbol", "h", "rule", "direction", "delay", "amount")
STRINGS = {"symbol", "style", "rule", "direction", "status", "day"}
TEMPLATE_TOKEN = "/*DATASET*/"


def parse_number(v):
    if not v:
        return None
    val = float(v)
    if not math.isfinite(val):
        raise ValueError("Nonfinite diagnostic")
    return int(val) if val.is_integer() else val


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream):
            yield {k: v if k in STRINGS else parse_number(v) for k, v in r.items()}


def key(row):
    return tuple(row[k] for k in IDENTIFIERS)


def verify(grid, fees):
    lookup = {key(r): r for r in grid}
    if len(lookup) != len(grid) or len(grid) != 560 or len(fees) != 5120:
        raise ValueError("Wrong scenario grid size")
    seen = set()
    for f in fees:
        item = lookup[key(f)]
        tag = key(f) + (f["entry_fee_bps"], f["exit_fee_bps"])
        if tag in seen or item["status"] != f["status"]:
            raise ValueError("Duplicated or mismatched fee data")
        seen.add(tag)
        if item["status"] == "unresolved":
            if f["net_bps"] is not None:
                raise ValueError("Missing exit was imputed")
            continue
        if item["filled"] == 0:
            raise ValueError("Unexpected empty cell")
        calc = (
            item["gross_bps"]
            - f["entry_fee_bps"]
            - f["exit_fee_bps"] * (item["turnover_multiple"] - 1)
        )
        if not math.isclose(f["net_bps"], calc, abs_tol=1e-10):
            raise ValueError("Fee curve does not reconcile")
        if not math.isclose(
            f["per_attempt_bps"], calc * item["taken_rate"], abs_tol=1e-10
        ):
            raise ValueError("Attempt denominator mismatch")


def prepare(root):
    folder = root / "august" / "verified"
    files = read_json(folder / "manifest.json")
    if sha256(folder / "study.json") != STUDY_SHA:
        raise ValueError("Expected the locked August study")
    for base, k in [(folder, "results"), (folder.parent, "sources")]:
        if any(sha256(base / p) != digest for p, digest in files[k].items()):
            raise ValueError("Inconsistent source files")
    source = read_json(folder / "study.json")
    grid = list(rows(folder / "execution.csv"))
    verify(grid, list(rows(folder / "fees.csv")))
    names = list(grid[0])
    source["keys"] = names
    source["paths"] = [[r[k] for k in names] for r in grid]
    source["daily"] = [r for r in rows(folder / "daily.csv") if r["rule"] == "fixed"]
    source["numeric"] = read_json(root / "august" / "numeric" / "summary.json")
    source["calendar"] = read_json(root / "diagnostics" / "weekly" / "summary.json")
    source["clock"] = read_json(root / "august" / "clock" / "study.json")["summary"]
    return source


def render(layout, payload):
    if layout.count(TEMPLATE_TOKEN) != 1:
        raise ValueError("Missing or ambiguous data placeholder")
    data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    return layout.replace(TEMPLATE_TOKEN, data)


def summary_only(source):
    """Restrict the repository view to aggregates. Never serialize per-order details."""
    kept = {
        k: source[k]
        for k in (
            "forecasts",
            "anchors",
            "coverage",
            "keys",
            "paths",
            "daily",
            "numeric",
            "calendar",
            "clock",
        )
    }
    tails = []
    for symbol in ("BTCUSDT", "ETHUSDT"):
        g = [r for r in source["episodes"] if r["symbol"] == symbol]
        if len(g) != 5:
            raise ValueError("Incomplete tail sample")
        tails.append(
            {
                "symbol": symbol,
                "n": len(g),
                "adverse": sum(r["post_signed_trade_share"] < 0 for r in g),
                "min_net": min(r["net_bps"] for r in g),
                "mean_net": sum(r["net_bps"] for r in g) / len(g),
                "mean_move": sum(r["mid_move_bps"] for r in g) / len(g),
                "deferred": sum(r["wait_ms"] > 0 for r in g),
            }
        )
    return {**kept, "tails": tails}


def export(root, template, target, *, summary=False):
    source = prepare(root)
    if summary:
        source = summary_only(source)
    body = render(template.read_text(encoding="utf8"), source)
    with atomic_path(target) as tmp:
        tmp.write_text(body, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/august/view/BTC-ETH-august.html")
    )
    parser.add_argument("--template", type=Path, default=Path("report/august.zh.html"))
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    export(args.root, args.template, args.output, summary=args.summary_only)
