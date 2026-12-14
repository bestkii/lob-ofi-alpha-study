"""Export July diagnostics. The model choice is read from the frozen score file."""

import argparse
import csv
import json
from pathlib import Path

from ..ingest.bybit_downloader import atomic_path, sha256, write_json

FIELDS = (
    "model",
    "mode",
    "proxy",
    "horizon",
    "n",
    "r2",
    "mean_daily_ic",
    "ic_ir",
    "ic_nw_t",
    "gain_nw_t",
    "gain_nw_lag",
    "ic_positive_days",
    "r2_positive_days",
    "nonoverlap_n",
    "nonoverlap_r2",
    "nonoverlap_mean_daily_ic",
    "vs_static_ridge0_nw_t",
    "abs_cut_bps",
    "extreme_signed_mid_bps",
    "extreme_half_spread_bps",
)


def compact_row(item):
    result = {
        **item,
        **item["base"],
        **{f"nonoverlap_{k}": v for k, v in item["nonoverlap"].items()},
    }
    return {k: result[k] for k in FIELDS}


def export(run, output, template):
    source = json.loads((run / "validation.json").read_text(encoding="utf8"))
    panel = source["panel"]
    rows = [{k: v for k, v in row.items() if k != "daily"} for row in source["scores"]]
    if (
        len(rows) != 96
        or len(panel) != 61
        or len({(r["model"], r["mode"], r["horizon"]) for r in rows}) != 96
    ):
        raise ValueError("Incomplete validation run")
    primary = source["freeze"]["primary"]
    if not primary:
        raise ValueError("No model passed development selection")
    attribution = json.loads((run / "attribution.json").read_text(encoding="utf8"))
    if (
        attribution["freeze_sha256"] != sha256(run / "freeze.yaml")
        or primary["model"] != "gb_book"
        or primary["horizon_seconds"] != 1
    ):
        raise ValueError("Dashboard requires matching one-second attribution evidence")
    source["attribution"] = attribution
    summary = {
        "scores": rows,
        "primary": primary,
        "profile": source["fixed_profile"],
        "attribution": [r["metrics"]["r2"] for r in attribution["tests"]],
        "run": run.name,
        "train": sum(p["kept"] for p in panel[:30]),
        "valid": sum(p["kept"] for p in panel[30:]),
    }
    payload = json.dumps(summary, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    layout = template.read_text(encoding="utf8")
    if layout.count("/*SCORES*/") != 1:
        raise ValueError("Expected one validation placeholder")
    with atomic_path(output / "BTC-week2.html") as tmp:
        tmp.write_text(layout.replace("/*SCORES*/", payload), encoding="utf8")
    with (
        atomic_path(output / "BTC-models.csv") as tmp,
        tmp.open("w", encoding="utf-8-sig", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(compact_row(r) for r in rows)
    with atomic_path(output / "BTC-freeze.yaml") as tmp:
        tmp.write_bytes((run / "freeze.yaml").read_bytes())
    write_json(output / "BTC-validation.json", source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--template", type=Path, default=Path("report/validation.zh.html")
    )
    args = parser.parse_args()
    export(args.run, args.output, args.template)
