"""Render the fixed sample without loading any held-out features or returns."""

import json

from ..features.causality import PROBE
from ..ingest.bybit_downloader import atomic_path


def report(records, gate):
    books = [r["book"] for r in records]
    trades = [r["trades"] for r in records]
    lines = [
        "# Spot archive audit",
        "",
        (
            f"{len(records)} UTC symbol-days, {sum(b['events'] for b in books):,} in-day book events "
            f"and {sum(t['events'] for t in trades):,} trades. August is integrity-only."
        ),
        "",
        "| Symbol | Day (UTC) | Book events | Prints | Invalid seconds | Max interval (ms) | ts − cts p50 / p95 / p99 (ms) | RPI by count | RPI by volume |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in records:
        b, t = rec["book"], rec["trades"]
        latency = b["latency_ms"]
        spacing = b["spacing_ms"]
        lines.append(
            f"| {rec['symbol']} | {rec['day']} | {b['events']:,} | {t['events']:,} | "
            f"{b['invalid_seconds']} | {spacing['p100'] if spacing else 'n/a'} | "
            f"{latency['p50']} / {latency['p95']} / {latency['p99']} | "
            f"{t['rpi_share_by_count']:.3%} | {t['rpi_share_by_volume']:.3%} |"
        )
    lines += [
        "",
        "## Integrity",
        "",
        "| Symbol | Day | Leading (ms) | Outside UTC day (book) | seq jumps | u breaks | Crossed | Stale (ms) | Empty min book / prints | Matching resets / checked | Review flags |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rec in records:
        b, t = rec["book"], rec["trades"]
        lines.append(
            f"| {rec['symbol']} | {rec['day']} | {b['leading_ms']} | {b['outside_day']} | "
            f"{b['seq_jumps']:,} | {b['update_id_breaks']} | {b['crossed']} | "
            f"{b['stale_ms']} | {b['empty_minutes']} / {t['empty_minutes']} | "
            f"{b['snapshot_checks'] - b['snapshot_mismatches']} / {b['snapshot_checks']} | "
            f"{', '.join(rec['review']) or 'none'} |"
        )
    lines += [
        "",
        "- The first snapshot initializes each day. Rows before it are invalid. A matching reset compares both full sides when u and seq repeat, including in the excluded tail.",
        "- [Bybit book fields](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook) distinguish cross sequence from update ID. A jump in seq alone cannot establish lost updates. The ts − cts interval measures exchange processing, excluding network delivery.",
        "- The CSV has one timestamp. [Bybit trade messages](https://bybit-exchange.github.io/docs/v5/websocket/public/trade) distinguish publication from execution. Trade-time proxies stay separate from book features.",
        "",
        "## Training-day future perturbation",
        "",
    ]
    if gate:
        lines += [
            f"UTC cutoff {gate['day']} 11:59:59.999 on {gate['symbol']}. After the cutoff, book publication was delayed by 375 ms, engine timestamps shifted back by 10 s, bid sizes doubled and ask sizes tripled. Trade sides were flipped and quantities tripled. All prefix comparisons were byte-exact.",
            "",
            "| Data | Columns | Seconds compared | Columns changed afterwards |",
            "|---|---:|---:|---:|",
        ]
        for name, stats in gate["checks"].items():
            lines.append(
                f"| {name} | {stats['columns']} | {stats['rows_compared']:,} | {stats['changed_suffix_columns']} |"
            )
    else:
        lines.append("No matching perturbation result supplied.")
    lines += [
        "",
        "No model, execution profitability or out-of-sample evaluation is included.",
        "",
    ]
    return "\n".join(lines)


def write_report(path, records, cfg, gate_path):
    gate = None
    if gate_path.is_file():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if (
            gate.get("probe") != PROBE
            or gate["features"] != cfg["features"]
            or not any(
                all(
                    gate[k] == r[k]
                    for k in ("symbol", "day", "inputs", "outputs", "contract")
                )
                for r in records
            )
        ):
            raise ValueError(
                "Causality evidence differs from the selected data or settings"
            )
    with atomic_path(path) as tmp:
        tmp.write_text(report(records, gate), encoding="utf-8")
