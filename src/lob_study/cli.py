"""Offline-first audit commands for the LOB study."""

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from zipfile import BadZipFile

import yaml

from .features.causality import verify_training_day
from .ingest.bybit_downloader import write_json
from .ingest.pipeline import build_day
from .reporting.audit import write_report
from .reporting.development import audit, save_audit


def build_parser():
    parser = argparse.ArgumentParser(prog="lob-study")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=Path("configs/study_v2.yaml"))
    common.add_argument("--root", type=Path, default=Path("data"))
    data = commands.add_parser(
        "build-data", parents=[common], help="Verify or build local spot partitions."
    )
    choice = data.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--sample", action="store_true", help="Use the fixed five symbol-days."
    )
    choice.add_argument(
        "--btc-development",
        action="store_true",
        help="All BTC training and validation days, June and July 2025 only.",
    )
    choice.add_argument(
        "--date", type=date.fromisoformat, help="One UTC day, YYYY-MM-DD."
    )
    data.add_argument(
        "--symbol", choices=["BTCUSDT", "ETHUSDT"], help="Required with --date."
    )
    data.add_argument(
        "--download",
        action="store_true",
        help="Allow fetching missing public archives.",
    )
    commands.add_parser(
        "verify-causality",
        parents=[common],
        help="Replay the BTC training-day perturbation offline.",
    )
    rep = commands.add_parser(
        "build-report", parents=[common], help="Write the offline sample audit."
    )
    rep.add_argument("--output", type=Path, default=Path("report/sample-audit.md"))
    commands.add_parser(
        "audit-development",
        parents=[common],
        help="Reconcile all 61 BTC partitions with the offline reference replay.",
    ).set_defaults(btc_development=True)
    train = commands.add_parser(
        "train-eval", parents=[common], help="June and July BTC model comparison."
    )
    train.add_argument(
        "--btc-development",
        action="store_true",
        help="Required to start the fixed study.",
    )
    train.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    return parser


def select_days(args, cfg):
    if getattr(args, "btc_development", False):
        if getattr(args, "symbol", None):
            raise ValueError("--symbol only applies to --date")
        # Fail closed on configuration drift. Separate dry work from the holdout.
        if cfg["splits"]["btc_train"] != ["2025-06-01", "2025-06-30"] or cfg["splits"][
            "btc_val"
        ] != ["2025-07-01", "2025-07-31"]:
            raise ValueError("Expected the June and July 2025 BTC development splits")
        return [("BTCUSDT", date(2025, 6, 1) + timedelta(days=i)) for i in range(61)]
    if args.command == "build-report" or args.sample:
        if getattr(args, "symbol", None):
            raise ValueError("--symbol only applies to --date")
        return [
            (s, date.fromisoformat(d))
            for s, days in cfg["data"]["audit_sample"].items()
            for d in days
        ]
    if not args.symbol:
        raise ValueError("--date requires --symbol")
    keys = (
        ["btc_train", "btc_val", "btc_test"]
        if args.symbol == "BTCUSDT"
        else ["eth_oos_test"]
    )
    if not any(
        cfg["splits"][k][0] <= str(args.date) <= cfg["splits"][k][1] for k in keys
    ):
        raise ValueError("Day outside study window")
    return [(args.symbol, args.date)]


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if args.command == "train-eval":
            if not args.btc_development:
                raise ValueError("Use --btc-development to run the June/July protocol")
            from .models.experiment import fit
            from .models.score import score

            run, folder = fit(args.root, cfg, args.workers)
            result = score(run, folder, cfg)
            print("Validation record", run / "validation.json")
            return int(result["freeze"]["primary"] is None)
        gate = args.root / "audit" / "causality.json"
        if args.command == "verify-causality":
            result = verify_training_day(args.root, cfg)
            write_json(gate, result)
            print(f"Byte-exact training prefixes verified. Evidence in {gate}")
            return 0
        records = []
        days = select_days(args, cfg)
        if args.command == "audit-development":
            result = audit(args.root, cfg, days)
            save_audit(args.root, result)
            summary = result["summary"]
            print(
                f"Verified {summary['days']} BTC partitions. Review days {summary['flagged_days']}."
            )
            return int(bool(summary["flagged_days"]))
        for index, (symbol, day) in enumerate(days, 1):
            if getattr(args, "download", False) and index > 1 and index % 2 == 1:
                time.sleep(7)
            print(f"[{index}/{len(days)}] {symbol} {day} checking", flush=True)
            rec = build_day(
                args.root,
                cfg["data"],
                symbol,
                day,
                offline=not getattr(args, "download", False),
            )
            records.append(rec)
            print(
                f"{symbol} {day} | book {rec['book']['events']:,} | trades {rec['trades']['events']:,} | review {rec['review'] or 'none'}",
                flush=True,
            )
        if args.command == "build-report":
            if args.output.suffix.lower() != ".md":
                raise ValueError("Expected a Markdown output path")
            write_report(args.output, records, cfg, gate)
            print(f"Wrote {args.output}")
        return int(any(rec["review"] for rec in records))
    except (ValueError, KeyError, OSError, BadZipFile, EOFError, yaml.YAMLError) as exc:
        print(f"Audit stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
