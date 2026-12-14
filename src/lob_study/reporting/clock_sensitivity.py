"""Post-freeze sensitivity to retrospective pre-interruption buffers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..execution.grid import day_path, verify_source
from ..execution.liquidity import Book
from ..execution.policy import Window, decisions, net, select
from ..execution.tape import AUGUST, SYMBOLS, event_path, read_columns
from ..features.microstructure import book_features
from ..ingest.bybit_downloader import write_json
from ..ingest.pipeline import partition
from ..models.holdout import locked_inputs, read_json
from .august import csv_file
from .outcomes import day_blocks, interval


def current_only(book, features, names, models, freeze):
    """Decide on all fully warmed-up points within the same known UTC schedule."""
    columns = book_features(book, features)
    idx = np.arange(4, len(book["ts"]) - 300, 5)
    usable = book["valid"][idx].copy()
    for k in names:
        usable &= np.isfinite(columns[k][idx])
    idx = idx[usable]
    x = np.asarray(np.column_stack([columns[k][idx] for k in names]), dtype=np.float32)
    result = {
        "ts": book["ts"][idx],
        "vol": columns["rv_1800s_bps"][idx],
        "spread": columns["spread_bps"][idx],
        "mid": (book["bid_px_1"][idx] + book["ask_px_1"][idx]) * 0.5,
    }
    for h, key in ((1, "primary"), (60, "reference")):
        pred = models[h].predict(x, num_threads=2) * np.maximum(result["vol"], 1.0)
        result[f"p{h}"] = pred
        result[f"trigger{h}"] = np.abs(pred) > freeze[key]["abs_signal_threshold_bps"]
    return result


def outcomes(path):
    m = path["filled"]
    realized = net(path["gross_bps"][m], path["exit_ratio"][m], 2, 2)
    return {
        "attempts": len(m),
        "filled": int(m.sum()),
        "net_sum": float(realized.sum()),
        "stale_rejections": int((~path["fresh"]).sum()),
        "gap_exits": int(path["gap_exit"].sum()),
        "depth_exits": int(path["depth_exit"].sum()),
    }


def compare(root, symbol, day, reference, locked, models):
    cfg, _, freeze, names, _ = locked
    verify_source(root, symbol, day)
    f = read_columns(root / "august" / "forecasts" / symbol / f"{day}.parquet")
    book = read_columns(partition(root, symbol, day) / "book.parquet")
    inclusive = current_only(book, cfg["features"], names, models, freeze)
    known = np.isin(inclusive["ts"], f["ts"])
    for k, values in inclusive.items():
        np.testing.assert_array_equal(values[known], f[k])
    np.testing.assert_array_equal(
        inclusive["ts"][~known], [e["ts"] for e in reference["excluded"]]
    )
    tape = Book(read_columns(event_path(root, symbol, day) / "quotes.parquet"))
    rows = []
    for h in (1, 60):
        frozen = read_columns(day_path(root, symbol, day) / f"taker-fixed-{h}s.parquet")
        w = Window(tape, decisions(inclusive, h), h, 200)
        orders = select(w.candidate(10000, entry=w.open_market(10000)))
        t = inclusive["ts"][~known]
        mids = tape.midpoint(t + h * 1000)
        valid = np.isfinite(mids)
        p = inclusive[f"p{h}"][~known][valid]
        y = 1e4 * np.log(mids[valid] / inclusive["mid"][~known][valid])
        old = frozen["ts"][frozen["filled"]]
        alternative = orders["ts"][orders["filled"]]
        rows.append(
            {
                "symbol": symbol,
                "day": str(day),
                "h": h,
                "restored": len(t),
                "scorable": int(valid.sum()),
                "triggered": int(inclusive[f"trigger{h}"][~known].sum()),
                "extra_sse": float(np.sum((y - p) ** 2)),
                "extra_zero_sse": float(np.sum(y * y)),
                "old": outcomes(frozen),
                "causal": outcomes(orders),
                "new_trades": len(np.setdiff1d(alternative, old)),
                "removed_trades": len(np.setdiff1d(old, alternative)),
            }
        )
    return rows


def summarize(root, symbol, h, affected, study, weights):
    (stat,) = [s for s in study["forecasts"] if s["symbol"] == symbol and s["h"] == h]
    rows = {r["day"]: r for r in affected if r["symbol"] == symbol and r["h"] == h}

    def total(k):
        return sum(r[k] for r in rows.values())

    base = []
    causal = []
    for day in AUGUST:
        key = str(day)
        if key in rows:
            base.append(rows[key]["old"])
            causal.append(rows[key]["causal"])
        else:
            orig = outcomes(
                read_columns(day_path(root, symbol, day) / f"taker-fixed-{h}s.parquet")
            )
            base.append(orig)
            causal.append(orig)

    def pnl(items):
        x = np.array([r["net_sum"] for r in items])
        n = np.array([r["filled"] for r in items])
        return float(x.sum() / n.sum()), (weights @ x) / (weights @ n)

    old, old_dist = pnl(base)
    new, new_dist = pnl(causal)
    (anchor,) = [
        r
        for r in study["anchors"]
        if r["symbol"] == symbol and r["h"] == h and r["rule"] == "fixed"
    ]
    np.testing.assert_allclose(old, anchor["net_bps"], atol=1e-10)
    sse = sum(d["sse"] for d in stat["daily"])
    benchmark = sum(d["zero_sse"] for d in stat["daily"])
    return {
        "symbol": symbol,
        "h": h,
        "restored": total("restored"),
        "extra_targets": total("scorable"),
        "unavailable_targets": total("restored") - total("scorable"),
        "extra_triggers": total("triggered"),
        "new_trades": total("new_trades"),
        "removed_trades": total("removed_trades"),
        "stale_rejections": sum(r["stale_rejections"] for r in causal),
        "gap_exits": sum(r["gap_exits"] for r in causal),
        "base_net_bps": old,
        "causal_net_bps": new,
        "net_change_bps": new - old,
        "net_change_ci": interval(new_dist - old_dist),
        "base_r2": stat["base"]["r2"],
        "causal_scorable_r2": 1
        - (sse + total("extra_sse")) / (benchmark + total("extra_zero_sse")),
    }


def run(root):
    import lightgbm as lgb

    locked = locked_inputs(root)
    models = {h: lgb.Booster(model_file=str(path)) for h, path in locked[-1].items()}
    refs = read_json(root / "august" / "independent_features.json")
    if [(r["symbol"], r["day"]) for r in refs] != [
        (s, str(day)) for s in SYMBOLS for day in AUGUST
    ]:
        raise ValueError("Incomplete clock audit")
    study = read_json(root / "august" / "verified" / "study.json")
    affected = []
    for ref in refs:
        if ref["causal_extra"] == 0:
            continue
        symbol, day = ref["symbol"], ref["day"]
        affected.extend(compare(root, symbol, day, ref, locked, models))
        print(symbol, day, ref["causal_extra"], "restored decisions", flush=True)
    weights = day_blocks(len(AUGUST), locked[1])
    summary = [
        summarize(root, s, h, affected, study, weights)
        for s in SYMBOLS
        for h in (1, 60)
    ]
    write_json(
        root / "august" / "clock" / "study.json", {"summary": summary, "days": affected}
    )
    csv_file(root / "august" / "clock" / "comparison.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    run(args.root)
