"""Describe the pre-specified anchor without making further trading decisions."""

from collections import defaultdict
from datetime import UTC, date, datetime

import numpy as np

from ..execution.grid import day_path
from ..execution.policy import net
from ..execution.tape import AUGUST, event_path, read_columns
from .outcomes import divide


def stack(files):
    tables = [read_columns(p) for p in files]
    if not tables or any(d.keys() != tables[0].keys() for d in tables):
        raise ValueError("Empty or inconsistent panels")
    return {k: np.concatenate([d[k] for d in tables]) for k in tables[0]}


def order_panel(root, symbol, style, rule, h):
    return stack(
        [day_path(root, symbol, d) / f"{style}-{rule}-{h}s.parquet" for d in AUGUST]
    )


def slices(orders, fee):
    """Terciles are same-asset percentiles over primary completed orders only."""
    done = orders["filled"]
    o = {k: v[done] for k, v in orders.items()}
    pnl = net(o["gross_bps"], o["exit_ratio"], fee, fee)
    out = []
    for field in ("spread", "vol"):
        thresholds = np.quantile(o[field], [1 / 3, 2 / 3])
        bucket = np.searchsorted(thresholds, o[field], side="right")
        for group, label in enumerate(("low", "middle", "high")):
            mask = bucket == group
            n = int(mask.sum())
            out.append(
                {
                    "field": field,
                    "bucket": label,
                    "q33_bps": float(thresholds[0]),
                    "q67_bps": float(thresholds[1]),
                    "n": n,
                    "net_bps": divide(pnl[mask].sum(), n),
                    "gross_bps": divide(o["gross_bps"][mask].sum(), n),
                    "depth_change_bps": divide(
                        (o["gross_bps"][mask] - o["touch_bps"][mask]).sum(), n
                    ),
                    "latency_change_bps": divide(
                        (o["delayed_bps"][mask] - o["decision_bps"][mask]).sum(), n
                    ),
                }
            )
    return out


def utc(t):
    return datetime.fromtimestamp(int(t) / 1000, tz=UTC).isoformat(
        timespec="milliseconds"
    )


def contexts(root, symbol, orders, fee, count=5):
    done = np.flatnonzero(orders["filled"])
    net_bps = net(orders["gross_bps"], orders["exit_ratio"], fee, fee)
    ranked = done[np.argsort(net_bps[done], kind="stable")[:count]]
    by_day = defaultdict(list)
    for rank, i in enumerate(ranked, 1):
        day = date.fromisoformat(utc(orders["ts"][i])[:10])
        by_day[day].append((rank, i))
    rows = []
    for day, indices in by_day.items():
        folder = event_path(root, symbol, day)
        q = read_columns(folder / "quotes.parquet")
        p = read_columns(folder / "prints.parquet")
        for rank, i in indices:
            o = {k: v[i].item() for k, v in orders.items()}
            t = o["ts"]
            entry = o["post_ms"]
            end = o["exit_ms"]
            if utc(end)[:10] != str(day):
                raise ValueError("Load following tape for overnight episode")
            t0, k, kp, ke = (
                np.searchsorted(q["ts"], [t - 1000, t, entry, end], side="right") - 1
            )
            before, now, after = np.searchsorted(
                p["timestamp"], [t - 1000, t, end], side="right"
            )
            s = o["side"]
            bid = q["bid_qty_1"][k]
            ask = q["ask_qty_1"][k]
            mid = (q["bid_px_1"][k] + q["ask_px_1"][k]) / 2
            if mid != o["mid"]:
                raise ValueError("Decision mid does not reconcile")
            post = (q["bid_px_1"][kp] + q["ask_px_1"][kp]) / 2
            exit_mid = (q["bid_px_1"][ke] + q["ask_px_1"][ke]) / 2
            row = {
                "symbol": symbol,
                "rank": rank,
                "decision_utc": utc(t),
                "entry_utc": utc(entry),
                "exit_utc": utc(end),
                "side": "buy" if s > 0 else "sell",
                "net_bps": float(net_bps[i]),
                "signal_bps": o["signal"],
                "spread_bps": o["spread"],
                "vol_bps": o["vol"],
                "decision_mid": mid,
                "post_mid": post,
                "exit_mid": exit_mid,
                "entry_price": o["entry_price"],
                "exit_price": o["exit_price"],
                "wait_ms": o["wait_ms"],
                "signed_l1": s * (bid - ask) / (bid + ask),
                "age_ms": int(t - q["ts"][k]),
                "signed_to_entry_bps": 1e4 * s * (post / mid - 1),
                "mid_move_bps": o["actual_bps"],
                "decision_move_bps": o["decision_bps"],
                "spread_change_bps": o["touch_bps"] - o["actual_bps"],
                "depth_change_bps": o["gross_bps"] - o["touch_bps"],
                "gross_bps": o["gross_bps"],
                "updates_pre_1s": int(k - t0),
                "updates_to_exit": int(ke - k),
            }
            for key, span in (("pre", slice(before, now)), ("post", slice(now, after))):
                value = p["size"][span] * p["price"][span]
                direction = s * np.where(p["buy"][span], 1, -1)
                row[key + "_trades"] = len(value)
                row[key + "_notional_usdt"] = float(value.sum())
                row[key + "_signed_trade_share"] = divide(
                    np.dot(value, direction), value.sum()
                )
            for key, idx, direction in [
                ("enter", kp, "ask" if s > 0 else "bid"),
                ("leave", ke, "bid" if s > 0 else "ask"),
            ]:
                row[key + "_top_usdt"] = (
                    q[f"{direction}_qty_1"][idx] * q[f"{direction}_px_1"][idx]
                )
                row[key + "_ten_usdt"] = sum(
                    q[f"{direction}_qty_{j}"][idx] * q[f"{direction}_px_{j}"][idx]
                    for j in range(1, 11)
                )
            rows.append(row)
    return sorted(rows, key=lambda r: r["rank"])
