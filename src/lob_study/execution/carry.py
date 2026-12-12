"""Finish a blocked exit across a UTC boundary, reserving the next day's clock."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

import numpy as np

from ..ingest.pipeline import midnight
from .grid import DIMENSIONS, join_quotes, totals
from .liquidity import Book
from .policy import Window, decisions, select
from .tape import AUGUST, event_path, read_columns


def concat(panels):
    return {k: np.concatenate([p[k] for p in panels]) for k in panels[0]}


def split_orders(orders, trigger_ts, boundary):
    """Attribute a trade to its decision day. Preserve the reservation through closure."""
    before = orders["ts"] < boundary
    if np.any(orders["ts"][1:] < orders["release_ms"][:-1]):
        raise ValueError("Overlapping overnight positions")
    first = int(np.count_nonzero(trigger_ts < boundary))
    output = []
    for mask, count in [(before, first), (~before, len(trigger_ts) - first)]:
        part = {k: v[mask] for k, v in orders.items()}
        output.append(totals(part, count))
    return output


def confirm_exit(book, order, index, boundary):
    """Check every tied last update from the prior look-ahead limit to the actual exit."""
    base = order["base"][index]
    direction = -order["side"][index]
    end = order["exit_ms"][index]
    i = np.searchsorted(book.ts, boundary, side="right")
    j = np.searchsorted(book.ts, end, side="right") - 1
    if j < i or book.ts[j] != end:
        raise ValueError("No liquidation beyond decision boundary")
    qty = book.sizes[direction]
    if not book.valid[j] or sum(qty[j]) < base * (1 - 1e-13):
        raise ValueError("Insufficient observed depth")
    for k in range(i, j):
        if (
            book.valid[k]
            and book.ts[k + 1] > book.ts[k]
            and sum(qty[k]) >= base * (1 - 1e-13)
        ):
            raise ValueError("Missed earlier close")
    cash = 0.0
    remaining = base
    for px, size in zip(book.prices[direction][j], qty[j]):
        cash += px * min(size, remaining)
        remaining = max(0.0, remaining - size)
    np.testing.assert_allclose(cash / base, order["exit_price"][index], rtol=1e-12)


def extend(root, symbol, day, blocked):
    days = [day, day + timedelta(days=1)]
    if days[-1] > AUGUST[-1]:
        raise ValueError("No following session in sample")
    folders = [event_path(root, symbol, d) for d in days]
    quotes = concat([read_columns(p / "quotes.parquet") for p in folders])
    following = days[-1] + timedelta(days=1)
    if following <= AUGUST[-1]:
        clock = read_columns(
            root / "august" / "forecasts" / symbol / f"{following}.parquet", ["ts"]
        )["ts"]
        prefix = read_columns(event_path(root, symbol, following) / "quotes.parquet")
        quotes = join_quotes(quotes, prefix, clock[0])
        del prefix
    book = Book(quotes)
    del quotes
    prints = concat([read_columns(p / "prints.parquet") for p in folders])
    panel = concat(
        [
            read_columns(root / "august" / "forecasts" / symbol / f"{d}.parquet")
            for d in days
        ]
    )
    boundary = midnight(days[1])
    limit = panel["ts"][np.searchsorted(panel["ts"], boundary)]
    grouped = defaultdict(list)
    for failure in blocked:
        grouped[(failure["h"], failure["delay"], failure["amount"])].append(failure)
    result = []
    for (h, delay, amount), items in grouped.items():
        d = decisions(panel, h)
        w = Window(book, d, h, delay)
        fills = w.passive(prints) if any(r["style"] == "maker" for r in items) else {}
        entry = w.open_market(amount)
        for r in items:
            rule = r["rule"]
            long = r["direction"] == "long_only"
            if r["style"] == "maker":
                candidate = w.candidate(amount, first=fills[rule])
            else:
                candidate = w.candidate(amount, entry=entry, reverse=rule == "reversal")
            o = select(candidate, long)
            (idx,) = np.flatnonzero(o["ts"] == r["ts"])
            for field in ("side", "fill_ms", "scheduled_ms", "base", "entry_price"):
                if o[field][idx] != r[field]:
                    raise ValueError("Changed entry on joined replay")
            confirm_exit(book, o, idx, limit)
            trigger = d["ts"][d["side"] > 0] if long else d["ts"]
            parts = split_orders(o, trigger, boundary)
            keys = {k: r[k] for k in DIMENSIONS if k != "day"}
            replaced = [
                {**keys, "day": str(dt), **stats} for dt, stats in zip(days, parts)
            ]
            fact = {
                **r,
                "exit_ms": int(o["exit_ms"][idx]),
                "wait_ms": int(o["wait_ms"][idx]),
                "skipped_next_day": int(
                    ((trigger >= boundary) & (trigger < o["exit_ms"][idx])).sum()
                ),
                "close_price": float(o["exit_price"][idx]),
                "gross_bps": float(o["gross_bps"][idx]),
            }
            result.append((replaced, fact))
    return result


def resolve(root, daily, unresolved):
    """Keep month-end positions unpriced. No September tapes enter this study."""
    groups = defaultdict(list)
    open_at_end = []
    for item in unresolved:
        d = date.fromisoformat(item["day"])
        if d == AUGUST[-1]:
            open_at_end.append(item)
        else:
            groups[(item["symbol"], d)].append(item)

    def index(row):
        return tuple(row[k] for k in DIMENSIONS)

    records = {index(r): r for r in daily}
    if len(records) != len(daily):
        raise ValueError("Duplicate scenario key")
    audit = []
    for (symbol, day), items in groups.items():
        for rows, fact in extend(root, symbol, day, items):
            first, second = map(index, rows)
            if first in records or second not in records:
                raise ValueError("Need a longer continuous settlement window")
            records[first], records[second] = rows
            audit.append(fact)
    return list(records.values()), open_at_end, audit
