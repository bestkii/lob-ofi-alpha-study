"""Public trade-through volumes and partial-size passive execution sensitivity."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..execution.grid import day_path, inputs, verify_source
from ..execution.policy import Window, decisions, net, reservations
from ..execution.tape import AUGUST, SYMBOLS, read_columns
from ..ingest.bybit_downloader import sha256, write_json
from ..models.holdout import read_json
from ..models.secondary import STUDY_SHA, study_lock
from ..reporting.august import csv_file
from ..reporting.outcomes import day_blocks, interval

AMOUNT = 10_000
RULES = ("quote", "quote_or_non_rpi", "quote_or_all")
VOLUMES = ("non_rpi", "all", "trim25", "trim100")


def volume(prints, post, until, side, price):
    """Opposite aggressor strictly beyond our price in the open-left window."""
    ts = prints["timestamp"]
    qty = prints["size"]
    if (np.diff(ts) < 0).any() or not np.all(np.isfinite(qty) & (qty > 0)):
        raise ValueError("Malformed public prints")
    if np.any(until <= post) or not np.all(np.isin(side, (-1, 1))):
        raise ValueError("Invalid order")
    begin, end = np.searchsorted(ts, [post, until], side="right")
    result = {k: np.zeros(len(post)) for k in VOLUMES}
    for i in np.flatnonzero((end > begin) & np.isfinite(price)):
        part = slice(begin[i], end[i])
        hit = (prints["buy"][part] == (side[i] < 0)) & (
            (prints["price"][part] - price[i]) * side[i] < 0
        )
        if not hit.any():
            continue
        q = qty[part]
        result["all"][i] = q[hit].sum()
        hit &= ~prints["rpi"][part]
        result["non_rpi"][i] = q[hit].sum()
        t = ts[part][hit]
        values = q[hit]
        for trim in (25, 100):
            interior = (t > post[i] + trim) & (t <= until[i] - trim)
            result[f"trim{trim}"][i] = values[interior].sum()
    return result


def support(window, quote, volumes, order, rule):
    """Score evidence for the original selected orders without changing reservations."""
    ix = np.searchsorted(window.signals["ts"], order["ts"])
    np.testing.assert_array_equal(window.signals["ts"][ix], order["ts"])
    np.testing.assert_array_equal(window.side[ix], order["side"])
    np.testing.assert_array_equal(window.post[ix], order["post_ms"])
    np.testing.assert_array_equal(window.fresh[ix], order["accepted"])
    accepted = order["accepted"]
    by_quote = quote[ix] & accepted
    filled = order["filled"]
    ordinary = (volumes["non_rpi"][ix] > 0) & accepted
    including = (volumes["all"][ix] > 0) & accepted
    expected = {
        "quote": by_quote,
        "quote_or_non_rpi": by_quote | ordinary,
        "quote_or_all": by_quote | including,
    }
    np.testing.assert_array_equal(filled, expected[rule])
    amount = order["entry_price"][filled] * order["base"][filled]
    np.testing.assert_allclose(amount, AMOUNT, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(
        order["entry_price"][filled], window.resting[ix][filled]
    )
    selected = ix[filled]

    def fractions(k):
        return np.minimum(volumes[k][selected] / order["base"][filled], 1.0)

    share = fractions("non_rpi")
    share_all = fractions("all")
    full = share >= 1 - 1e-12
    neither = share == 0
    partial = ~neither & ~full
    gross = order["gross_bps"][filled]
    return {
        "attempts": len(ix),
        "fills": int(filled.sum()),
        "quote_only": int((by_quote & ~ordinary & filled).sum()),
        "both": int((by_quote & ordinary & filled).sum()),
        "prints_only": int((~by_quote & ordinary & filled).sum()),
        "rpi_only": int((~by_quote & ~ordinary & including & filled).sum()),
        "none": int(neither.sum()),
        "partial": int(partial.sum()),
        "full": int(full.sum()),
        "full_all": int((share_all >= 1 - 1e-12).sum()),
        "total_share": float(share.sum()),
        "none_gross": float(gross[neither].sum()),
        "partial_gross": float(gross[partial].sum()),
        "full_gross": float(gross[full].sum()),
        "trim25_full": int((fractions("trim25") >= 1 - 1e-12).sum()),
        "trim100_full": int((fractions("trim100") >= 1 - 1e-12).sum()),
    }


def partial_path(window, through):
    """Cap size by observed through-volume and keep each reservation until expiry or exit."""
    if not np.all(np.isfinite(through) & (through >= 0)):
        raise ValueError("Invalid volume")
    fresh = window.fresh
    price = np.where(fresh, window.resting, 1.0)
    desired = AMOUNT / price
    entered = fresh & (through > 0)
    fraction = np.where(entered, np.minimum(through / desired, 1.0), 0.0)
    base = np.where(entered, np.minimum(through, desired), desired)
    close, _, exit_price, gap, shallow = window.book.close_position(
        -window.side, window.fixed, base, entered
    )
    release = np.where(entered, close, np.where(fresh, window.expiry, window.post))
    ts = window.signals["ts"]
    chosen = reservations(ts, window.side, release)
    filled = chosen & entered
    if np.any(release[chosen] // 86400000 != ts[chosen] // 86400000):
        raise ValueError("Partial-size path crosses midnight")
    if np.any(close[filled] < window.fixed[filled]):
        raise ValueError("Premature close")
    turnover = exit_price[filled] / price[filled]
    trade = window.side[filled] * 1e4 * (turnover - 1)
    weights = fraction[filled]
    result = net(trade, turnover, 0, 2)
    return {
        "attempts": int(chosen.sum()),
        "accepted": int((chosen & fresh).sum()),
        "fills": int(filled.sum()),
        "full": int((weights >= 1 - 1e-12).sum()),
        "deferred": int(((gap | shallow) & filled).sum()),
        "size": float(weights.sum()),
        "gross": float(weights @ trade),
        "net": float(weights @ result),
        "long_size": float(weights[window.side[filled] > 0].sum()),
        "short_size": float(weights[window.side[filled] < 0].sum()),
    }


def compute(job):
    root, symbol, day = job
    verify_source(root, symbol, day)
    dest = day_path(root, symbol, day)
    check = read_json(dest / "receipt.json")["outputs"]
    book, prints, forecasts = inputs(root, symbol, day)
    support_rows, partial_rows = [], []
    for h in (1, 60):
        w = Window(book, decisions(forecasts, h), h, 200)
        qty = volume(prints, w.post, w.expiry, w.side, w.resting)
        quote = w.passive(prints)["quote"] <= w.expiry
        meta = {"symbol": symbol, "day": str(day), "h": h}
        for rule in RULES:
            path = dest / f"maker-{rule}-{h}s.parquet"
            if sha256(path) != check[path.name]:
                raise ValueError("Reference orders changed")
            control = support(w, quote, qty, read_columns(path), rule)
            support_rows.append({**meta, "rule": rule, **control})
        for kind in VOLUMES:
            partial_rows.append({**meta, "volume": kind, **partial_path(w, qty[kind])})
    return support_rows, partial_rows


def ratio(row, key, values, numerator, denominator, weights):
    a = np.array([r[numerator] for r in values])
    b = np.array([r[denominator] for r in values])
    total = b.sum()
    row[key] = float(a.sum() / total) if total else None
    if weights is not None:
        den = weights @ b
        draw = (weights @ a) / den if np.all(den > 0) else []
        row[key + "_lo"], row[key + "_hi"] = interval(draw)


def aggregate(rows, weights, evidence):
    result = []
    for symbol in SYMBOLS:
        for h in (1, 60):
            for name in RULES if evidence else VOLUMES:
                key = {
                    "symbol": symbol,
                    "h": h,
                    ("rule" if evidence else "volume"): name,
                }
                values = [r for r in rows if all(r[k] == v for k, v in key.items())]
                if [r["day"] for r in values] != [str(d) for d in AUGUST]:
                    raise ValueError("Unexpected dates")
                row = {
                    **key,
                    **{
                        k: sum(r[k] for r in values)
                        for k in values[0]
                        if k not in key and k != "day"
                    },
                }
                if evidence:
                    if row["none"] + row["partial"] + row["full"] != row["fills"] or (
                        row["quote_only"]
                        + row["both"]
                        + row["prints_only"]
                        + row["rpi_only"]
                        != row["fills"]
                    ):
                        raise ValueError("Fill evidence mismatch")
                    ratio(row, "full_rate", values, "full", "fills", weights)
                    ratio(row, "mean_coverage", values, "total_share", "fills", weights)
                    for k in ("none", "partial", "full"):
                        ratio(row, k + "_gross_bps", values, k + "_gross", k, None)
                else:
                    ratio(row, "fill_rate", values, "fills", "attempts", weights)
                    ratio(row, "mean_fraction", values, "size", "attempts", weights)
                    ratio(row, "gross_bps", values, "gross", "size", weights)
                    ratio(row, "net_bps", values, "net", "size", weights)
                    ratio(row, "per_attempt_bps", values, "net", "attempts", weights)
                result.append(row)
    return result


def run(root, jobs):
    _, protocol, *_ = study_lock(root)
    weights = day_blocks(len(AUGUST), protocol)
    work = [(root, s, d) for s in SYMBOLS for d in AUGUST]
    evidence, partial = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for job, (a, b) in zip(work, pool.map(compute, work), strict=True):
            evidence.extend(a)
            partial.extend(b)
            print(*job[1:3], "six maker paths matched", flush=True)
    out = root / "diagnostics" / "passive"
    write_json(
        out / "sufficient.json",
        {"study": STUDY_SHA, "support": evidence, "partial": partial},
    )
    csv_file(out / "support.csv", aggregate(evidence, weights, True))
    csv_file(out / "partial.csv", aggregate(partial, weights, False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.jobs)
