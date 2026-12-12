"""Check the published aggregate tables using only the Python standard library."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from pathlib import Path

ASSETS = ("BTCUSDT", "ETHUSDT")
HORIZONS = (1, 60)
DIMS = ("symbol", "h", "style", "rule", "direction", "delay", "amount")
COUNTS = {
    "execution": 560,
    "fees": 5120,
    "deciles": 40,
    "forecast-daily": 124,
    "regimes": 12,
    "paired": 44,
    "latency": 480,
    "clock": 6,
    "support": 12,
    "partial": 16,
    "uncertainty": 192,
    "calibration": 8,
    "tails": 4,
    "scale": 25,
    "stale": 16,
    "rotations": 248,
    "phase-scores": 28,
    "phase-execution": 14,
    "trade-clock": 264,
    "trade-precision": 24,
    "trade-rpi": 96,
    "refit": 282,
    "refit-pairs": 72,
    "nested": 8,
    "training-inputs": 8,
    "training-arithmetic": 9,
    "size-effects": 36,
    "size-depth": 18,
    "fee-bands": 4640,
    "fee-panels": 80,
    "fee-blocks": 4,
    "prefix-cuts": 105,
    "prefix-days": 30,
    "ofi-inputs": 160,
    "ofi-precision": 24,
}


def require(condition, context):
    if not condition:
        raise ValueError(f"Summary invariant failed for {context}")


def equal(a, b, context):
    require(
        a is not None
        and b is not None
        and math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10),
        context,
    )


def parse(value):
    if value == "":
        return None
    if value is None:
        raise ValueError("Missing CSV field")
    try:
        number = float(value)
    except ValueError:
        return value
    require(math.isfinite(number), "finite number")
    return number


def read(root, name):
    with (root / f"{name}.csv").open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames
        require(names and len(set(names)) == len(names), name)
        result = []
        for r in reader:
            require(None not in r, name)
            result.append({k: parse(v) for k, v in r.items()})
    require(len(result) == COUNTS[name], name)
    return result


def index(rows, *keys):
    grouped = {tuple(r[k] for k in keys): r for r in rows}
    require(len(grouped) == len(rows), f"unique {keys}")
    return grouped


def anchor(paths, symbol, h, rule="fixed", delay=200):
    return paths[
        symbol,
        h,
        "taker" if rule == "fixed" else "maker",
        rule,
        "symmetric",
        delay,
        10000,
    ]


def primary(t):
    paths = index(t["execution"], *DIMS)
    fees = index(t["fees"], *DIMS, "entry_fee_bps", "exit_fee_bps")
    unpriced = 0
    for key, row in paths.items():
        style = key[2]
        variants = (
            [(k, k) for k in (0, 2, 5, 10)]
            if style == "taker"
            else list(itertools.product((-1, 0, 1, 2), (0, 2, 5, 10)))
        )
        open_path = row["status"] == "unresolved"
        if open_path:
            require(key[0] == "ETHUSDT" and style == "maker" and key[-1] == 200000, key)
            require(row["net_bps"] is None and row["gross_bps"] is None, key)
            unpriced += 1
        else:
            require(
                row["status"] == "ok"
                and row["attempts"] >= row["accepted"] >= row["filled"] > 0,
                key,
            )
            equal(row["filled"] / row["accepted"], row["fill_rate"], key)
            equal(row["filled"] / row["attempts"], row["taken_rate"], key)
            equal(
                row["filled"],
                row["on_time_n"] + row["depth_exit"] + row["gap_exit"],
                key,
            )
            equal(
                row["gross_bps"] / row["turnover_multiple"],
                row["breakeven_equal_bps"],
                key,
            )
            steps = (
                "decision_bps",
                "latency_change_bps",
                "timing_change_bps",
                "touch_change_bps",
                "depth_change_bps",
                "fees_change_bps",
            )
            equal(math.fsum(row[k] for k in steps), row["net_bps"], key)
            baseline = fees[(*key, row["entry_fee_bps"], row["exit_fee_bps"])]
            equal(row["net_bps"], baseline["net_bps"], key)
        for entry, exit_fee in variants:
            case = fees[(*key, entry, exit_fee)]
            require(
                case["status"] == row["status"] and case["filled"] == row["filled"], key
            )
            if open_path:
                require(
                    all(
                        v is None
                        for k, v in case.items()
                        if k.endswith("_bps") and "fee" not in k
                    ),
                    key,
                )
            else:
                net = (
                    row["gross_bps"] - entry - exit_fee * (row["turnover_multiple"] - 1)
                )
                equal(net, case["net_bps"], key)
                equal(net * row["taken_rate"], case["per_attempt_bps"], key)
                equal(net * row["fill_rate"], case["per_accepted_bps"], key)
    require(unpriced == 30, "unpriced paths")
    return paths


def forecast_tables(t, paths):
    stats = {}
    daily = index(t["forecast-daily"], "symbol", "h", "day")
    bins = index(t["deciles"], "symbol", "h", "decile")
    for s, h in itertools.product(ASSETS, HORIZONS):
        group = [daily[s, h, f"2025-08-{i:02d}"] for i in range(1, 32)]
        n = sum(v["n"] for v in group)
        equal(n, sum(bins[s, h, i]["n"] for i in range(1, 11)), (s, h))
        for v in group:
            equal(1 - v["sse"] / v["zero_sse"], v["r2"], v["day"])
        stats[s, h] = {
            "n": n,
            "r2": 1 - sum(v["sse"] for v in group) / sum(v["zero_sse"] for v in group),
            "mean_daily_ic": sum(v["ic"] for v in group) / len(group),
        }
    for (rule, h, metric), r in index(t["paired"], "rule", "h", "metric").items():
        left, right = [
            (stats[s, h] if rule == "forecast" else anchor(paths, s, h, rule))[metric]
            for s in ASSETS
        ]
        equal(right - left, r["eth_minus_btc"], (rule, h, metric))
    regimes = index(t["regimes"], "symbol", "field", "bucket")
    for s, k in itertools.product(ASSETS, ("vol", "spread")):
        base = anchor(paths, s, 1)
        rows = [regimes[s, k, b] for b in ("low", "middle", "high")]
        equal(sum(r["n"] for r in rows), base["filled"], k)
        for name in ("net_bps", "gross_bps", "depth_change_bps", "latency_change_bps"):
            equal(sum(r["n"] * r[name] for r in rows) / base["filled"], base[name], k)
    return stats


def trading(t, paths):
    times = index(t["latency"], "symbol", "phase", "clock", "delay_ms")
    clock = index(t["clock"], "symbol", "phase")
    for (s, p, mode, delay), case in times.items():
        base = times[s, p, "asof", 200]
        equal(case["triggers"], clock[s, p]["triggers"], "clock count")
        require(case["paired"] <= min(case["fills"], base["fills"]), "pairs")
        require(0 <= case["same_book_share"] <= 1, "book share")
        equal(
            case["net_bps"] - base["net_bps"],
            case["paired_delta_bps"] + case["composition_bps"],
            "matched",
        )
        if p == "all":
            parts = [times[s, q, mode, delay] for q in ("before", "after")]
            for name in ("triggers", "attempts", "fills", "paired", "common"):
                equal(case[name], sum(v[name] for v in parts), name)
            for name in ("gross_bps", "net_bps", "same_book_share"):
                equal(
                    case[name],
                    sum(v[name] * v["fills"] for v in parts) / case["fills"],
                    name,
                )
            if mode == "asof" and delay in (0, 200, 500, 1000, 5000):
                for name in ("triggers", "attempts", "net_bps", "gross_bps"):
                    equal(case[name], anchor(paths, s, 1, delay=delay)[name], name)
    for (s, h, rule), x in index(t["support"], "symbol", "h", "rule").items():
        original = anchor(paths, s, h, rule)
        equal(x["fills"], original["filled"], rule)
        equal(x["fills"], x["none"] + x["partial"] + x["full"], rule)
        equal(
            x["fills"],
            x["both"] + x["quote_only"] + x["prints_only"] + x["rpi_only"],
            rule,
        )
        equal(x["full"] / x["fills"], x["full_rate"], rule)
        equal(
            (x["none_gross"] + x["partial_gross"] + x["full_gross"]) / x["fills"],
            original["gross_bps"],
            rule,
        )
        require(
            x["trim100_full"]
            <= x["trim25_full"]
            <= x["full"]
            <= x["full_all"]
            <= x["fills"],
            rule,
        )
    for key, r in index(t["partial"], "symbol", "h", "volume").items():
        require(0 < r["full"] <= r["size"] <= r["fills"] <= r["attempts"], key)
        equal(r["long_size"] + r["short_size"], r["size"], key)
        equal(r["net"] / r["size"], r["net_bps"], key)
        equal(r["net"] / r["attempts"], r["per_attempt_bps"], key)
        equal(r["size"] / r["attempts"], r["mean_fraction"], key)


def inference(t, paths, stats):
    scores = index(t["calibration"], "symbol", "h", "group")
    u = index(t["uncertainty"], "symbol", "h", "metric", "block_days")
    for (s, h, g), r in scores.items():
        equal(r["energy_ratio"] * (2 * r["slope"] - 1), r["r2"], "scale identity")
        equal(
            (r["forecast_rms_bps"] / r["outcome_rms_bps"]) ** 2,
            r["energy_ratio"],
            "rms",
        )
        equal(
            r["n"],
            stats[s, h]["n"] if g == "all" else anchor(paths, s, h)["triggers"],
            g,
        )
    for (s, h, metric, block), r in u.items():
        if s == "ETH_minus_BTC":
            left, right = [u[a, h, metric, block]["estimate"] for a in ASSETS]
            ref = right - left
        elif metric in ("r2", "mean_ic"):
            ref = stats[s, h]["r2" if metric == "r2" else "mean_daily_ic"]
        elif metric in ("slope", "trigger_slope"):
            ref = scores[s, h, "all" if metric == "slope" else "trigger"]["slope"]
        else:
            ref = anchor(paths, s, h)[metric]
        equal(ref, r["estimate"], metric)
        require(r["lo"] <= r["hi"] and r["omit_low"] <= r["omit_high"], metric)
    for (s, h), r in index(t["tails"], "symbol", "h").items():
        base = anchor(paths, s, h)
        equal(r["fills"], base["filled"], s)
        equal(r["delayed"], base["depth_exit"] + base["gap_exit"], s)
        equal(r["net_bps"], base["net_bps"], s)
        require(
            r["worst_1pct_bps"]
            <= r["q01_bps"]
            <= r["q50_bps"]
            <= r["q99_bps"]
            <= r["best_1pct_bps"],
            s,
        )
    for name, keys, default in (
        ("stale", ("symbol", "h", "stale_s"), 0),
        ("scale", ("symbol", "h", "group", "method"), "frozen"),
    ):
        items = index(t[name], *keys)
        for key, v in items.items():
            base = items[(*key[:-1], default)]
            equal(v["n"], base["n"], key)
            for m in ("r2", "ic"):
                equal(v[m] - base[m], v["delta_" + m], key)
    rotations = index(t["rotations"], "symbol", "h", "rotation_days", "mode")
    for s, h in itertools.product(ASSETS, HORIZONS):
        for m in ("r2", "ic"):
            equal(rotations[s, h, 0, "whole"][m], rotations[s, h, 0, "sign_only"][m], m)
        for k, mode in itertools.product(range(31), ("whole", "sign_only")):
            equal(rotations[s, h, k, mode]["n"], rotations[s, h, 0, "whole"]["n"], s)


def phases(t, paths, stats):
    offsets = (0, 50, 100, 150, 200, 500, 750)
    scores = index(t["phase-scores"], "symbol", "h", "earlier_ms")
    orders = index(t["phase-execution"], "symbol", "earlier_ms")
    for s, h, o in itertools.product(ASSETS, HORIZONS, offsets):
        base = scores[s, h, 0]
        z = scores[s, h, o]
        require(0 < z["rows"] == base["rows"] <= stats[s, h]["n"], "common slots")
        equal(z["same"] / base["triggers"], z["same_of_baseline"], "retention")
        union = z["triggers"] + base["triggers"] - z["same"] - z["opposite"]
        equal(z["same"] / union, z["same_of_union"], "intersection")
        equal(z["weighted_r2"] - z["r2"], z["change_to_weighted"], "target")
        equal(z["r2"] - base["r2"], z["delta_r2"], "phase score")
        if h == 1:
            r = orders[s, o]
            original = anchor(paths, s, 1)
            require(
                r["rows"] >= z["rows"] and r["triggers"] >= z["triggers"],
                "own calendar",
            )
            require(r["triggers"] >= r["attempts"] >= r["fills"] > 0, "participation")
            equal(r["net_bps"] - original["net_bps"], r["delta_net_bps"], "phase net")
            if o == 0:
                for k in ("gross_bps", "net_bps", "attempts", "triggers"):
                    equal(r[k], original[k], k)
                equal(r["fills"], original["filled"], "fills")


def trade_controls(t, stats):
    specs = ("price_spread_vol", "plus_skew", "plus_l1_flow", "ten_level_control")
    groups = index(t["nested"], "symbol", "group")
    for s in ASSETS:
        prior = 0.0
        for spec in specs:
            v = groups[s, spec]
            equal(v["n"], stats[s, 1]["n"], spec)
            equal(v["moves"] / v["n"], v["move_fraction"], spec)
            equal(v["up"] + v["down"] + v["flat"], v["r2"], spec)
            equal(v["delta_r2"], v["r2"] - prior, spec)
            require(v["flat"] <= 0 and 0 <= v["movement_auc"] <= 1, spec)
            prior = v["r2"]
        equal(prior, stats[s, 1]["r2"], s)
    curves = index(
        t["trade-clock"], "symbol", "h", "sample", "model", "method", "delay_ms"
    )
    for (s, h, sample, model, method, lag), row in curves.items():
        base = curves[s, h, sample, "gb_book", "book", 0]
        equal(base["n"], row["n"], "equal target count")
        if h in HORIZONS and sample == "daily":
            equal(base["r2"], stats[s, h]["r2"], "primary book")
        for k in ("ic", "r2"):
            equal(row[f"vs_book_{k}"], row[k] - base[k], k)
            equal(
                row[f"vs_zero_delay_{k}"],
                row[k] - curves[s, h, sample, model, method, 0][k],
                k,
            )
    for (s, h, sample, lag), v in index(
        t["trade-rpi"], "symbol", "h", "sample", "delay_ms"
    ).items():
        all_score = curves[s, h, sample, "gb4", "event", lag]
        excluded = curves[s, h, sample, "gb4_ex", "event", lag]
        equal(excluded["r2"] - all_score["r2"], v["excluding_minus_all_r2"], "RPI")
    for (s, model, h), r in index(t["trade-precision"], "symbol", "model", "h").items():
        equal(curves[s, h, "daily", model, "event", 0]["n"], r["n"], "precision")
        require(
            0 <= r["changed"] <= r["n"]
            and r["mean_abs_prediction_bps"] <= r["max_abs_prediction_bps"],
            "counts",
        )
    fits = index(
        t["refit"], "period", "h", "kind", "fit_lag_ms", "eval_lag_ms", "sample"
    )
    for (period, h, method, a, b, sample), r in fits.items():
        ref = fits[period, h, "book", 0, 0, sample]
        equal(ref["n"], r["n"], "refit n")
        equal(r["r2"] - ref["r2"], r["vs_book_r2"], "refit delta")
        if period.startswith("august") and sample == "full":
            symbol = "BTCUSDT" if period == "august_btc" else "ETHUSDT"
            equal(ref["r2"], stats[symbol, h]["r2"], "refit book")
    for (period, h, method, lag, sample), v in index(
        t["refit-pairs"], "period", "h", "kind", "delay_ms", "sample"
    ).items():
        fresh = fits[period, h, method, 0, 0, sample]["r2"]
        mismatched = fits[period, h, method, 0, lag, sample]["r2"]
        matched = fits[period, h, method, lag, lag, sample]["r2"]
        equal(matched - mismatched, v["matched_minus_zero_fit"], "retraining")
        equal(matched - fresh, v["matched_minus_fresh"], "information age")
        equal(mismatched - fresh, v["zero_fit_minus_fresh"], "fixed estimator")
    for key, x in index(t["training-inputs"], "feature").items():
        require(0 <= x["changed_at_zero"] <= x["changed"] <= x["n"], key)
    arithmetic = index(t["training-arithmetic"], "period", "fit")
    for (period, fit), v in arithmetic.items():
        base = arithmetic[period, "archived"]
        equal(v["r2"] - base["r2"], v["delta_r2"], fit)
        if fit == "fixed_point":
            equal(v["r2"], fits[period, 1, "all", 0, 0, "full"]["r2"], fit)
        if fit == "restore_zero":
            equal(v["max_abs_bps"], 0, fit)


def size_checks(t, paths):
    cases = index(t["size-effects"], "symbol", "amount")
    depth = index(t["size-depth"], "symbol", "percentile")
    amounts = (
        100,
        250,
        500,
        1000,
        2000,
        2500,
        5000,
        7500,
        10000,
        15000,
        20000,
        25000,
        35000,
        50000,
        75000,
        100000,
        150000,
        200000,
    )
    for s in ASSETS:
        start = cases[s, 100]
        equal(start["triggers"], start["fills"], "benchmark fills")
        equal(start["exit_deferred"], 0, "benchmark exits")
        prior = 0
        for p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
            row = depth[s, p]
            equal(row["triggers"], start["triggers"], "depth sample")
            require(
                prior <= row["available_usdt"] and row["available_usdt"] > 0,
                "ordered depth",
            )
            prior = row["available_usdt"]
        upper = start["triggers"]
        for x in amounts:
            r = cases[s, x]
            require(
                r["status"] == "ok" and r["valid_draws"] == 10000, "complete size path"
            )
            equal(r["triggers"], start["triggers"], "signal set")
            require(
                upper >= r["deep"] >= r["fills"] > 0
                and r["triggers"] >= r["attempts"] >= r["fills"],
                "size support",
            )
            upper = r["deep"]
            equal(r["deep"] - r["fills"], r["missed_while_held"], "reserved")
            require(
                0 <= r["missed_while_held"] <= r["triggers"] - r["attempts"], "skipped"
            )
            require(
                0 <= r["overnight"] <= r["exit_deferred"] <= r["fills"], "liquidation"
            )
            if r["exit_deferred"]:
                require(0 < r["mean_late_ms"] <= r["max_wait_ms"], "exit delay")
            else:
                require(r["mean_late_ms"] is None and r["max_wait_ms"] == 0, "no delay")
                equal(r["timing_bps"], 0, "no timing effect")
            equal(r["fills"] / r["triggers"], r["fill_per_trigger"], "participation")
            equal(r["probe_bps"], start["net_bps"], "benchmark")
            equal(r["net_bps"] - r["probe_bps"], r["change_bps"], "change")
            equal(
                sum(
                    r[k + "_bps"]
                    for k in ("selection", "reservation", "timing", "sweep")
                ),
                r["change_bps"],
                "size attribution",
            )
            require(r["sweep_bps"] <= 1e-9, "sweep cost")
            for k, v in r.items():
                if k.endswith("_lo"):
                    require(v is not None and v <= r[k[:-3] + "_hi"], "size interval")
            if x in (100, 10000, 50000, 200000):
                control = paths[s, 1, "taker", "fixed", "symmetric", 200, x]
                for k in (
                    "triggers",
                    "attempts",
                    "overnight",
                    "gross_bps",
                    "net_bps",
                    "net_bps_lo",
                    "net_bps_hi",
                    "days_with_fills",
                ):
                    equal(r[k], control[k], k)
                equal(r["fills"], control["filled"], "original fills")
                equal(r["exit_deferred"], control["depth_exit"], "original delays")


def reconcile_groups(rows, ref, bands=True):
    positive = [r for r in rows if r["net_bps"] > 0]

    def check_counts(name, group):
        equal(ref[name], len(group), name)

    def profiles(name, group):
        equal(ref[name], len({r["profile"] for r in group}), name)

    check_counts("priced", rows)
    profiles("profiles", rows)
    check_counts("positive", positive)
    profiles("positive_profiles", positive)
    halves = [r for r in positive if min(r["first_bps"], r["second_bps"]) > 0]
    check_counts("both_halves", halves)
    check_counts("all_drop_day", [r for r in positive if r["min_drop_day_bps"] > 0])
    check_counts("all_drop_week", [r for r in positive if r["min_drop_week_bps"] > 0])
    if bands:
        check_counts("point_positive", [r for r in positive if r["point_lo"] > 0])
        family = [r for r in positive if r["joint_lo"] > 0]
        check_counts("joint_positive", family)
        profiles("joint_profiles", family)
        all_checks = [
            r
            for r in halves
            if min(
                r["point_lo"],
                r["joint_lo"],
                r["min_drop_day_bps"],
                r["min_drop_week_bps"],
            )
            > 0
        ]
        check_counts("all_checks", all_checks)
        profiles("all_profiles", all_checks)
    for k in (
        "joint_positive",
        "point_positive",
        "joint_profiles",
        "all_checks",
        "all_profiles",
    ):
        require(0 <= ref[k] <= ref["positive"], k)
    require(
        ref["all_profiles"]
        <= ref["all_checks"]
        <= min(ref["joint_positive"], ref["point_positive"]),
        "screen",
    )


def fee_checks(t, paths):
    dims = (*DIMS, "entry_fee_bps", "exit_fee_bps")
    fees = index(t["fees"], *dims)
    results = index(t["fee-bands"], *dims)
    blocks = index(t["fee-blocks"], "block_days")
    require(
        results.keys() == {k for k, r in fees.items() if r["status"] == "ok"},
        "fee support",
    )
    require(set(blocks) == {(k,) for k in (1, 3, 5, 7)}, "block length")
    rows = t["fee-bands"]
    for (length,), r in blocks.items():
        require(r["draws"] == 10000 and r["critical"] > 0, "block counts")
        reconcile_groups(rows, r, length == 3)
    cols = ("symbol", "h", "style", "entry_fee_bps", "exit_fee_bps")
    panels = index(t["fee-panels"], *cols)
    grouped = {}
    profiles = {}
    for key, r in results.items():
        original = paths[key[:-2]]
        equal(r["net_bps"], fees[key]["net_bps"], "ledger net")
        equal(r["days_with_fills"], original["days_with_fills"], "calendar")
        require(
            0 <= r["positive_days"] <= r["days_with_fills"] <= 31
            and r["dispersion"] > 0
            and r["point_lo"] <= r["point_hi"],
            "uncertainty",
        )
        require(
            min(r["first_bps"], r["second_bps"]) - 1e-10
            <= r["net_bps"]
            <= max(r["first_bps"], r["second_bps"]) + 1e-10,
            "two periods",
        )
        require(r["min_drop_day_bps"] <= r["net_bps"] + 1e-10, "day omission")
        width = r["dispersion"] * blocks[3,]["critical"]
        equal(r["joint_lo"], r["net_bps"] - width, "simultaneous lower")
        equal(r["joint_hi"], r["net_bps"] + width, "simultaneous upper")
        if key[-2:] == (original["entry_fee_bps"], original["exit_fee_bps"]):
            equal(r["point_lo"], original["net_bps_lo"], "original lower")
            equal(r["point_hi"], original["net_bps_hi"], "original upper")
            equal(r["positive_days"], original["net_positive_days"], "original days")
        grouped.setdefault(tuple(r[k] for k in cols), []).append(r)
        require(r["profile"] >= 1 and r["profile"] % 1 == 0, "profile id")
        other = profiles.setdefault(r["profile"], r)
        for k, v in r.items():
            if k not in dims:
                equal(other[k], v, "profile " + k)
    require(panels.keys() == grouped.keys(), "fee panels")
    for k, group in grouped.items():
        reconcile_groups(group, panels[k])


def training_checks(t):
    days = index(t["prefix-days"], "day")
    cuts = index(t["prefix-cuts"], "day", "seconds")
    for i in range(1, 31):
        day = f"2025-06-{i:02d}"
        d = days[day,]
        current = [v for (dt, _), v in cuts.items() if dt == day]
        equal(len(current), d["truncations"], "day truncations")
        equal(d["book_columns"], 52, "book feature count")
        equal(d["proxy_columns"], 16, "trade proxy count")
        equal(d["changed_suffix_columns"], 68, "post-cutoff coverage")
        equal(d["shock_prefix_cells"], d["shock_seconds"] * 68, "shock count")
        equal(d["shock_seconds"], 43200 + (i - 1) % 5, "midday phase")
        equal(d["reconciled_cells"], d["saved_decisions"] * 69, "training inputs")
        equal(
            d["checked_cells"], sum(r["prefix_cells"] for r in current), "truncations"
        )
        for name, pos in [
            ("early", 4800),
            ("midday", d["shock_seconds"]),
            ("late", 85200),
        ]:
            require(cuts[day, pos]["kind"] == name, "truncation calendar")
        for k in ("pre_gap", "pre_recovery", "recovery"):
            equal(
                sum(r["kind"] == k for r in current),
                {3: 1, 17: 3, 19: 1}.get(i, 0),
                "gap coverage",
            )
        for r in current:
            require(r["leak_caught"] == 1 and r["columns"] == 68, "leak test")
            equal(r["seconds"] * 68, r["prefix_cells"], "compared cells")
            require(0 < r["retained_rows"] <= d["saved_decisions"], "row coverage")
            previous = 0
            for h in (1, 5, 10, 30, 60, 300):
                count = r[f"pending_{h}s"]
                require(previous <= count <= math.ceil(h / 5), "future endpoints")
                previous = count
    n = sum(r["saved_decisions"] for r in days.values())
    ref = index(
        t["refit"], "period", "h", "kind", "fit_lag_ms", "eval_lag_ms", "sample"
    )
    summary = index(t["ofi-precision"], "period", "h", "variant")
    changes = index(t["ofi-inputs"], "period", "feature")
    for period in ("june_btc", "july_btc", "august_btc", "august_eth"):
        size = n if period == "june_btc" else ref[period, 1, "book", 0, 0, "full"]["n"]
        for level, span in itertools.product(range(1, 11), (1, 5, 20, 60)):
            r = changes[period, f"ofi_l{level}_{span}s"]
            require(
                r["n"] == size and 0 <= r["at_zero"] <= r["changed"] <= size,
                "input changes",
            )
            require(
                r["max_abs"] >= 0 and (r["max_abs"] > 0) == (r["changed"] > 0),
                "input magnitude",
            )
        if period == "june_btc":
            continue
        for h in HORIZONS:
            original = summary[period, h, "archived"]
            paired = summary[period, h, "inference"]
            restored = summary[period, h, "restore_zero"]
            for k, v in paired.items():
                if k not in ("period", "variant"):
                    equal(restored[k], v, "restored exact zero " + k)
            for k in ("r2", "ic"):
                equal(
                    original[k],
                    ref[period, h, "book", 0, 0, "full"][k],
                    "refit control",
                )
            equal(original["max_abs_bps"], 0, "reproduction")
            for variant in ("archived", "inference", "matched", "restore_zero"):
                r = summary[period, h, variant]
                require(
                    0 <= r["changed"] <= r["n"] == size
                    and r["rounds"] == (200 if h == 1 else 134),
                    "budget",
                )
                require(0 <= r["mean_abs_bps"] <= r["max_abs_bps"], "forecast distance")
                equal(r["control_triggers"], original["triggers"], "control triggers")
                equal(
                    r["control_triggers"],
                    r["same_sign"] + r["reversed"] + r["lost"],
                    "lost signals",
                )
                equal(
                    r["triggers"],
                    r["same_sign"] + r["reversed"] + r["gained"],
                    "new signals",
                )
                for k in ("r2", "ic"):
                    equal(r["delta_" + k], r[k] - original[k], "OFI delta")
                    require(r[f"delta_{k}_lo"] <= r[f"delta_{k}_hi"], "OFI bounds")


def check(root):
    t = {name: read(root, name) for name in COUNTS}
    paths = primary(t)
    stats = forecast_tables(t, paths)
    trading(t, paths)
    inference(t, paths, stats)
    phases(t, paths, stats)
    trade_controls(t, stats)
    size_checks(t, paths)
    fee_checks(t, paths)
    training_checks(t)
    return sum(len(rows) for rows in t.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("report/results"))
    rows = check(parser.parse_args().root)
    print(
        f"Reconciled {len(COUNTS)} aggregate tables ({rows:,} rows). No raw replay performed."
    )
