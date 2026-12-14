"""Use the archived development input sets to account for one-second gains."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..execution.tape import AUGUST, SYMBOLS, read_columns
from ..ingest.bybit_downloader import sha256, write_json
from ..models.dataset import DATES
from ..models.holdout import read_json
from ..models.secondary import checked_table, study_lock
from ..models.train import load_panel
from ..reporting.august import csv_file
from ..reporting.outcomes import interval
from .controls import weights

JULY = "02327d09ceec8e3835d6fb6d9f72b614fdcf97f38167fb9d3169d3e37d77c369"
ORDER = ("price_spread_vol", "plus_skew", "plus_l1_flow", "ten_level_control")


def refit(root, run):
    import lightgbm as lgb

    project = read_json(run / "identity.json")
    directory = root / "week2" / "panel" / project["panel"][:16]
    if (
        sha256(directory / "manifest.json") != project["manifest"]
        or sha256(run / "attribution.json") != JULY
    ):
        raise ValueError("Attribution evidence mismatch")
    record = read_json(run / "attribution.json")
    panel, _, names = load_panel(directory)
    cut = panel.at(DATES[30])
    rounds = record["num_boost_round"]
    if rounds != 200 or tuple(v["spec"] for v in record["tests"]) != ORDER:
        raise ValueError("Changed feature ladder")
    if not panel.ts[cut - 1] + 1000 < panel.ts[cut]:
        raise ValueError("Training label overlaps validation")
    y = panel.y[:, 0]
    pars = record["parameters"]
    models = {}
    for spec in record["tests"]:
        columns = spec["columns"]
        x = np.ascontiguousarray(
            panel.x[:, [names.index(n) for n in columns]], dtype=np.float32
        )
        train = lgb.Dataset(x[:cut], label=y[:cut] / panel.scale[:cut], params=pars)
        mdl = lgb.train(pars, train, num_boost_round=rounds)
        prediction = mdl.predict(x[cut:], num_threads=2) * panel.scale[cut:]
        loss = prediction - y[cut:]
        r2 = 1 - (loss @ loss) / (y[cut:] @ y[cut:])
        np.testing.assert_allclose(r2, spec["metrics"]["r2"], rtol=0, atol=1e-12)
        if spec["spec"] == ORDER[-1]:
            np.testing.assert_array_equal(
                prediction,
                np.load(run / "gb_book" / "static.npy", allow_pickle=False)[:, 0],
            )
        models[spec["spec"]] = (columns, mdl)
        print(spec["spec"], "July reproduction", float(r2), flush=True)
    return models


def movement_auc(y, p):
    """Probability that a moving interval has larger |forecast| than a flat interval."""
    flat = np.sort(np.abs(p[y == 0]))
    moves = np.abs(p[y != 0])
    if not len(flat) or not len(moves):
        raise ValueError("Both flat and moving intervals are needed")
    below = np.searchsorted(flat, moves, side="left")
    at_or_below = np.searchsorted(flat, moves, side="right")
    return float((below + at_or_below).mean() / (2 * len(flat)))


def parts(y, p):
    if y.shape != p.shape or not np.isfinite([y, p]).all():
        raise ValueError("Invalid movement sample")
    changed = y != 0
    gain = p * (2 * y - p)
    err = y - p
    return {
        "n": len(y),
        "moves": int(changed.sum()),
        "correct": int((y * p > 0).sum()),
        "signed_move": float(np.sign(p) @ y),
        "gain_up": float(gain[y > 0].sum()),
        "gain_down": float(gain[y < 0].sum()),
        "gain_flat": float(gain[~changed].sum()),
        "zero": float(y @ y),
        "sse": float(err @ err),
        "auc": movement_auc(y, p),
        "ic": float(np.corrcoef(y, p)[0, 1]),
    }


def pool(vals, w):
    def total(k):
        return w @ np.array([a[k] for a in vals], float)

    n = total("n")
    changed = total("moves")
    if np.any((changed <= 0) | (changed >= n)):
        raise ValueError("No within-day variation")
    zero = total("zero")
    r2 = 1 - total("sse") / zero
    gains = {k: total("gain_" + k) / zero for k in ("up", "down", "flat")}
    np.testing.assert_allclose(sum(gains.values()), r2, atol=1e-12, rtol=0)
    return {
        "r2": r2,
        "ic": total("ic") / w.sum(axis=1),
        "movement_auc": total("auc") / w.sum(axis=1),
        "direction_given_move": total("correct") / changed,
        "move_fraction": changed / n,
        "signed_bps_given_move": total("signed_move") / changed,
        **gains,
    }


def summarize(daily, w):
    prev = None
    result = []
    for name in ORDER:
        vals = daily[name]
        stats = pool(vals, w)
        r = {
            "group": name,
            "n": sum(x["n"] for x in vals),
            "moves": sum(x["moves"] for x in vals),
        }
        for k, draws in stats.items():
            r[k] = float(draws[0])
            if k == "move_fraction" or (
                prev is None
                and k
                in (
                    "movement_auc",
                    "direction_given_move",
                    "ic",
                    "signed_bps_given_move",
                )
            ):
                continue
            delta = draws - (prev[k] if prev is not None else 0.0)
            r[f"delta_{k}"] = float(delta[0])
            r[f"delta_{k}_lo"], r[f"delta_{k}_hi"] = interval(delta[1:])
        result.append(r)
        prev = stats
    return result


def run(root):
    _, protocol, _, _, _ = study_lock(root)
    run_dir = root / "week2" / "runs" / protocol["run_id"]
    models = refit(root, run_dir)
    summary = []
    detail = {}
    w = weights(len(AUGUST), protocol)
    for symbol in SYMBOLS:
        daily = {k: [] for k in ORDER}
        for day in AUGUST:
            f = checked_table(root, symbol, day)
            ref = root / "august" / "forecasts" / symbol / f"{day}.parquet"
            if sha256(ref) != read_json(ref.with_suffix(".json"))["sha256"]:
                raise ValueError("Forecast changed")
            original = read_columns(ref, ["ts", "p1", "y1"])
            np.testing.assert_array_equal(f["ts"], original["ts"])
            np.testing.assert_array_equal(f["y_1"], original["y1"])
            for key, (cols, mdl) in models.items():
                x = np.ascontiguousarray(
                    np.column_stack([f[c] for c in cols]), dtype=np.float32
                )
                pred = mdl.predict(x, num_threads=2) * f["scale"]
                if key == ORDER[-1]:
                    np.testing.assert_array_equal(pred, original["p1"])
                daily[key].append(parts(f["y_1"], pred))
        detail[symbol] = daily
        summary.extend({"symbol": symbol, **r} for r in summarize(daily, w))
    dest = root / "diagnostics" / "nested"
    write_json(dest / "daily.json", detail)
    csv_file(dest / "nested.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    run(parser.parse_args().root)
