"""Post-selection diagnostics. Keep the chosen horizon and training settings unchanged."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ..ingest.bybit_downloader import sha256, write_json
from .dataset import DATES, HORIZONS
from .metrics import metrics, nw_mean_t
from .train import load_panel


def attribution(root, run):
    identity = json.loads((run / "identity.json").read_text(encoding="utf8"))
    result = json.loads((run / "validation.json").read_text(encoding="utf8"))
    chosen = result["freeze"]["primary"]
    if chosen["model"] != "gb_book" or chosen["horizon_seconds"] != 1:
        raise ValueError(
            "This diagnostic was specified for the frozen one-second book model"
        )
    panel_dir = root / "week2" / "panel" / identity["panel"][:16]
    if sha256(panel_dir / "manifest.json") != identity["manifest"]:
        raise ValueError("Development panel changed")
    data, sets, columns = load_panel(panel_dir)
    pivot = data.at(DATES[30])
    tuning = json.loads((run / "gb_book" / "tuning.json").read_text(encoding="utf8"))
    j = HORIZONS.index(1)
    rounds = tuning["selected"][j]
    params = tuning["parameters"]
    y = data.y[pivot:, j]
    ts = data.ts[pivot:]
    candidates = {
        "price_spread_vol": [c for c in sets["ridge0"] if c != "micro_skew"],
        "plus_skew": sets["ridge0"],
        "plus_l1_flow": sets["ridge1"],
        "ten_level_control": sets["ridge2"],
    }
    tests = []
    previous = None
    for key, names in candidates.items():
        x = np.ascontiguousarray(
            data.x[:, [columns.index(c) for c in names]], dtype=np.float32
        )
        tr = lgb.Dataset(
            x[:pivot], label=data.y[:pivot, j] / data.scale[:pivot], params=params
        )
        model = lgb.train(params, tr, num_boost_round=rounds)
        pred = model.predict(x[pivot:], num_threads=4) * data.scale[pivot:]
        if key == "ten_level_control":
            actual = np.load(run / "gb_book" / "static.npy", allow_pickle=False)
            np.testing.assert_array_equal(pred, actual[:, j])
        score, days = metrics(ts, y, pred, 1, 5, 3)
        gain = (
            None
            if previous is None
            else nw_mean_t((y - previous) ** 2 - (y - pred) ** 2, 1, ts // 5000)
        )
        tests.append(
            {
                "spec": key,
                "columns": names,
                "metrics": score,
                "paired_vs_previous_t": gain,
                "daily": days,
            }
        )
        previous = pred
        print(key, len(names), score["r2"], gain, flush=True)
    record = {
        "scope": "Post-selection attribution only, three extra comparisons and one exact reproduction",
        "run": run.name,
        "selection_eligible": False,
        "freeze_sha256": sha256(run / "freeze.yaml"),
        "horizon_seconds": 1,
        "num_boost_round": rounds,
        "parameters": params,
        "tests": tests,
    }
    write_json(run / "attribution.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    attribution(args.root, args.run)
