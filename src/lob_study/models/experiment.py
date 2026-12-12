"""Pin each model run to code, inputs and package versions before scoring."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from ..ingest.bybit_downloader import sha256, write_json
from . import train
from .dataset import fingerprint, prepare


def fit(root, cfg, workers):
    if cfg["splits"]["walk_forward"] != {
        "train_window_days": 14,
        "refit_frequency_days": 7,
    }:
        raise ValueError("Expected 14-day weekly schedule")
    folder = prepare(root, cfg, workers)
    identity = {
        "panel": fingerprint(cfg, root),
        "manifest": sha256(folder / "manifest.json"),
        "train": sha256(Path(train.__file__)),
        "versions": {lib: version(lib) for lib in ("numpy", "pyarrow", "lightgbm")},
        "protocol": cfg["development"],
        "schedules": {
            k: [[str(d) for d in period] for period in train.schedules(k)]
            for k in ("static", "weekly")
        },
        "horizons": cfg["targets"]["horizons_seconds"],
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    run = root / "week2" / "runs" / key[:16]
    write_json(run / "identity.json", identity)
    print("Run", run, flush=True)
    train.run_models(folder, cfg, run)
    return run, folder
