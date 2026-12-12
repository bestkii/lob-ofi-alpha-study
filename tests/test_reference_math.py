"""Small direct calculations for flow, trailing medians, and volatility."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from lob_study.features.microstructure import book_features
from lob_study.ingest.grid import replay

CFG = yaml.safe_load(
    (Path(__file__).parents[1] / "configs/study_v2.yaml").read_text(encoding="utf8")
)["features"]


def synthetic_path(seconds):
    rng = np.random.default_rng(730)
    m = 2 * seconds
    price = 20000 + np.cumsum(rng.integers(-2, 3, m))
    rank = np.arange(1, 11)
    bid = price[:, None] - rank
    ask = price[:, None] + rank
    bsize, asize = rng.integers(1, 20, (2, m, 10))

    def updates(px, qty, j):
        remove = [] if not j else [(int(p), 0) for p in set(px[j - 1]) - set(px[j])]
        return [*remove, *zip(px[j], qty[j], strict=True)]

    def messages():
        for j in range(m):
            t = 500 * j + 450
            yield {
                "ts": t,
                "cts": t - 5,
                "topic": "orderbook.200.BTCUSDT",
                "type": "snapshot" if j == 0 else "delta",
                "data": {
                    "s": "BTCUSDT",
                    "u": j + 100,
                    "seq": j * 70,
                    "b": updates(bid, bsize, j),
                    "a": updates(ask, asize, j),
                },
            }

    def contribution(px, sz):
        change = np.diff(px, axis=0)
        return np.where(
            change > 0, sz[1:], np.where(change < 0, -sz[:-1], np.diff(sz, axis=0))
        )

    increments = contribution(bid, bsize) - contribution(-ask, asize)
    flow = increments[1:].reshape(seconds - 1, 2, 10).sum(axis=1)
    return messages(), price[1::2], bsize[1::2], asize[1::2], flow


def test_ten_rank_flow_and_rolling_features_against_direct_windows():
    n = 3650
    ticks, mid, bids, asks, ofi = synthetic_path(n)
    grid, stats = replay(ticks, "BTCUSDT", 0, seconds=n)
    assert not stats["invalid_seconds"]
    features = book_features(grid, CFG)
    for k in range(10):
        np.testing.assert_array_equal(obi := grid[f"ofi_{k + 1}"][1:], ofi[:, k])
        for w in (1, 5, 20, 60):
            depth = np.median((bids + asks)[-3600:, k])
            assert features[f"ofi_l{k + 1}_{w}s"][-1] == pytest.approx(
                np.clip(obi[-w:].sum() / depth, -5, 5)
            )
    for k in (1, 5, 10):
        weight = np.exp(-0.5 * np.arange(k))
        b, a = bids[-1, :k] @ weight, asks[-1, :k] @ weight
        assert features[f"qi_{k}"][-1] == pytest.approx((b - a) / (b + a))
    for w in (60, 300, 1800):
        for t in range(n - 5, n):
            path = mid[t - w : t + 1 : 5]
            changes = 10000 * np.log(path[1:] / path[:-1])
            assert features[f"rv_{w}s_bps"][t] == pytest.approx(np.linalg.norm(changes))
    for w in (5, 20, 60, 300):
        assert features[f"ret_{w}s_bps"][-1] == pytest.approx(
            1e4 * np.log(mid[-1] / mid[-1 - w])
        )


def test_interrupted_window_recovers_without_carrying_old_flow():
    ticks, *_ = synthetic_path(100)
    grid, _ = replay(ticks, "BTCUSDT", 0, seconds=100)
    grid["interrupted"][51] = True
    for k in range(1, 11):
        grid[f"ofi_{k}"][51] = np.nan
    out = book_features(grid, {**CFG, "normalization_window_seconds": 10})
    assert np.isnan(out["ofi_l1_5s"][51:61]).all()
    assert np.isfinite(out["ofi_l1_5s"][61])
    assert np.isnan(out["ret_5s_bps"][51:56]).all()
    assert np.isfinite(out["ret_5s_bps"][56])
