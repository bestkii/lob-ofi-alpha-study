from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from lob_study.features.causality import compare_prefix, perturb_books, perturb_trades
from lob_study.features.microstructure import book_features, trade_proxies
from lob_study.ingest.grid import replay
from lob_study.ingest.trades import aggregate

CFG = yaml.safe_load(
    (Path(__file__).parents[1] / "configs/study_v2.yaml").read_text(encoding="utf-8")
)["features"]
SYMBOL = "BTCUSDT"


def fixture(n):
    for i in range(n):
        # Deliberately extreme engine times. Only ts determines membership.
        yield {
            "ts": i * 1000 + 999,
            "cts": i * 1000 - 90000,
            "topic": "orderbook.200.BTCUSDT",
            "type": "snapshot" if i == 0 else "delta",
            "data": {
                "s": SYMBOL,
                "u": 51 + i,
                "seq": 7 * i,
                "b": [(99 - k, 1 + k + i % 5) for k in range(10)],
                "a": [(101 + k, 2 + k + i % 7) for k in range(10)],
            },
        }


def prints(n):
    for i in range(n):
        yield {
            "id": i + 1,
            "timestamp": i * 1000 + 999,
            "side": "sell" if i % 2 else "buy",
            "volume": i % 6 + 1,
            "rpi": str(int(i % 9 == 0)),
            "price": 99,
        }


@pytest.mark.parametrize("n", [3601, 3713, 4000])
def test_future_perturbation_every_feature_all_windows(n):
    length = 4100
    cutoff = n * 1000 - 1
    b0, _ = replay(fixture(length), SYMBOL, 0, seconds=length)
    b1, _ = replay(perturb_books(fixture(length), cutoff), SYMBOL, 0, seconds=length)
    compare_prefix(b0, b1, n)
    result = compare_prefix(book_features(b0, CFG), book_features(b1, CFG), n)
    assert result["columns"] == 52
    t0, _ = aggregate(prints(length), 0, seconds=length)
    t1, _ = aggregate(perturb_trades(prints(length), cutoff), 0, seconds=length)
    compare_prefix(t0, t1, n)
    for exclude in (False, True):
        compare_prefix(
            trade_proxies(t0, CFG, exclude_rpi=exclude),
            trade_proxies(t1, CFG, exclude_rpi=exclude),
            n,
        )


def test_cts_cannot_change_grid_or_feature():
    src = list(fixture(120))
    alternative = [dict(m, cts=m["cts"] + 99000000) for m in src]
    original, stats = replay(src, SYMBOL, 0, seconds=120)
    changed, other = replay(alternative, SYMBOL, 0, seconds=120)
    assert stats["negative_latency"] == 0 and other["negative_latency"] == 120
    assert all(v.tobytes() == changed[k].tobytes() for k, v in original.items())


def test_known_values_and_warmup():
    cfg = dict(CFG, normalization_window_seconds=3)
    b, _ = replay(fixture(6), SYMBOL, 0, seconds=6)
    features = book_features(b, cfg)
    assert features["qi_1"][0] == pytest.approx(-1 / 3)
    assert features["micro_skew"][0] == pytest.approx(-1 / 6)
    assert features["spread_bps"][0] == 200
    assert np.isnan(features["ofi_l1_1s"][:3]).all()
    assert features["ofi_l1_1s"][5] == pytest.approx(-5 / 9)
    assert np.isnan(features["ret_5s_bps"][4]) and features["ret_5s_bps"][5] == 0
    bad = deepcopy(b)
    bad["book_ts"][3] += 1
    with pytest.raises(ValueError, match="as-of"):
        book_features(bad, cfg)


def test_rpi_exclusion_leaves_grid_unchanged():
    t, _ = aggregate(prints(65), 0, seconds=65)
    first = trade_proxies(t, CFG, exclude_rpi=False)
    ex = trade_proxies(t, CFG, exclude_rpi=True)
    assert first["tfi_1s"][0] == 1 and ex["tfi_1s"][0] == 0 and t["buy_qty"][0] == 1
    assert first["tfi_5s"][4] == pytest.approx((1 - 2 + 3 - 4 + 5) / 15)
    assert np.isnan(ex["tfi_5s"][:4]).all()


def test_probe_rejects_lookahead_and_vacuous_success():
    x = np.arange(100, dtype=float)
    y = x.copy()
    y[50:] *= 2
    with pytest.raises(ValueError, match="changed prefix"):
        compare_prefix({"leak": np.roll(x, -1)}, {"leak": np.roll(y, -1)}, 50)
    with pytest.raises(ValueError, match="Positive control"):
        compare_prefix({"flat": x}, {"flat": x}, 50)
    x[:50] = np.nan
    with pytest.raises(ValueError, match="all-missing"):
        compare_prefix({"flat": x}, {"flat": y}, 50)
