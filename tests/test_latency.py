import numpy as np
import pytest

from lob_study.diagnostics.latency import ANCHOR, after, replay, sufficient, summarize
from lob_study.execution.liquidity import Book
from lob_study.execution.policy import UnresolvedExit


def market(ts, ask, sizes=None):
    qty = np.full(len(ts), 500.0) if sizes is None else np.array(sizes)
    return Book(
        {
            "ts": np.array(ts),
            "valid": np.ones(len(ts), bool),
            "ask_px_1": np.array(ask, float),
            "bid_px_1": np.array(ask, float) - 1,
            "ask_qty_1": qty,
            "bid_qty_1": qty,
        },
        depth=1,
    )


def signals(*times):
    return {"ts": np.array(times), "side": np.ones(len(times), int)}


def test_next_pricing_uses_strictly_later_millisecond_and_final_update():
    book = market([0, 10, 10, 1000, 1040, 1040], [100, 101, 102, 104, 106, 109])
    d = signals(0)
    prev = replay(book, d, 0, "asof")
    following = replay(book, d, 0, "next")
    assert prev["gross"][0] == pytest.approx(300)
    assert following["gross"][0] == pytest.approx(1e4 * (108 / 102 - 1))
    assert following["duration_ms"][0] == 1030
    assert following["postponed_ms"][0] == 10
    assert following["updates"][0] == 2
    np.testing.assert_array_equal(after(book, np.array([9, 10])), [10, 1000])
    with pytest.raises(ValueError, match="unavailable"):
        after(book, np.array([1040]))


def test_no_entry_if_first_update_is_at_deadline():
    b = market([0, 1000, 1005], [100, 103, 105])
    case = replay(b, signals(0), 0, "next")
    assert case["attempted"][0] and not case["done"][0]


def test_failed_exit_reserves_future_decisions():
    book = market(
        [0, 1000, 2000, 2200, 3000, 4200], [100] * 6, [300, 10, 10, 300, 300, 300]
    )
    case = replay(book, signals(0, 2000, 3000), 0, "asof")
    assert case["attempted"].tolist() == [True, False, True]
    assert case["on_time"].tolist() == [False, False, True]
    assert case["duration_ms"][0] == 2200
    book = market([0, 1000], [100, 100], [300, 10])
    with pytest.raises(UnresolvedExit):
        replay(book, signals(0), 0, "asof")


def test_composition_identity_and_shared_denominator():
    def result(net, done, late):
        filled = np.array(done, bool)
        return {
            "net": np.array(net, dtype=float),
            "gross": np.array(net) + 4,
            "entry_age_ms": np.zeros(4),
            "postponed_ms": np.zeros(4),
            "duration_ms": np.ones(4) * 1000,
            "updates": np.ones(4),
            "attempted": np.ones(4, bool),
            "done": filled,
            "on_time": filled & ~np.array(late, bool),
        }

    base = result([1, 2, 50, 0], [1, 1, 1, 0], [0, 0, 0, 0])
    test = result([5, 9, 0, -1], [1, 1, 0, 1], [0, 1, 0, 0])
    daily = sufficient({ANCHOR: base, ("next", 0): test}, np.ones(4, bool))
    anchor, compare = summarize([{"rows": daily}], np.ones((25, 1)))
    assert compare["paired"] == 2 and compare["common"] == 1
    assert compare["paired_delta_bps"] == 5.5
    assert compare["common_net_bps"] == 5
    assert compare["net_bps"] - anchor["net_bps"] == pytest.approx(
        compare["composition_bps"] + compare["paired_delta_bps"]
    )
    assert compare["band_lo"] == compare["band_hi"] == 5.5
    assert anchor["band_lo"] == anchor["band_hi"] == 0
