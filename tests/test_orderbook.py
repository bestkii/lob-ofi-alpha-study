from copy import deepcopy

import numpy as np
import pytest

from lob_study.ingest.grid import replay
from lob_study.ingest.orderbook import OrderBook

SYMBOL = "BTCUSDT"


def tick(t, u, bids=(), asks=(), *, snapshot=False, seq=None):
    return {
        "topic": f"orderbook.200.{SYMBOL}",
        "ts": t,
        "cts": t - 17,
        "type": "snapshot" if snapshot else "delta",
        "data": {
            "s": SYMBOL,
            "u": u,
            "seq": 100 * u if seq is None else seq,
            "b": bids,
            "a": asks,
        },
    }


def initial():
    return tick(0, 11, [(99, 2), (98, 5), (97, 8)], [(101, 4), (102, 6)], snapshot=True)


def test_replace_delete_promote_and_reset():
    book = OrderBook(SYMBOL, 2)
    first = book.apply(initial())
    second = book.apply(tick(200, 12, [(99, 0), (98, 7), (95, 0)], [(100, 12)]))
    assert first.bids == [(99, 2), (98, 5)]
    assert second.bids == [(98, 7), (97, 8)]
    assert second.asks == [(100, 12), (101, 4)]
    third = book.apply(tick(300, 1, [(80, 1)], [(120, 2)], snapshot=True))
    assert third.trusted and third.bids == [(80, 1)] and third.asks == [(120, 2)]


def test_unknown_chain_gap_and_reset():
    msgs = [
        tick(1, 10, [(98, 1)], [(100, 2)]),
        initial(),
        tick(1050, 14),
        tick(2090, 15),
        tick(3999, 1, [(1, 1)], [(2, 2)], snapshot=True),
    ]
    msgs[1]["ts"] = 1000
    a, audit = replay(msgs, SYMBOL, 0, seconds=4, depth=1)
    assert list(a["valid"]) == [False, False, False, True]
    assert audit["update_id_breaks"] == 1 and audit["untrusted"] == 3
    assert audit["seq_jumps"] == 2
    assert np.isnan(a["ofi_1"]).all()


def test_ts_cutoffs_event_flow_and_staleness():
    msgs = [
        initial(),
        tick(999, 12, [(99, 4)]),
        tick(1000, 13, [(100, 3)]),
        tick(1999, 14, [(100, 2)], [(101, 2)]),
        tick(5100, 15, [(100, 0)]),
    ]
    a, audit = replay(msgs, SYMBOL, 0, seconds=6, depth=1)
    assert list(a["book_ts"]) == [999, 1999, 1999, 1999, 1999, 5100]
    assert a["bid_px_1"][0] == 99
    assert a["ofi_1"][1] == 3 - 1 + 2
    assert list(a["valid"]) == [True, True, True, True, False, True]
    assert np.isnan(a["ofi_1"][5]) and np.isnan(a["bid_px_1"][4])
    assert audit["stale_ms"] == 1101 and audit["long_gaps"] == 1


def test_day_tail_is_audit_only_and_detects_mismatch():
    after = tick(1000, 12, [(100, 1)])
    close = tick(
        1000,
        12,
        [(100, 1), (99, 2), (98, 5), (97, 8)],
        [(101, 4), (102, 6)],
        snapshot=True,
    )
    for changed in (False, True):
        check = deepcopy(close)
        if changed:
            check["data"]["b"][-1] = (97, 9)
        a, audit = replay([initial(), after, check], SYMBOL, 0, seconds=1, depth=1)
        assert audit["snapshot_checks"] == 1 and audit["snapshot_mismatches"] == changed
        assert audit["outside_day"] == 2 and a["bid_px_1"][0] == 99


def test_crossed_and_sequence_regression():
    a, audit = replay(
        [initial(), tick(1100, 12, [(101, 2)]), tick(2400, 13, [(101, 0)], seq=1100)],
        SYMBOL,
        0,
        seconds=3,
        depth=1,
    )
    assert audit["crossed"] == 1 and audit["seq_backwards"] == 1
    assert list(a["valid"]) == [True, False, False]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1])
def test_malformed_levels(bad):
    with pytest.raises(ValueError):
        replay([initial(), tick(50, 12, [(99, bad)])], SYMBOL, 0, seconds=1, depth=1)


def test_timestamp_regression_and_wrong_symbol():
    with pytest.raises(ValueError, match="backwards"):
        replay([initial(), tick(450, 12), tick(440, 13)], SYMBOL, 0, seconds=1, depth=1)
    with pytest.raises(ValueError, match="symbol"):
        replay([initial()], "ETHUSDT", 0, seconds=1, depth=1)
