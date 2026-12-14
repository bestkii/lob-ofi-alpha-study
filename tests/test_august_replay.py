import numpy as np
import pytest

from lob_study.execution.tape import (
    compare_book,
    replay_updates,
    verify_changed_sequence,
)
from lob_study.ingest.grid import replay
from lob_study.models.holdout import day_windows, july_bins


def sample():
    for i, t in enumerate((1100, 1200, 1980, 2000, 2000, 5000)):
        yield {
            "type": "snapshot" if i == 0 else "delta",
            "topic": "orderbook.200.BTCUSDT",
            "ts": t,
            "cts": t - 4,
            "data": {
                "s": "BTCUSDT",
                "u": i + 5,
                "seq": i * 4,
                "b": [[90 - k, 3 + i] for k in range(12)],
                "a": [[99 + k, 7 - i] for k in range(12)],
            },
        }
    yield {"type": "snapshot", "ts": 86400050, "data": {"s": "BTCUSDT"}}


def test_event_validation_same_ms_and_gap():
    tape, _, _ = replay_updates(sample(), 0, "BTCUSDT", 6)
    grid, _ = replay(list(sample())[:-1], "BTCUSDT", 0, seconds=6)
    assert compare_book(tape, grid) == 4
    assert grid["bid_qty_1"][2] == 7
    grid["bid_qty_1"][2] += 1
    with pytest.raises(AssertionError):
        compare_book(tape, grid)


def test_fixed_deciles_do_not_rebalance():
    edges = list(range(9))
    assert list(july_bins(np.array([0, 0, 0, 10, -1]), edges)) == [2, 2, 2, 10, 1]


def test_terminal_snapshot_needs_complete_depth_and_matching_next_open():
    bids = [[900 - i, 5] for i in range(200)]
    asks = [[1000 + i, 4] for i in range(200)]
    a = {"type": "snapshot", "data": {"u": 10, "seq": 35, "b": bids, "a": asks}}
    b = {"type": "delta", "data": {"u": 11, "seq": 40, "b": [[900, 7]], "a": []}}
    end = {
        "type": "snapshot",
        "data": {"u": 11, "seq": 50, "b": [[900, 7], *bids[1:]], "a": asks},
    }
    assert verify_changed_sequence([a, b, end], end)["matching_levels"] == 400
    with pytest.raises(ValueError, match="Unverified"):
        verify_changed_sequence([a, b, end], a)
    with pytest.raises(ValueError, match="Missing"):
        verify_changed_sequence([a, b], end)
    b["data"]["b"].append([701, 8])
    with pytest.raises(ValueError, match="depth mismatch"):
        verify_changed_sequence([a, b, end], end)


def test_interruption_buffer_includes_one_second_before_midnight():
    grid = {"ts": np.array([1999, 800000]), "valid": np.array([True, True])}
    windows = day_windows(0, grid, {"breaks_ms": [[700000, 705000]]}, 1300)
    assert windows == [[0, 301299], [400000, 1005000], [86100000, 86399999]]
