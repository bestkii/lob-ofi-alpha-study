import numpy as np
import pytest

from lob_study.diagnostics.passive import partial_path, support, volume
from lob_study.execution.liquidity import Book
from lob_study.execution.policy import Window, decisions, select


def tape():
    return {
        "timestamp": np.array([0, 1, 25, 26, 101, 200, 301, 400, 476, 500, 501]),
        "price": np.array([99, 100, 99, 99, 99, 99, 99, 99, 99, 99, 99]),
        "buy": np.array([False] * 5 + [True] + [False] * 5),
        "rpi": np.array([False] * 6 + [True] + [False] * 4),
        "size": 2.0 ** np.arange(11),
    }


@pytest.mark.parametrize("side", [1, -1])
def test_strict_trade_through_boundaries_and_participant(side):
    p = tape()
    if side < 0:
        p["price"] = 200 - p["price"]
        p["buy"] = ~p["buy"]
    q = volume(p, np.array([0]), np.array([500]), np.array([side]), np.array([100.0]))
    assert q["non_rpi"][0] == 4 + 8 + 16 + 128 + 256 + 512
    assert q["all"][0] == q["non_rpi"][0] + 64
    assert q["trim25"][0] == 8 + 16 + 128
    assert q["trim100"][0] == 16 + 128
    p["size"][1] = -1
    with pytest.raises(ValueError, match="prints"):
        volume(p, np.array([0]), np.array([500]), np.array([side]), np.array([100.0]))


def example():
    ts = np.arange(0, 7000, 500)
    b = np.full(len(ts), 100.0)
    b[1::4] = 98
    b[2::4] = 99
    book = Book(
        {
            "ts": ts,
            "valid": np.ones(len(ts), bool),
            "ask_px_1": b + 1,
            "bid_px_1": b,
            "bid_qty_1": np.full(len(ts), 200),
            "ask_qty_1": np.full(len(ts), 200),
        },
        1,
    )
    t = np.arange(0, 6000, 2000)
    d = decisions(
        {
            "ts": t,
            "mid": book.midpoint(t),
            "vol": np.ones(3),
            "spread": np.ones(3),
            "p1": np.ones(3),
            "trigger1": np.ones(3, bool),
        },
        1,
    )
    return Window(book, d, 1, 0)


def test_size_weighted_partial_depth_and_turnover():
    w = example()
    row = partial_path(w, np.array([0, 25, 160]))
    assert (row["attempts"], row["fills"], row["full"]) == (3, 2, 1)
    assert row["size"] == row["long_size"] == 1.25
    assert row["gross"] == pytest.approx(-100 * 1.25)
    assert row["net"] == pytest.approx((-100 - 2 * 0.99) * 1.25)
    assert partial_path(w, np.zeros(3))["net"] == 0
    with pytest.raises(ValueError, match="volume"):
        partial_path(w, np.array([0, -1, 120]))


def test_quote_through_without_trade_does_not_imply_volume():
    w = example()
    first = w.post + 500
    original = select(w.candidate(10000, first=first))
    n = np.array([0, 40, 110])
    vols = {"non_rpi": n, "all": n + 100, "trim25": n, "trim100": n}
    row = support(w, np.ones(3, bool), vols, original, "quote")
    assert [row[k] for k in ("none", "partial", "full")] == [1, 1, 1]
    assert row["full_all"] == 3 and row["quote_only"] == 1
    assert row["total_share"] == 1.4
    with pytest.raises(AssertionError):
        support(w, np.zeros(3, bool), vols, original, "quote")


def test_reservations_change_with_actual_size():
    w = example()
    w.signals["ts"][1] = 600
    w.post[1] = 600
    w.expiry[1] = 1100
    w.fixed[1] = 1600
    assert partial_path(w, np.array([0, 100, 100]))["attempts"] == 3
    assert partial_path(w, np.array([1, 100, 100]))["attempts"] == 2
