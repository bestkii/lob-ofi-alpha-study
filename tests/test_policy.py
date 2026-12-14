import numpy as np
import pytest

from lob_study.execution.carry import confirm_exit, split_orders
from lob_study.execution.grid import join_quotes, summarize
from lob_study.execution.liquidity import Book, first_crossings
from lob_study.execution.policy import Window, decisions, net, reservations, select
from lob_study.execution.taker_sim import sweep


def test_next_day_liquidation_bounded_by_first_decision():
    quotes = {"ts": np.array([86399999]), "mid": np.array([4])}
    extra = {
        "ts": np.array([86400200, 86400600, 86400600, 86400700]),
        "mid": np.arange(4),
    }
    assert join_quotes(quotes, extra, 86400600)["mid"].tolist() == [4, 0, 1, 2]
    with pytest.raises(ValueError, match="Overlapping"):
        join_quotes(quotes, quotes, 86400600)
    b = book([0, 1000], [99.0, 103.0], [2, 0.1])
    w = Window(b, signals(b), 1, 0)
    _, stats, miss = summarize({}, w.candidate(200, entry=w.open_market(200)), 1)
    assert stats is None and miss["ts"] == 0 and miss["base"] == 2


def test_carry_into_following_signal_window():
    end = 86400000
    b = book(
        np.array([-1100, -100, 200, 450, 600, 1600]) + end,
        [99.0, 100.0, 101.0, 100.0, 98.0, 97.0],
        [3.0, 0.1, 0.1, 0.1, 3.0, 3.0],
    )
    d = signals(b, np.array([-1100, 200, 450, 600]) + end, [1, 1, 1, 1])
    w = Window(b, d, 1, 0)
    o = select(w.candidate(200, entry=w.open_market(200)))
    assert list(o["ts"] - end) == [-1100, 600]
    confirm_exit(b, o, 0, end + 200)
    left, right = split_orders(o, d["ts"], end)
    assert left["filled"] == 1 and left["overnight"] == 1
    assert right["triggers"] == 3 and right["attempts"] == 1
    o["exit_ms"][0] = end + 1600
    with pytest.raises(ValueError, match="earlier"):
        confirm_exit(b, o, 0, end + 200)


def book(times=(0, 1000, 2000), bids=(99.0, 101.0, 100.0), amounts=None):
    n = len(times)
    quotes = {"ts": np.array(times, dtype=np.int64), "valid": np.ones(n, dtype=bool)}
    for j in range(2):
        quotes[f"bid_px_{j + 1}"] = np.array(bids) - 2 * j
        quotes[f"ask_px_{j + 1}"] = np.array(bids) + 1 + 2 * j
        for prefix in ("bid", "ask"):
            qty = np.ones(n) if amounts is None else np.array(amounts, dtype=float)
            quotes[f"{prefix}_qty_{j + 1}"] = qty * (j + 1)
    return Book(quotes, depth=2)


def signals(b, times=(0,), side=(1.0,), h=1):
    t = np.array(times, dtype=np.int64)
    p = np.array(side)
    return decisions(
        {
            "ts": t,
            "mid": b.midpoint(t),
            "spread": t * 0.0,
            "vol": t * 0.0,
            f"p{h}": p,
            f"trigger{h}": np.abs(p) > 0.5,
        },
        h,
    )


def test_vwap_entry_base_exit_sign_and_fee():
    b = book()
    for sign, q, expected_sale in [
        (1, 151, 101 + 99 * 0.5),
        (-1, 99 + 97 * 0.5, 102 + 104 * 0.5),
    ]:
        w = Window(b, signals(b, side=(sign,)), 1, 0)
        rows = select(w.candidate(q, entry=w.open_market(q)))
        assert rows["base"][0] == pytest.approx(1.5)
        assert rows["entry_price"][0] == pytest.approx(q / 1.5)
        assert rows["exit_price"][0] == pytest.approx(expected_sale / 1.5)
        assert rows["wait_ms"][0] == 0
        expected = sign * (expected_sale - q) - (q + expected_sale) * 2 / 1e4
        assert net(rows["gross_bps"], rows["exit_ratio"], 2, 2)[
            0
        ] * q / 1e4 == pytest.approx(expected)
        assert rows["entry_slip"][0] > 0 and rows["exit_slip"][0] > 0
        assert (
            net(rows["gross_bps"], rows["exit_ratio"], -1, 0)[0]
            == rows["gross_bps"][0] + 1
        )


def test_scalar_sweep_randomized_equivalence():
    rng = np.random.default_rng(4729)
    n = 500
    times = np.arange(n)
    b = book(times, rng.uniform(10, 200, n), rng.uniform(0.01, 2, n))
    signs = rng.choice([-1, 1], size=n)
    ok, base, vwap = b.open_position(signs, times, 75)
    for i, s in enumerate(signs):
        levels = list(zip(b.prices[s][i], b.sizes[s][i]))
        if not ok[i]:
            with pytest.raises(ValueError, match="Insufficient"):
                sweep(levels, "buy" if s > 0 else "sell", 75, 0)
        else:
            actual = sweep(levels, "buy" if s > 0 else "sell", 75, 0)
            assert base[i] == pytest.approx(actual.quantity)
            assert vwap[i] == pytest.approx(actual.vwap)


def test_asof_ties_future_quotes_and_staleness():
    b = book([100, 300, 300, 2301], [99.0, 98.0, 103.0, 110.0])
    x = b.midpoint(np.array([99, 100, 299, 300, 2300, 2301, 4302]))
    np.testing.assert_allclose(x, [np.nan, 99.5, 99.5, 103.5, 103.5, 110.5, np.nan])
    stale = Window(b, signals(b, [100]), 1, 4202)
    row = stale.candidate(50, entry=stale.open_market(50))
    assert not row["accepted"][0] and row["release_ms"][0] == row["post_ms"][0]


def test_reject_partial_entry_and_wait_for_whole_exit():
    b = book(
        [0, 1000, 1100, 1100, 1300],
        [99.0, 103.0, 104.0, 102.0, 101.0],
        [2, 0.1, 2, 0.1, 1],
    )
    w = Window(b, signals(b), 1, 0)
    skipped = w.candidate(650, entry=w.open_market(650))
    assert not skipped["accepted"][0] and skipped["release_ms"][0] == 0
    r = select(w.candidate(200, entry=w.open_market(200)))
    assert r["depth_exit"][0] and not r["gap_exit"][0]
    assert r["wait_ms"][0] == 300 and r["exit_price"][0] == pytest.approx(100)
    b = book([0, 1000], [99.0, 103.0], [2, 0.1])
    w = Window(b, signals(b), 1, 0)
    with pytest.raises(ValueError, match="Unresolved"):
        select(w.candidate(200, entry=w.open_market(200)))


def test_deferred_stale_exit_and_earlier_reversal():
    b = book([0, 1000, 65000], [99.0, 103.0, 101.0])
    w = Window(b, signals(b, [0, 500, 1000], [1, 0, -0.01], 60), 60, 0)
    assert w.reverse[0] == 1000
    r = select(w.candidate(100, entry=w.open_market(100)))
    assert r["gap_exit"][0] and r["exit_ms"][0] == 65000
    r = select(w.candidate(100, entry=w.open_market(100), reverse=True))
    assert not r["gap_exit"][0] and r["exit_ms"][0] == 1000 and r["reversed"][0]


def test_reservation_and_long_only():
    args = np.arange(0, 5), np.array([-1, 1, 1, 1, 1]), np.array([3, 2, 4, 4, 6])
    assert list(reservations(*args)) == [True, False, False, True, True]
    assert list(reservations(*args, long_only=True)) == [False, True, True, False, True]


@pytest.mark.parametrize("direction", [1, -1])
def test_maker_strict_cross_and_trade_proxies(direction):
    # Reflect prices about 99.5 to test both sides with the same path.
    bids = np.array([99.0, 98.0, 97.0, 94.0])
    b = book([0, 150, 500, 1000], bids if direction == 1 else 198 - bids)
    t = np.array([0, 100, 200, 250, 400, 501])
    prices = np.array([93.0, 99.0, 96.0, 97.0, 98.0, 98.0])
    prints = {
        "timestamp": t,
        "buy": np.array([False, False, True, False, False, False]) ^ (direction < 0),
        "price": prices if direction == 1 else 199 - prices,
        "rpi": t == 250,
    }
    w = Window(b, signals(b, side=[direction]), 1, 0)
    cross = w.passive(prints)
    assert [int(x[0]) for x in cross.values()] == [500, 400, 250]
    r = select(w.candidate(100, first=cross["quote"]))
    assert r["fill_ms"][0] == 500 and r["gross_bps"][0] < 0
    assert r["mark1"][0] < 0
    no_hit = first_crossings(b, prints, w.post, np.array([249]), w.side, w.resting)
    assert all(v[0] > 249 for v in no_hit.values())
    r = select(w.candidate(100, first=np.array([501])))
    assert not r["filled"][0] and r["release_ms"][0] == 500
    assert r["opportunity"][0] < 0 and np.isnan(r["gross_bps"][0])
