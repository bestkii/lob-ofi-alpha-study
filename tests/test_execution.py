import pytest

from lob_study.execution.taker_sim import sweep


def test_ask_sweep_and_exit_cash():
    buy = sweep([(100, 1), (102, 3)], "buy", 151, 10)
    assert buy.quantity == 1.5
    assert buy.vwap == pytest.approx(151 / 1.5)
    assert buy.slippage_bps == pytest.approx(1e4 / 150)
    assert buy.fee == 0.151
    assert buy.cash_delta == -151.151
    sell = sweep([(100, 1), (98, 2)], "sell", 149, 10)
    assert sell.quantity == 1.5
    assert sell.vwap == pytest.approx(149 / 1.5)
    assert sell.slippage_bps == pytest.approx(1e4 / 150)
    assert sell.cash_delta + buy.cash_delta == pytest.approx(-2.30)


def test_exact_depth_no_slippage():
    fill = sweep([(25, 4)], "sell", 100, 0)
    assert fill.quantity == 4 and fill.cash_delta == 100 and fill.slippage_bps == 0


@pytest.mark.parametrize(
    "levels", [[], [(10, 1)], [(10, 1), (9, 5)], [(0, 1)], [(10, -1)]]
)
def test_no_made_up_liquidity(levels):
    with pytest.raises(ValueError):
        sweep(levels, "buy", 20, 2)
