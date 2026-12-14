import pytest

from lob_study.ingest.trades import aggregate


def row(i, t, side="buy", volume=3, rpi=0):
    return {
        "id": str(i),
        "timestamp": str(t),
        "price": "100",
        "side": side,
        "volume": str(volume),
        "rpi": str(rpi),
    }


def test_separate_clock_count_vs_volume_boundaries():
    a, report = aggregate(
        [
            row(1, -1),
            row(2, 0),
            row(3, 999, "sell", 6, 1),
            row(4, 1000, volume=1),
            row(5, 2000),
        ],
        0,
        seconds=2,
    )
    assert "ts" not in a and list(a["trade_time"]) == [999, 1999]
    assert list(a["trades"]) == [2, 1] and list(a["rpi_sell_qty"]) == [6, 0]
    assert report["rpi_share_by_volume"] == 0.6
    assert report["rpi_share_by_count"] == 1 / 3
    assert report["outside_day"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        row(2, 2, "other"),
        row(2, 2, rpi=2),
        row(2, 2, volume=-1),
        row(2, 2, volume="nan"),
        row(2, 0),
        row(1, 2),
    ],
)
def test_corrupt_prints(bad):
    with pytest.raises(ValueError):
        aggregate([row(1, 1), bad], 0, seconds=2)
