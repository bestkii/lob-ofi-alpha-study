import pytest

from lob_study.reporting.august_view import parse_number, render, summary_only, verify


def test_offline_payload_escaping():
    out = render("const raw=/*DATASET*/", {"text": "</script>"})
    assert "</script>" not in out and "u003c" in out
    with pytest.raises(ValueError):
        render("/*DATASET*//*DATASET*/", {})
    with pytest.raises(ValueError):
        verify([], [])


def test_missing_is_not_zero():
    assert parse_number("") is None
    assert parse_number("0") == 0
    assert parse_number("-2.5") == -2.5
    with pytest.raises(ValueError):
        parse_number("inf")


def test_repository_export_omits_individual_market_observations():
    source = {
        k: []
        for k in (
            "forecasts",
            "anchors",
            "coverage",
            "keys",
            "paths",
            "daily",
            "numeric",
            "calendar",
            "clock",
        )
    }
    source["episodes"] = [
        {
            "symbol": s,
            "entry_price": 1234567,
            "post_signed_trade_share": -1.0,
            "net_bps": -3.0,
            "mid_move_bps": 1.0,
            "wait_ms": 0,
        }
        for s in ("BTCUSDT", "ETHUSDT")
        for _ in range(5)
    ]
    source["unresolved"] = [{"fill_ms": 3456}]
    source["settlements"] = [{"base": 1.0}]
    release = summary_only(source)
    assert not set(release).intersection({"episodes", "unresolved", "settlements"})
    assert "entry_price" not in str(release)
    assert all(t["n"] == t["adverse"] == 5 for t in release["tails"])
