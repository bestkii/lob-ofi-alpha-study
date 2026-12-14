from datetime import date

import pytest

from lob_study.reporting import development as dev


def test_interruption_audit_reconciles_resets_and_trailing_silence():
    end = dev.DAY_MS

    def event(ts, u):
        return {"ts": ts, "data": {"u": u}, "type": "snapshot" if u == 1 else "delta"}

    events = [
        event(end - 10000, 1),
        event(end - 8000, 2),
        event(end - 4000, 1),
        event(end - 3900, 5),
        event(end + 1, 6),
    ]
    result = dev.interruptions(events, 0, 2000)
    assert [e["stale_ms"] for e in result] == [2000, 0, 1900]
    assert [e["recovery"] for e in result] == ["snapshot", "delta", "end_of_file"]
    assert [e["update_id_break"] for e in result] == [False, True, False]


def test_window_union_edges_and_no_double_count():
    windows = dev.merged_windows(
        [(1000, 1000), (500, 600), (610, 700), (0, 1)], 0, 1000, 20
    )
    assert windows == [[0, 21], [480, 720], [980, 999]]
    with pytest.raises(ValueError):
        dev.merged_windows([(10, 9)], 0, 1000, 10)


def test_refuse_subset_first_or_last_held_out_date():
    with pytest.raises(ValueError, match="61"):
        dev.audit(None, None, [("BTCUSDT", date(2025, 6, 1))])
    with pytest.raises(ValueError, match="61"):
        dev.audit(None, None, [("BTCUSDT", date(2025, 8, 1))] * 61)


def test_utc_conversion():
    assert dev.iso(1748918961947) == "2025-06-03T02:49:21.947Z"


def test_only_archive_prints_strictly_between_book_times():
    spans = [{"last_ms": 1, "next_ms": 6}, {"last_ms": 6, "next_ms": 7}]
    dev.annotate_prints(spans, ({"timestamp": t} for t in [1, 1, 2, 3, 3, 6, 7]))
    assert [e["prints_inside"] for e in spans] == [3, 0]


def test_weighted_rpi_not_mean_daily_percentage():
    def day(volume, rpi):
        return {
            "book": {
                name: 0
                for name in (
                    "events",
                    "empty_minutes",
                    "stale_ms",
                    "long_gaps",
                    "invalid_seconds",
                    "crossed",
                    "snapshot_checks",
                    "snapshot_mismatches",
                    "outside_day",
                    "update_id_breaks",
                    "seq_backwards",
                    "negative_latency",
                )
            },
            "inputs": {},
            "outputs": {},
            "reference": {"boundary_matches": None},
            "trades": {
                "events": 2,
                "empty_minutes": 0,
                "volume_base": volume,
                "rpi_volume_base": rpi,
                "rpi_events": int(bool(rpi)),
            },
            "opening_invalid_seconds": 0,
            "review": [],
        }

    info = dev.summarize([day(100, 10), day(900, 0)])
    assert info["rpi_volume_share"] == 0.01 and info["rpi_count_share"] == 0.25
