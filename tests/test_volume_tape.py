import numpy as np
import pytest

from lob_study.diagnostics.volume_tape import HOUR, WINDOWS, VolumeTape


def prints():
    return {
        "timestamp": HOUR + np.array([-2000, -1000, -999, -500, -500, 0, 1, 200]),
        "size": np.array([7, 10, 6, 1, 2, 5, 23, 180.0]),
        "buy": np.array([1, 1, 0, 1, 1, 0, 1, 0], bool),
        "rpi": np.array([0, 0, 0, 0, 1, 1, 0, 0], bool),
    }


def test_boundaries_and_retail_filter():
    tape = VolumeTape(prints(), 0)
    f = tape.features(np.array([HOUR]), 0)
    assert f["all_tfi_1s"][0] == pytest.approx((3 - 11) / 14)
    assert f["ex_tfi_1s"][0] == pytest.approx((1 - 6) / 7)
    assert f["all_log_intensity_1s"][0] == pytest.approx(
        np.log1p(14) - np.log1p(31 / 3600)
    )
    assert f["ex_log_intensity_1s"][0] == pytest.approx(
        np.log1p(7) - np.log1p(24 / 3600)
    )


def test_future_event_perturbation_including_arrival_lag():
    p = prints()
    t = np.array([HOUR + 100, HOUR + 200, HOUR + 400])
    for delay in (0, 25, 100):
        original = VolumeTape(p, 0).features(t, delay)
        changed = {k: a.copy() for k, a in p.items()}
        changed["size"][changed["timestamp"] > t[0] - delay] *= 9
        amended = VolumeTape(changed, 0).features(t, delay)
        for key in original:
            assert original[key][0] == amended[key][0]
        assert (
            original["all_log_intensity_1s"][-1] != amended["all_log_intensity_1s"][-1]
        )


def test_exact_trailing_windows_with_gaps():
    rng = np.random.default_rng(42)
    t = np.array([HOUR + 5000, HOUR + 30000, HOUR + 100000])
    p = {
        "timestamp": np.sort(rng.integers(1000, HOUR + 40000, 2000)),
        "buy": rng.random(2000) < 0.6,
        "rpi": rng.random(2000) < 0.1,
        "size": rng.integers(1, 1_000_000, 2000) / 1e6,
    }
    tape = VolumeTape(p, 0)
    for lag in [0, 137, 5000]:
        x = tape.features(t, lag)
        for i, cut in enumerate(t - lag):
            for prefix in ("all_", "ex_"):
                visible = (p["timestamp"] <= cut) & ((prefix == "all_") | ~p["rpi"])
                hour = visible & (p["timestamp"] > cut - HOUR)
                mean = p["size"][hour].sum() / 3600
                for w in WINDOWS:
                    inside = visible & (p["timestamp"] > cut - 1000 * w)
                    buy = p["size"][inside & p["buy"]].sum()
                    sell = p["size"][inside & ~p["buy"]].sum()
                    tfi = (buy - sell) / (buy + sell) if buy + sell else 0.0
                    assert x[f"{prefix}tfi_{w}s"][i] == pytest.approx(tfi, abs=1e-12)
                    assert x[f"{prefix}log_intensity_{w}s"][i] == pytest.approx(
                        np.log1p(buy + sell) - np.log1p(w * mean), abs=1e-12
                    )


def test_no_partial_history_or_bad_prints():
    p = prints()
    tape = VolumeTape(p, 0)
    with pytest.raises(ValueError, match="prior hour"):
        tape.features(np.array([HOUR]), 5000)
    with pytest.raises(ValueError, match="prior hour"):
        tape.features(np.array([HOUR]), -100)
    p["size"][0] = 0.0000003
    with pytest.raises(ValueError, match="grid"):
        VolumeTape(p, 0)
