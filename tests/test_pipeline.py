"""No public network or exchange credentials are needed for these checks."""

import gzip
import io
import json
import zipfile
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from lob_study.cli import build_parser, main, select_days
from lob_study.ingest import bybit_downloader as download
from lob_study.ingest import pipeline

SYMBOL = "BTCUSDT"
DAY = date(2025, 6, 1)
START = pipeline.midnight(DAY)
CFG = yaml.safe_load(
    (Path(__file__).parents[1] / "configs/study_v2.yaml").read_text(encoding="utf8")
)["data"]
DATA = {**CFG, "top_k_levels": 1}


class Response(io.BytesIO):
    def __init__(self, body, code=200):
        super().__init__(body)
        self.status = code
        self.headers = {"Content-Length": str(len(body))}


def synthetic_book():
    buf = io.BytesIO()
    message = {
        "topic": "orderbook.200.BTCUSDT",
        "ts": START + 500,
        "cts": START + 490,
        "type": "snapshot",
        "data": {
            "s": SYMBOL,
            "u": 59,
            "seq": 950,
            "b": [["99", "2"]],
            "a": [["101", "3"]],
        },
    }
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("book.data", json.dumps(message) + "\n")
    return buf.getvalue()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    def respond(request, timeout):
        if request.full_url.endswith(".zip"):
            return Response(synthetic_book())
        return Response(
            gzip.compress(
                f"id,timestamp,price,volume,side,rpi\n1,{START},99,2,buy,0\n".encode()
            )
        )

    monkeypatch.setattr(download, "urlopen", respond)
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    for key in download.HOSTS:
        download.fetch(tmp_path, DATA["endpoints"], key, SYMBOL, DAY, offline=False)
    monkeypatch.setattr(
        download, "urlopen", lambda *_a, **_kw: pytest.fail("no network")
    )
    return tmp_path


def test_reuse_and_manifest(cache):
    record = pipeline.build_day(cache, DATA, SYMBOL, DAY)
    folder = pipeline.partition(cache, SYMBOL, DAY)
    assert "stale_ms" in record["review"]
    for key, clock in [("trades", "trade_time"), ("book", "ts")]:
        table = pq.ParquetFile(folder / f"{key}.parquet").read()
        assert table.num_rows == 86400
        assert table[clock][0].as_py() == START + 999
        assert table[clock][-1].as_py() == START + 86400000 - 1
    assert pipeline.build_day(cache, DATA, SYMBOL, DAY) == record
    with pytest.raises(ValueError, match="configuration"):
        pipeline.build_day(cache, CFG, SYMBOL, DAY)
    (folder / "trades.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Parquet integrity"):
        pipeline.build_day(cache, DATA, SYMBOL, DAY)


def test_missing_corrupt_and_incomplete(cache):
    with pytest.raises(FileNotFoundError):
        pipeline.build_day(cache, DATA, SYMBOL, date(2025, 6, 2))
    archive = next(cache.rglob("*.zip"))
    orig = archive.read_bytes()
    archive.write_bytes(b"x" + orig[1:])
    with pytest.raises(ValueError, match="Cache integrity"):
        pipeline.build_day(cache, DATA, SYMBOL, DAY)
    archive.unlink()
    with pytest.raises(ValueError, match="Incomplete cache pair"):
        pipeline.build_day(cache, DATA, SYMBOL, DAY)


def test_failed_write_leaves_no_published_day(cache, monkeypatch):
    writer = pipeline.write_table

    def interrupt(path, *args):
        if path.name == "trades.parquet":
            raise OSError("interrupted")
        return writer(path, *args)

    monkeypatch.setattr(pipeline, "write_table", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        pipeline.build_day(cache, DATA, SYMBOL, DAY)
    assert not pipeline.partition(cache, SYMBOL, DAY).exists()
    assert not list(cache.rglob("*.parquet"))


@pytest.mark.parametrize("code", [206, 429])
def test_partial_or_rate_limited_response_never_cached(tmp_path, monkeypatch, code):
    calls = []

    def respond(request, timeout):
        calls.append(request.full_url)
        return Response(b"incomplete", code)

    monkeypatch.setattr(download, "urlopen", respond)
    with pytest.raises(ValueError, match="Incomplete HTTP"):
        pipeline.build_day(tmp_path, DATA, SYMBOL, DAY, offline=False)
    assert len(calls) == 1
    assert not any(f.is_file() for f in tmp_path.rglob("*"))


def test_refuse_bad_clock():
    with pytest.raises(ValueError, match="publication"):
        pipeline.contract({**DATA, "timestamp_alignment": "cts"})


def test_development_window_cannot_reach_holdout():
    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/study_v2.yaml").read_text(
            encoding="utf-8"
        )
    )
    args = build_parser().parse_args(["build-data", "--btc-development"])
    days = select_days(args, cfg)
    assert len(days) == len(set(days)) == 61
    assert all(
        sym == "BTCUSDT" and DAY <= day <= date(2025, 7, 31) for sym, day in days
    )
    cfg["splits"]["btc_val"][-1] = "2025-08-01"
    with pytest.raises(ValueError, match="development splits"):
        select_days(args, cfg)


def test_cli_defaults_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(
        download, "urlopen", lambda *_a, **_kw: pytest.fail("no network")
    )
    base = ["build-data", "--root", str(tmp_path)]
    assert main([*base, "--sample"]) == 2
    assert main([*base, "--symbol", "ETHUSDT", "--date", "2025-06-01"]) == 2
    assert main([*base, "--date", "2025-06-01"]) == 2
    assert main(["train-eval", "--root", str(tmp_path)]) == 2
    assert not list(tmp_path.iterdir())
