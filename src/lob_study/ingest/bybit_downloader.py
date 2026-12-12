"""Fetch immutable daily spot archives serially. No authenticated endpoints."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
import time
import zipfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

HOSTS = {"spot_ob200": "quote-saver.bycsi.com", "spot_trades": "public.bybit.com"}


@contextmanager
def atomic_path(path: Path):
    """Publish only closed, complete files, including on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, suffix=".part"
    ) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, record):
    with atomic_path(path) as tmp:
        tmp.write_text(
            json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def book_member(archive):
    names = [f for f in archive.infolist() if not f.is_dir()]
    if len(names) != 1 or not names[0].filename.endswith(".data"):
        raise ValueError("Expected a single .data member in the order book ZIP")
    return names[0]


def fetch(
    root: Path, endpoints: dict, kind: str, symbol: str, day: date, *, offline: bool
):
    if symbol not in {"BTCUSDT", "ETHUSDT"}:
        raise ValueError("Unsupported symbol")
    url = endpoints[kind].format(symbol=symbol, date=day.isoformat())
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.netloc != HOSTS[kind]
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Expected a public Bybit archive URL")
    target = root / "raw_cache" / symbol / Path(parts.path).name
    meta = target.with_name(target.name + ".json")
    if target.exists() or meta.exists():
        if not (meta.is_file() and target.is_file()):
            raise ValueError(f"Incomplete cache pair: {target.name}")
        record = json.loads(meta.read_text(encoding="utf-8"))
        if (
            record["url"] != url
            or target.stat().st_size != record["bytes"]
            or sha256(target) != record["sha256"]
        ):
            raise ValueError(f"Cache integrity failure: {target.name}")
        return target, record
    if offline:
        raise FileNotFoundError(f"Missing cached archive: {target.name}")
    request = Request(
        url,
        headers={
            "User-Agent": "lob-ofi-alpha-study/0.1",
            "Accept-Encoding": "identity",
        },
    )
    with atomic_path(target) as tmp:
        with urlopen(request, timeout=90) as response, tmp.open("wb") as f:
            if response.status != 200 or response.headers.get("Content-Range"):
                raise ValueError(f"Incomplete HTTP response for {target.name}")
            while chunk := response.read(1024 * 1024):
                f.write(chunk)
            size = f.tell()
            if size == 0 or int(response.headers.get("Content-Length", size)) != size:
                raise ValueError(f"Truncated download for {target.name}")
        if kind == "spot_ob200":
            with zipfile.ZipFile(tmp) as z:
                book_member(z)
                if z.testzip() is not None:
                    raise ValueError("Order book ZIP checksum failed")
        else:
            with gzip.open(tmp) as csv:
                while csv.read(1024 * 1024):
                    pass  # read through the gzip trailer to validate its CRC
        record = {"url": url, "bytes": size, "sha256": sha256(tmp)}
    write_json(meta, record)
    time.sleep(3.1)
    return target, record
