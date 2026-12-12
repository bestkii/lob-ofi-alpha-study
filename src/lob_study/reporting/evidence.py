"""Package only allowlisted summary files. No raw events, secrets or models."""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

from ..ingest.bybit_downloader import atomic_path, sha256
from ..models.holdout import locked_inputs, read_json
from .august_view import prepare

GUIDE = """# 2025 年 8 月订单簿研究核对指南

建议先打开同批交付的离线 HTML。要回查某个数字，可按以下步骤核对。

1. 在 static/execution.csv 中选择 symbol、h、rule、direction、amount、delay。主情景为 BTCUSDT、1、fixed、symmetric、10000、200。入场和离场各收 2 个基点。
2. 查看 filled、gross_bps、net_bps 与 breakeven_equal_bps。净收益按完成的交易平均，per_attempt_bps 则把放弃或未成交的尝试按零计。1 个基点是 0.01%。每个情景独立模拟，不能把不同情景的收益相加。
3. 在 static/fees.csv 核对其他费率。在 static/daily.csv 核对逐日成交和盈亏。全月均值按每日成交笔数加权。status 为 unresolved 的路径月末仍有敞口，所有费率下的空值都表示无法定价。
4. 在 static/deciles.csv 和 forecast-daily.csv 检查预测。原始样本和模型的分割说明见 docs。diagnostics 内的每周更新、数值与时间筛选检验在查看 8 月结果后进行。
5. inventory 保存公开档案哈希和各日数据量。成交编号每天从 1 重新开始，不能用于证明跨日无漏报。SHA256SUMS.txt 由打包程序对压缩包内其余每个文件生成。

本包包含分析结果及复核说明。可复现研究代码、模型与逐笔行情保存在本地项目中。模拟没有连接账户，也未发出交易指令。
"""


def files(root):
    prepare(root)
    _, protocol, *_ = locked_inputs(root)
    verified = root / "august" / "verified"
    locations = {
        f"static/{name}": verified / name
        for name in [
            "study.json",
            "manifest.json",
            "coverage.csv",
            "daily.csv",
            "deciles.csv",
            "forecast-daily.csv",
            "fees.csv",
            "execution.csv",
            "paired.csv",
            "regimes.csv",
            "worst.csv",
            "settlements.csv",
        ]
    }
    locations.update(
        {
            f"inventory/{name}": root / "audit" / "corpus" / name
            for name in ("summary.json", "daily.csv", "archives.csv")
        }
    )
    locations.update(
        {
            "docs/AUGUST_PROTOCOL.md": Path("docs/AUGUST_PROTOCOL.md"),
            "docs/WEEK3.md": Path("docs/WEEK3.md"),
            "docs/DIAGNOSTICS.md": Path("docs/DIAGNOSTICS.md"),
            "report/week3-evaluation.md": Path("report/week3-evaluation.md"),
            "methods/freeze.yaml": root
            / "week2"
            / "runs"
            / protocol["run_id"]
            / "freeze.yaml",
            "methods/august_protocol.yaml": Path("configs/august_protocol.yaml"),
            "diagnostics/numeric-summary.json": root / "august/numeric/summary.json",
            "diagnostics/numeric-daily.csv": root / "august/numeric/daily.csv",
            "diagnostics/clock.json": root / "august/clock/study.json",
            "diagnostics/weekly-summary.json": root / "diagnostics/weekly/summary.json",
            "diagnostics/weekly-daily.csv": root / "diagnostics/weekly/daily.csv",
            "diagnostics/weekly-manifest.json": root
            / "diagnostics/weekly/manifest.json",
        }
    )
    seen = read_json(root / "audit" / "corpus" / "summary.json")
    if (
        seen["archives"] != 246
        or seen["book_boundaries"] != 121
        or seen["file_local_print_sequences"] != 123
    ):
        raise ValueError("Missing corpus verification")
    return locations


def archive(target, payload):
    if any(
        k.startswith(("/", ".")) or ".." in k or ":" in k or "\\" in k for k in payload
    ):
        raise ValueError("Unsafe archive name")
    sums = "".join(
        f"{hashlib.sha256(payload[k]).hexdigest()}  {k}\n" for k in sorted(payload)
    )
    entries = {**payload, "SHA256SUMS.txt": sums.encode("ascii")}
    with atomic_path(target) as tmp:
        with zipfile.ZipFile(tmp, "w") as z:
            for k, v in sorted(entries.items()):
                z.writestr(zipfile.ZipInfo(k), v, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(tmp) as z:
            if (
                z.testzip()
                or set(z.namelist()) != set(entries)
                or any(z.read(k) != v for k, v in entries.items())
            ):
                raise ValueError("Archive round trip failed")
    return sha256(target)


def package(root, target):
    inputs = {k: path.read_bytes() for k, path in files(root).items()}
    inputs["README.zh.md"] = GUIDE.encode("utf8")
    for k, v in inputs.items():
        txt = v.decode("utf8")
        if any(
            s in txt
            for s in (
                ":\\Users\\",
                ":/Users/",
                "Bearer ",
                "BEGIN PRIVATE KEY",
                "password=",
            )
        ):
            raise ValueError(f"Private content in {k}")
    print(len(inputs) + 1, "members", archive(target, inputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/august/view/BTC-ETH-evidence.zip")
    )
    args = parser.parse_args()
    package(args.root, args.output)
