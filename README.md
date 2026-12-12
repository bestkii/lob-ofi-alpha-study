# LOB Order Flow Imbalance & Short-Horizon Alpha Decay Study

[中文研究总结](report/summary.zh.md) · [August evaluation](report/week3-evaluation.md) · [Order size and liquidity](report/capacity.md)

> **August evaluation complete** · The [frozen study](report/week3-evaluation.md) achieved 11.03% one-second R² on BTC and 5.67% on ETH. At 10,000 USDT with 200 ms delay and 2 bp fees on each side, the simulated mean was −3.804 bp on BTC and −4.074 bp on ETH. These are historical counterfactuals. No live orders were placed.

Start with the [source sample](report/sample-audit.md), [61-day BTC audit](report/btc-development.md) and [July validation](report/week2-validation.md). The [August reproduction guide](docs/WEEK3.md) separates the primary test from [follow-up diagnostics](docs/DIAGNOSTICS.md).

Read the [six-page PDF](report/results/Order-book-study.pdf) or the [Markdown paper](report/lob_ofi_research_report.md). Download the [offline interactive report in Chinese](report/results/august.html) and open it locally. The [reporting guide](docs/WEEK4.md) covers the output files and vector artwork.

![BTC aggressive and passive execution, in basis points per completed trade](report/results/execution.png)

## Follow-up experiments

The [clock and volume analysis](report/quote-timing.md) separates delay from sample selection and checks the size of passive fills. The [stability analysis](report/robustness.md) covers forecast calibration, stale inputs and tail losses. The [sampling study](report/sampling-phase.md) moves the full publication grid. All three use the same August tapes after the initial evaluation. Download the [Chinese diagnostic viewer](report/results/diagnostics.html) and open it offline to compare scenarios.

The [trade information analysis](report/trade-information.md) separates top-queue imbalance from deeper order flow. It also compares stale trade inputs with retraining at the same assumed delay. The trade tape cannot establish receipt time. The trade-based models have no execution or selection role.

The [order size analysis](report/capacity.md) compares 18 sizes per asset against a 100 USDT order. It separates changes in the selected signals from the cost of waiting for sufficient exit depth and consuming multiple price levels.

The [fee sensitivity analysis](report/fee-stability.md) identifies duplicate daily outcomes and evaluates uncertainty across all 4,640 priced fee cases. None of the 139 positive cases paid an exit fee.

The [training clock audit](report/training-clock.md) truncates the input data at 105 cutoffs. The [order flow precision check](report/ofi-precision.md) shows how small differences in the training features can change which signals cross a fixed threshold.

To check the distributed tables using the Python standard library, run the command below from the repository root. It recomputes identities and reconciles values across reports without reading any original quotes, trades or fitted estimators. Replaying the market requires the separate local artifacts described in the reproduction guides.

```powershell
python -I src/lob_study/reporting/summary_check.py
```

## Overview

A 4-week solo quantitative microstructure study investigating:
1. **Predictability & Alpha Half-Life:** Whether multi-level Order Book Imbalance (OFI) and aggressive Trade Flow Imbalance (TFI) predict short-horizon mid-price / micro-price log returns across $h \in \{1\text{s}, 5\text{s}, 10\text{s}, 30\text{s}, 60\text{s}, 300\text{s}\}$.
2. **Marginal Feature Value:** Incremental zero-benchmark out-of-sample $R^2_{\text{OOS}}$ and daily-IC / Newey-West $t$-statistics across a strictly dimensionless feature ablation ladder (`Price/Vol -> +L1 OFI -> +Multi-level OFI -> +TFI -> +GBDT -> +Optional Perp Lead-Lag`).
3. **Execution, Adverse Selection & Capacity:** Attribution of gross alpha vs. spread/depth slippage, latency ($0\text{ms}$–$5\text{s}$), Taker vs. conservative price-through Maker fills, fee tiers ($0$–$10$ bps/side), and trade sizes ($\$100$–$\$200\text{k}$) on Bybit BTC/USDT (Jun–Aug 2025) and zero-shot ETH/USDT (Aug 2025).

See the [data contract](docs/DATA_PIPELINE.md), [development design](docs/WEEK2.md) and [pre-specified holdout protocol](docs/AUGUST_PROTOCOL.md). Only the spot data are used. The optional perpetual lead-lag analysis remains outside this release.

## Quick start without market data

Use Python 3.11+ in a dedicated environment. The study was tested on Python 3.12. To run the synthetic suite and inspect the command line without downloading archives, use the following commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m lob_study.cli --help
```

The [execution summary](report/results/execution.csv), [fee grid](report/results/fees.csv), [calibration table](report/results/deciles.csv) and [paired differences](report/results/paired.csv) can be inspected without installing Python. Model files, per-order records and market data are excluded. The existing local reproduction instructions assume the matching research artifacts. The full pipeline is a separate run from the synthetic tests.

## Local data checks

Run from the repository root on Python 3.11+ with NumPy, PyArrow and PyYAML from `pyproject.toml`. Pytest and Ruff are the configured development tools. The modeling dependencies are unnecessary for these checks. No API key is used.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.cli build-data --sample
python -m lob_study.cli verify-causality
python -m lob_study.cli build-report
python -m pytest -q
python -m pytest -q tests/check_public_sample.py
ruff format --check src tests
ruff check src tests
```

The commands above run offline against the local cache. On a fresh machine, use `python -m lob_study.cli build-data --sample --download` once for the five configured pairs of archives, or `build-data --symbol BTCUSDT --date 2025-06-01 --download` for the single-day prototype. The default test suite needs no cache. The separate public replay suite requires all five partitions and reads the original archives again. An installed package exposes the same commands through `lob-study`.

- `build-data` checks SHA-256 on reuse, builds each UTC day in a staging directory and validates the saved Parquet columns before publishing the partition locally.
- `verify-causality` perturbs raw events only after the cutoff on the first training day. It writes `data/audit/causality.json` after every comparison passes.
- `build-report` verifies the five partitions and produces a Markdown data audit.
- `train-eval --btc-development` runs the locked [June/July protocol](docs/WEEK2.md) against the audited local partitions. No August path is read.
- Exit codes are 0 for success, 1 for recorded quality flags and 2 for rejected inputs or failed checks. Inspect flags before using a partition.

See [the clock and storage contract](docs/DATA_PIPELINE.md) for exclusions, reproducibility and limits.

## Repository Layout

```text
├── configs/study_v2.yaml          # Study parameters, splits, and grids
├── docs/                         # Protocols, reproduction steps and reporting guide
├── src/lob_study/                 # Modular package (ingest, features, models, execution, reporting)
├── tests/                         # Unit, book-integrity, causality, and execution tests
└── report/                        # Research report outputs
```
