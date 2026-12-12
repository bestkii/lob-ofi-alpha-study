# How much does sampling time matter?

The one-second forecasts retained positive R² across all seven tested sampling times for both assets. Moving the grid by 750 ms changed more than half the original signals on each asset. After fees all 14 aggressive scenarios lost money. The timestamp sensitivity is informative even when the economic conclusion stays the same.

This is an **exploratory comparison** after inspecting August and discovering a [change in publication timing](quote-timing.md). The original [holdout result](week3-evaluation.md) remains the reference. The repeated rows across these experiments are dependent.

## Results

Move the one-second grid and the five-second decision clock earlier by the amount shown, including the features and forward endpoints. Zero reproduces the original decision cutoff at millisecond 999. The table shows one-second zero-benchmark R² and the share of original triggers that still fire in the same direction. Net outcomes are bp per completed trade at 10,000 USDT with a 200 ms delay and 2 bp per aggressive leg.

| Earlier (ms) | BTC R² | BTC retained | BTC net (bp) | ETH R² | ETH retained | ETH net (bp) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.030% | 100.0% | −3.804 | 5.671% | 100.0% | −4.074 |
| 50 | 11.209% | 89.5% | −3.802 | 5.671% | 100.0% | −4.074 |
| 100 | 11.209% | 89.5% | −3.802 | 5.711% | 83.2% | −4.069 |
| 150 | 11.209% | 89.5% | −3.802 | 5.711% | 83.2% | −4.069 |
| 200 | 11.250% | 67.0% | −3.808 | 5.856% | 73.7% | −4.072 |
| 500 | 11.914% | 51.0% | −3.810 | 6.519% | 57.1% | −4.074 |
| 750 | 12.014% | 42.5% | −3.813 | 6.068% | 49.9% | −4.082 |

On BTC the 750 ms shift changed R² by +0.984 percentage points (paired 95% interval +0.475 to +1.462). Net returns moved by −0.009 bp (−0.017 to −0.001). On ETH the 500 ms shift changed R² by +0.848 pp (+0.255 to +1.369) with a net change close to zero (−0.006 to +0.005 bp). These pointwise intervals use 10,000 common circular draws in three-day blocks. They do not adjust for inspecting several offsets. No offset has been selected.

[Forecast outcomes](results/phase-scores.csv) use 508,966 common nominal clock positions per asset. The intersection loses one original BTC row. Each shifted prediction concerns its own future interval. [Execution outcomes](results/phase-execution.csv) use each offset's own eligible decisions, inventory reservations, depth and actual exit schedule. Matching days does not imply matching trades.

## Alternative target

The size-weighted best price is (ask × bid size + bid × ask size) / (bid size + ask size). Apply each frozen forecast directly to log returns on this price. At the original grid, the one-second R² was 10.873% for BTC and 5.351% for ETH. Using only the current displacement of this price from midpoint to predict the midpoint return gave 0.304% and 0.377%. The latter is an unscaled mechanical benchmark. The learned model already sees a normalized form of this imbalance.

The 60-second BTC midpoint R² range across phases was 0.761% to 0.774%. ETH was much weaker at 0.008% to 0.053%. These values and the weighted-price scores are forecasts evaluated against alternative targets. A target price is not directly executable.

## Checks and reproduction

Start with the [verified August artifacts](../docs/WEEK3.md). Rebuild the full history of event-level order flow, rolling inputs, predictions and labels, preserving publication order even when two updates share a millisecond. The zero-shift run compares every stored grid column and all forecast outputs exactly. The independent check uses event-time lookup directly for both price endpoints and a scalar depth walk for entries and exits.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.diagnostics.phase --jobs 2
python -m lob_study.diagnostics.phase_results
python tests/check_shifted_targets.py --jobs 2
```

Across 434 asset-day-offset cases the independent check matched 7,125,530 rows, 1,898,950 attempts and 1,535,655 completed trades. All caches stay local.

The [offline diagnostic viewer](results/diagnostics.html) uses the aggregate tables only. To rebuild from a research-branch checkout, use the commands below. No archive download is required.

```powershell
python -I src/lob_study/reporting/summary_check.py
$env:PYTHONPATH = "src"
python -m lob_study.reporting.diagnostic_view
```
