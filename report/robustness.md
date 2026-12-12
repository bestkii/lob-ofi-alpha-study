# How stable are the August results?

**Retrospective diagnostics on the frozen BTC models.** The one-second forecasts beat a zero return for both assets across all four block lengths. Repricing at 10,000 USDT with 200 ms latency and 2 bp fees per side still gave negative average returns. ETH forecasts were too large relative to realized movements. Reducing the scale using earlier ETH labels improved squared error and preserved within-day correlation.

Read this alongside the [original test](week3-evaluation.md), [timing analysis](quote-timing.md) and [diagnostic plan](../docs/DIAGNOSTICS.md). All outcomes are historical simulations. The follow-ups reuse August observations.

## Does a single date drive the result?

For each length of 1, 3, 5 or 7 days, draw 10,000 circular block resamples of 31 UTC days, using the same day counts for both assets. Recompute ratios in each draw. The range across lengths below uses the smallest 2.5th percentile and largest 97.5th percentile. It is a descriptive envelope of four intervals. Separately, omit each day in turn and recompute the pooled estimate.

| Asset | Horizon | R² (%) | Interval envelope (%) | Leave-one-out R² (%) | Net envelope (bp) | Leave-one-out net (bp) |
|---|---:|---:|---:|---:|---:|---:|
| BTC | 1 s | 11.030 | 10.182 to 12.000 | 10.893 to 11.320 | −3.831 to −3.779 | −3.808 to −3.802 |
| ETH | 1 s | 5.671 | 4.877 to 6.664 | 5.566 to 5.918 | −4.114 to −4.033 | −4.078 to −4.067 |
| BTC | 60 s | 0.762 | 0.538 to 1.045 | 0.724 to 0.823 | −3.585 to −3.380 | −3.501 to −3.446 |
| ETH | 60 s | 0.053 | −0.148 to 0.246 | 0.031 to 0.125 | −4.073 to −3.672 | −3.891 to −3.827 |

August 24 had the largest influence on BTC one-second R². August 22 did on ETH. Across the four paired intervals, the ETH minus BTC one-second R² gap ranged from −6.54 to −4.24 percentage points. Shared dates account for common shocks. The sample covers one month only.

[Uncertainty and influence](results/uncertainty.csv) reports R² as fractions. The original three-day block estimates and both endpoints match for R², daily IC, gross and net outcomes, and equal-fee break-even on both horizons and assets. The ratio of fills to all order attempts is `taken_rate`. This includes depth rejections. The primary study's `fill_rate` uses accepted orders.

## Tail outcomes and liquidation

| Asset | Horizon | Net above zero | Median net (bp) | Mean of worst 1% (bp) | Net after clipping (bp) | Delayed exits overall | Delayed in worst 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 1 s | 0.29% | −4.009 | −7.550 | −3.801 | 0.23% | 5.39% |
| ETH | 1 s | 0.78% | −4.026 | −10.380 | −4.070 | 3.73% | 23.77% |
| BTC | 60 s | 16.71% | −3.503 | −25.218 | −3.448 | 0.42% | 4.50% |
| ETH | 60 s | 30.65% | −3.820 | −44.614 | −3.869 | 7.28% | 17.24% |

[Trade tails](results/tails.csv) use completed fixed-horizon aggressive trades. Tail means use exactly 1% of empirical mass, fractionally weighting the boundary observation. Delay counts use the ceiling of 1% of observations, breaking ties chronologically. Clipping sets values outside the empirical first and 99th percentiles to those percentiles. It makes little difference to one-second mean net losses. Thin exit depth and adverse movement coincide. Their association does not establish that delay caused the whole loss.

## Scale, correlation and the zero benchmark

For forecast p and realized log return y in basis points, let the through-origin slope be β = Σpy / Σp². Expanding the squared error gives

```text
R² versus zero = (Σp² / Σy²) × (2β − 1)
```

Thus a slope below one half gives negative R² even when the signal is positively correlated. In the [calibration table](results/calibration.csv), the all-row and original-trigger slopes were 0.995 and 0.965 for BTC at one second, compared with 0.740 and 0.732 for ETH. The ETH 60-second slope was 0.542 over all rows and 0.423 on the triggered subset. On that subset R² was −0.178%. The three-day block interval for its slope was 0.229 to 0.611. The sign of the population effect remains uncertain.

### A forward-only scale check

For each day from August 8 to 31 use the previous seven completed days to estimate one slope, then multiply that day's fixed forecasts by it. Only the amplitude changes. The original threshold defines each subgroup. No estimator, trading policy or holdout score changes. All estimated multipliers were positive, so each day's Pearson IC is unchanged.

| Asset | Horizon | Frozen R² (%) | Prior BTC scale (%) | Prior own scale (%) | Own minus frozen (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| BTC | 1 s | 10.982 | 10.950 | 10.950 | −0.032 | −0.079 to +0.011 |
| ETH | 1 s | 5.443 | 5.482 | 6.216 | +0.773 | +0.501 to +1.014 |
| BTC | 60 s | 0.768 | 0.803 | 0.803 | +0.035 | −0.004 to +0.070 |
| ETH | 60 s | −0.002 | 0.098 | 0.120 | +0.122 | +0.035 to +0.206 |

[Matched comparisons](results/scale.csv) use three-day circular blocks over 24 evaluation days and condition on the historical scale path. The ETH own-asset variant uses observed ETH labels. Only the original BTC-to-ETH model evaluation tests zero-shot transfer. At 60 seconds on non-overlapping timestamps, the own-scale change was −0.022 pp for BTC and +0.173 pp for ETH. These results motivate a prospective calibration test on a new period.

## How much does timestamp alignment matter?

[Stale inputs](results/stale.csv) compare exact within-day timestamps on 506,927 BTC and 506,926 ETH common rows. Holding the one-second target fixed and using forecasts from five seconds earlier reduced BTC R² from +11.04% to −10.00% and ETH from +5.66% to −12.10%. Daily IC went from 0.328 to 0.030 on BTC and from 0.266 to −0.002 on ETH. This compares a stale forecast to a fresh one. An execution latency test instead moves the trading window.

[Day rotations](results/rotations.csv) align the same UTC slots across all 31 days. Rotating whole predictions or just their signs by 1–30 days left every misaligned one-second R² negative. The largest misaligned one-second daily IC was below 0.007, versus 0.328 and 0.264 when aligned. The rotations use other days including future days. They are falsification checks with dependent observations. They provide neither a live strategy nor a formal p-value.

## Reproduce locally

After the [locked replay](../docs/WEEK3.md), run from the project root.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.diagnostics.robustness
python -m lob_study.diagnostics.controls
```

Daily scale estimates and order-level records stay local. The six linked tables contain aggregates.
