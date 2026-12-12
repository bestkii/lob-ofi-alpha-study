# How much information survives a delayed trade tape?

**A model trained on immediate prints is sensitive to late data.** At an assumed 200 ms delay, training and scoring on equally delayed records recovered much of the loss. The incremental one-second R² relative to the book alone was +0.166 percentage points for BTC and +0.185 pp for ETH in August. These gains depend on a hypothetical availability schedule. Public timestamps cannot establish receipt time, so the original book-only execution study remains unchanged.

All comparisons below reuse inspected samples. June BTC is the only fitting period. July BTC is development data. August BTC and ETH are retrospective tests after the [original holdout](week3-evaluation.md). Paired intervals use 10,000 common circular resamples of three consecutive UTC days at a time. The intervals are pointwise, without a correction for examining many variants. Read the [design and sequence](../docs/TRADE_FLOW.md) for what motivated each check.

## What did the book already explain?

Four models used the same 200 rounds at one second. Each added a group of inputs in the order below. The midpoint baseline for R² is a zero log return. The first change compares to zero.

| Inputs | BTC R² (%) | Change (pp) | 95% interval (pp) | ETH R² (%) | Change (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Price, spread and volatility | 1.101 | +1.101 | +0.865 to +1.323 | −0.759 | −0.759 | −0.993 to −0.543 |
| Add top-queue skew | 10.836 | +9.735 | +9.051 to +10.528 | 5.738 | +6.497 | +5.728 to +7.418 |
| Add level-one flow and imbalance | 10.999 | +0.163 | +0.029 to +0.320 | 5.564 | −0.174 | −0.242 to −0.113 |
| Add deeper levels | 11.030 | +0.031 | −0.083 to +0.129 | 5.671 | +0.107 | +0.063 to +0.154 |

Skew is half the level-one queue imbalance. The [nested results](results/nested.csv) depend on the order of inclusion and capture interactions. The last two groups added little in total on this month.

On BTC only 106,421 of 508,967 one-second observations moved. The full model predicted the direction correctly on 83.53% **of those moving intervals**. On ETH the corresponding numbers were 238,525 of 508,966 and 72.18%. The movement rate is only observable afterward. Ranking absolute predictions to distinguish movement from no movement produced mean daily AUC of 0.736 and 0.653. Neither quantity is an execution win rate.

To reconcile R², split Σp(2y − p) into positive, negative and zero realized returns y, then divide each subtotal by Σy² across all observations. Predictions p incur a squared-error cost whenever prices stay flat. This cost was about 4.62 pp on BTC and 3.32 pp on ETH.

## Hold the model fixed and age only the prints

At every decision time t, the order book remains observable up to t. A hypothetical trade delay d ends each trade window at t − d. Both the short window and the normalizing hour shift. Original static models saw contemporaneous archive-time prints in training. The table shows the model using all prints, relative to its asset's book-only result.

| Assumed delay (ms) | BTC change (pp) | BTC 95% interval | ETH change (pp) | ETH 95% interval |
|---:|---:|---:|---:|---:|
| 0 | +1.168 | +0.715 to +1.535 | +0.563 | +0.149 to +1.111 |
| 50 | +0.558 | +0.156 to +0.878 | −0.047 | −0.450 to +0.481 |
| 100 | +0.100 | −0.177 to +0.334 | −0.444 | −0.778 to −0.023 |
| 150 | −0.378 | −0.534 to −0.225 | −0.660 | −0.889 to −0.391 |
| 200 | −0.657 | −0.798 to −0.543 | −0.878 | −1.057 to −0.700 |
| 1,000 | −1.814 | −2.134 to −1.565 | −1.506 | −1.740 to −1.318 |

[Full static grid](results/trade-clock.csv) includes six horizons, original float-grid and event-based inputs, and non-overlapping targets. The 60 s model was comparatively insensitive to this delay. Its training budget differed from the book model. [Excluding RPI](results/trade-rpi.csv) changed one-second R² at zero delay by +0.021 pp on BTC and −0.209 pp on ETH. This compares separately trained versions. It cannot isolate the effect of a single participant group.

## Train and score with the same availability rule

Use 200 rounds at 1 s and 134 rounds at 60 s, the original book budgets. The new trade features use exact integer quantity sums for both fitting and evaluation. Keep book rows, targets and scaling fixed. The one-second all-print comparison is below.

| Evaluation sample | Book R² | 0 ms fit and score | 0 ms fit, 200 ms score | 200 ms fit and score | Matched gain over book (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| July BTC | 9.751% | 10.965% | 8.828% | 9.878% | +0.127 | +0.034 to +0.252 |
| August BTC | 11.030% | 12.176% | 10.354% | 11.196% | +0.166 | +0.100 to +0.242 |
| August ETH | 5.671% | 6.097% | 4.655% | 5.856% | +0.185 | +0.122 to +0.255 |

At fixed 200 ms evaluation inputs, switching from immediate to delayed training improved one-second R² by 0.842 pp on August BTC and 1.200 pp on ETH. Comparing matched 200 ms with matched zero instead gave −0.980 and −0.241 pp. The two contrasts answer different questions. The remaining incremental value at one second was modest. At 60 s the matched 200 ms change on all rows was −0.026 pp in July BTC, +0.094 pp in August BTC and +0.115 pp in August ETH.

[Refit scores](results/refit.csv) and [paired comparisons](results/refit-pairs.csv) include the 1,000 ms case. The new activity variable compares volume to its trailing expectation with a common-unit ratio. At zero delay the book with imbalance and this relative activity feature reached 12.304% and 6.581% on August BTC and ETH. At 200 ms the values fell to 11.197% and 5.812%. Inspecting these variants gives them no selection rights.

## Why do two immediate models differ?

The original training matrix used floating-point cumulative sums. Switching to exact millionths of a base unit changed 1,550 of the 3,930,704 June trade inputs after float32 conversion. Among them 116 were imbalance cells with an exact numerator of zero. The largest input difference was below 0.00000006. The original training process was reproduced exactly on July before changing any inputs.

With evaluation inputs held fixed, the arithmetic change in training shifted August one-second R² by −0.022 pp on BTC and −0.137 pp on ETH. Restoring only those 116 cells reproduced all the original predictions on July BTC, August BTC and August ETH for the same fixed-point evaluation matrices. This demonstrates sensitivity of the fitted trees near zero. It provides no basis for preferring a roundoff convention by test score.

In contrast, changing only evaluation arithmetic while keeping archived estimators fixed moved 15 BTC and 7 ETH forecasts by more than 10⁻⁹ bp across the two trade models and six horizons. Review the [inference check](results/trade-precision.csv), [training input counts](results/training-inputs.csv) and [refit sensitivity](results/training-arithmetic.csv).

## Local reproduction

Start from the [verified inputs](../docs/WEEK3.md), including the August secondary feature tables, and use the original development environment. The independent input check directly slices 41 timestamps on each of 123 asset-days for three lags and 20 features. All 302,580 sampled values met the float32 tolerance. The full reconstruction reconciled 89,140,565 public prints, covering 2,018,370 eligible decision slots.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.diagnostics.nested
python -m lob_study.diagnostics.trade_clock --jobs 2
python -m lob_study.diagnostics.trade_results
python -m lob_study.diagnostics.availability --jobs 2
python tests/check_trade_inputs.py
python -m lob_study.diagnostics.matched
python -m lob_study.diagnostics.matched_results
python -m lob_study.diagnostics.trade_numeric
```

The [interactive viewer](results/diagnostics.html) uses aggregate tables. No market data, fitted model, order or private configuration is required to view it.
