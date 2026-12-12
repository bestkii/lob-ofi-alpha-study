# Small arithmetic differences can change a fitted book model

Changing only order-flow arithmetic at inference preserved every one-second trigger in July and August. Changing the June fit as well moved **1,687 BTC and 9,869 ETH** one-second decisions across the original trigger threshold in August. The impact on aggregate R² was small. These two statements concern different measures of reproducibility.

All variants reuse previously examined samples. We kept the [original August study](week3-evaluation.md) unchanged and used the [same training budget and thresholds](../docs/OFI_PRECISION.md). There was no retuning or new execution study.

## Which inputs moved?

Reconstruct the 40 order-flow columns in millionths of a base unit using the one-second grids. Check each contributing quantity against the integer grid first. Sum signed flow in integers, compute the trailing median of combined depth in the same units, and compare clipped ratios after float32 conversion. The other 12 predictors, labels and volatility scale stay fixed. “At zero” means that the exact signed flow in the window sums to zero.

| Calendar | Inputs | Changed | At zero | Largest absolute change |
|---|---:|---:|---:|---:|
| June BTC | 19,653,520 | 10,516 | 9,643 | 2.38 × 10⁻⁷ |
| July BTC | 20,363,960 | 10,509 | 9,698 | 1.19 × 10⁻⁷ |
| August BTC | 20,358,680 | 8,946 | 8,275 | 2.38 × 10⁻⁷ |
| August ETH | 20,358,640 | 1,983 | 1,387 | 4.77 × 10⁻⁷ |

An independent direct-window implementation used scalar integer sums and a separate median calculation for all 31,954 changed inputs and 14,757 additional controls. All comparisons matched after float32 conversion. The [input table](results/ofi-inputs.csv) breaks down these counts by level and window.

## Fit and evaluation sensitivity

First refit the original 200-round one-second and 134-round 60-second models on the archived June matrix. Both reproduced the stored forecasts exactly on July BTC, August BTC and August ETH. Updating only the prediction inputs changed seven BTC and two ETH trigger states at 60 seconds in August. No one-second trigger changed. This agrees with the earlier event-level arithmetic check.

Next use integer-aggregated inputs in both fitting and evaluation. Net trigger changes can be small even when the set of decisions changes appreciably. The table compares this variant with the original. Each row uses the same timestamps. “Lost” and “Added” are counts of signed triggers. No continuously active signal flipped direction in this comparison.

| Calendar | Horizon | Original R² (%) | Refit R² (%) | Change (pp) | Paired 95% interval (pp) | Lost | Added |
|---|---:|---:|---:|---:|---:|---:|---:|
| July BTC | 1 s | 9.7514 | 9.7484 | −0.0030 | −0.0109 to +0.0053 | 737 | 797 |
| August BTC | 1 s | 11.0299 | 11.0323 | +0.0024 | −0.0125 to +0.0213 | 824 | 863 |
| August ETH | 1 s | 5.6708 | 5.7285 | +0.0577 | +0.0365 to +0.0772 | 3,960 | 5,909 |
| July BTC | 60 s | 0.7144 | 0.7126 | −0.0018 | −0.0367 to +0.0233 | 6,436 | 5,205 |
| August BTC | 60 s | 0.7615 | 0.7446 | −0.0169 | −0.0422 to +0.0062 | 7,151 | 5,005 |
| August ETH | 60 s | 0.0529 | 0.0371 | −0.0157 | −0.0414 to +0.0082 | 7,573 | 17,542 |

The BTC one-second trigger count rose by just 39 in August because 824 removals offset most of 863 additions. The ETH count rose by 1,949. These comparisons keep the original BTC cutoff in force. July BTC was the threshold-selection sample. Paired intervals resample three-day circular blocks 10,000 times, conditional on the examined month. No adjustment is made for examining multiple numerical variants.

## Isolating the training effect

Keep the integer evaluation inputs fixed. Restore archived June values only where the exact order-flow input is zero. Leave the other 873 changed June inputs in place. The resulting refit reproduced **every prediction** from the original estimator on integer evaluation inputs at both horizons across all three periods. This localizes the observed refit sensitivity to the zero-valued subset under the current deterministic training setup. It does not establish which individual tree splits caused the change.

For reproduction, preserve the summation convention along with the feature names, software versions, fitted estimators and signal thresholds. A stable headline score does not guarantee identical decisions. No profitability inference follows from this [forecast comparison](results/ofi-precision.csv).

## Reproduce

Use the same local [verified secondary feature tables](../docs/WEEK3.md) as the other post-evaluation diagnostics. The first command creates a local change ledger. Pandas is an optional rolling-median accelerator. The built-in project median is the fallback. The second command checks changed inputs directly. The third command refits in memory and writes aggregate results to `data/diagnostics/ofi_grid/`.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.diagnostics.ofi_grid --workers 3
python tests/check_ofi_refit.py
python -m lob_study.diagnostics.ofi_refit
```
