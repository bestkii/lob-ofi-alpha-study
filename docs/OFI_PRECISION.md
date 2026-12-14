# Numerical stability when fitting with order flow

The previous [implementation check](../report/week3-evaluation.md) kept the trained models fixed and recomputed order-flow inputs in August. This extension asks how much the **June training matrix** matters as well. All outcomes use previously inspected data. No selection, economic optimization or live inference is performed.

Recompute only the 40 order-flow columns from the original one-second grids. Check each valid value is on a millionth-of-a-base-unit grid before integer summation. Require a clean one-hour trailing window, including the decision point. Calculate the median of each level's bid and ask quantity sum in the same units. The two central order statistics may average to a half unit. Keep the original clipping and compare inputs after float32 conversion. Distinguish changes at an exact zero numerator from all other changes. Report missing data as a failure for any retained sample.

Use the frozen 200 and 134 boosting rounds at one and 60 seconds respectively and the same deterministic June fit. Reproduce the archived July and August predictions exactly before interpreting controls. Study four arithmetic variants.

1. Archived inputs for training and prediction.
2. Archived estimator with corrected inputs at prediction time only.
3. Corrected inputs for both training and prediction.
4. As in 3, except restore the archived June values at exactly zero integer numerators. Still use corrected inputs when predicting.

Evaluate July BTC, August BTC and August ETH on their original timestamps, scales and labels. Preserve the original July threshold throughout. Compare R², forecast changes, signed trigger disagreements and daily IC. Use shared three-day calendar blocks with the original seed and 10,000 draws for paired changes within each month. Treat correlated variants as sensitivity checks. A threshold crossing measures instability of the frozen decision rule, without asserting a tradable fill. Preserve all original estimators and reports.
