# Follow-up diagnostics after the August evaluation

## Scope and interpretation

The static August evaluation and data masks are locked. Its study digest is `a07917d49646240c23d241a983cd373943e31b296e11bd9a70cded5ad1d19276`. Results here are exploratory. The same August observations have already informed the evaluation. There is no further untouched test month in this corpus.

## Numerical and calendar controls

1. Recompute the ten rank flows independently from event price changes, every trailing window, scale, forward label, frozen signal band and trigger. Compare direct floating-point summation with prefix subtraction and a fixed-point alternative. Check that all observed quantities lie on a 0.000001 base-unit lattice before integer arithmetic. Restore the original OFI columns only where the exact numerator is zero to localize changes near tree splits. Preserve the frozen estimators, feature order, volatility scale and thresholds throughout.
2. Restore decisions which were knowable in real time but inside the retrospective gap buffer. Retain complete one-hour histories and the announced daily schedule. Report lost target endpoints separately. Enter and exit from valid quotes, including any need to defer a close. Keep this analysis separate from the original grid.

## Calendar stability, specified after viewing static August results

Reproduce the historical Monday refit window from the study plan as a separate sensitivity check. Use the previous 14 completed UTC days of BTC only, fixed 200 and 134 rounds from the June tuning record for the one-second and 60-second models, and the same publication-time features and volatility normalization. Require every training label to end strictly before the next Monday. Test the July 28 fit against the stored July 28–31 walk-forward forecasts before applying it to August 1–3. Refit on August 4, 11, 18 and 25. Avoid all reselection and keep the July trigger cutoffs. Match static timestamps on BTC and apply each BTC refit to ETH without any ETH fitting. Compare daily paired changes in zero-benchmark R², IC and net aggressive returns. The August rolling estimates incorporate past August labels, unlike the static transfer scores.

## Additional execution diagnostics

The [quote timing and passive size report](../report/quote-timing.md) contains matched results, aggregate downloads, assumptions and the independent cashflow check.

- Estimate latency sensitivity on matched decisions as well as the original feasible sets. Use a continuous quote-clock sweep around the nominal order time. Distinguish the historical last publication from a hypothetical fill deferred to the next publication. Explicitly count selection effects as sizes or timing change. These comparisons condition on later outcomes.
- Check the full-size assumption for passive entries against retrospective public prints beyond the posted price. Distinguish partial quantities and full coverage. The print clock is a benchmark, with no claim of client receipt or queue position.
- Report uncertainty across block lengths, the influence of individual dates, tails and calibration. A finding on these data cannot reopen model or threshold choices.

All computations run locally. No order routing, account balances, external services or new public downloads are needed.

## Sampling phase and target sensitivity

Read the [shifted sampling results](../report/sampling-phase.md) and [robustness checks](../report/robustness.md).

This extension is exploratory and uses the already inspected August tapes. It follows the publication-clock finding. The time grid changes while the June/July BTC model, features, label horizons, scaling rule, thresholds, calendar exclusion rule and execution costs remain fixed.

- Rebuild the one-second book and rank flow from publication events using cutoffs 0, 50, 100, 150, 200, 500 and 750 ms **earlier** than the original millisecond 999. Move the full sequence of cutoffs, including the feature histories and label endpoints. No event after a cutoff can enter its features. Preserve event order inside a millisecond. At offset zero, require exact equality to the original book grid, features as reflected by predictions, triggers and target returns.
- Score both frozen forecasts at the same five-second cadence on each shifted grid. Compare forecast performance and trigger agreement on the intersection of eligible nominal slots across every offset. Each offset has its own forecast origin. This compares nearby tasks on the same calendar. The intersection is a diagnostic filter only.
- Construct the top-of-book size-weighted price from contemporaneous prices and opposite-side quantities. Compare the unchanged forecasts against both midpoint and size-weighted log returns at one and 60 seconds. Record the displacement at both endpoints to separate target effects from signal changes. No refitting.
- Reprice each offset separately using all of its own eligible one-second decisions and the original 10,000 USDT aggressive fixed-horizon policy at 200 ms. Reuse the original fee and depth rules. Report paired three-day block uncertainty, without giving the variants any selection rights.

## Forecast scale and clock controls

The observed ETH slope and 60-second results motivate the following retrospective diagnostics. They cannot replace the held-out measures.

1. Estimate one through-origin multiplier on each rolling seven-day window of completed forecasts and labels. Apply it to the next UTC day. Compare frozen, prior BTC and prior same-asset scales on August 8–31. Use every valid forecast in the fit, with no tuning, intercept, clipping, new features, threshold changes or trading rule. For ETH, using its own prior labels gives up zero-shot status. Report all decisions, the original trigger subset and the separately sampled non-overlap subset. Resampling conditions on the historical multiplier path.
2. Keep the original forecast magnitude at each slot. Replace its sign with the sign at the exact same UTC time on a different day. Also rotate the whole forecast. Use all 30 nonidentity calendar rotations and intersect the available time slots across all 31 days. These are deliberately misaligned controls using other days, including future days. They cannot be traded and do not constitute randomization inference.
3. Compare the original, 5-second-old, 60-second-old and 300-second-old forecasts on timestamps for which every lag exists within the same UTC day. Use timestamp lookup to avoid crossing holes. Compare predictions against the same endpoint pair from the current decision, so this measures the effect of stale input. The 60-second target of the previous five-second forecast overlaps the current target.
