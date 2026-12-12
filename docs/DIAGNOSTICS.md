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
