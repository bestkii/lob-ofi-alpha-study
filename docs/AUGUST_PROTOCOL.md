# Frozen August forecast and execution study

This protocol applies to the first model evaluation of August 2025. The original integrity audit covered three August symbol-days. The model, order of columns, scaling, cutoffs and quantile edges were selected before August feature generation. The protocol file and the Week 2 freeze record are separate. The hash check against the input study YAML must pass before any forecast. No parameter fitting or trade-based features are permitted.

## Evaluation population

1. Reconcile both BTCUSDT and ETHUSDT spot archives with the one-second grid using a separate replay engine. Each code path uses its own price maps, sorts or searches and event binning. Never infer packet loss solely from a cross-sequence jump. Reject a day on unexplained divergence. Count invalid quotes, resets and timestamp gaps explicitly.
2. Apply the development rule to each asset. Exclude observed gaps and interruptions with a five-minute buffer on each side. Treat the daily unknown opening as a gap. Use the July five-second phase and require a full 300-second label window before midnight. Build rolling features before applying retrospective masks. Keep this research mask out of the forecasting inputs.
3. Use only the frozen 1 s primary and 60 s reference LightGBM models. Apply the same units and thresholds to both instruments. Use the July signal decile edges even if a resulting bin is empty. Report zero-benchmark R², daily time-series IC, Newey-West statistics, non-overlap sensitivity and validation retention. ETH is an asset-transfer check during the same period.
4. The primary execution scenario is a symmetric hypothetical taker, 10,000 USDT per entry, 200 ms latency, 2 bps per side and fixed horizon. Keep the full grid even if the primary result is negative. Long-only and other fee, size and timing cases are diagnostics. The cost assumptions describe scenarios rather than an actual account. No live orders, inventory borrowing or cash transfers take place.

## Execution clock

At decision time t, use the last update published at or before t. Enter only beyond the frozen absolute cutoff. The first eligible trigger reserves the symbol through its delayed exit. Decisions at the exit instant may start another order after closure. A failed entry releases the reservation at the attempted entry time. No overlapping positions or unobserved intrasecond forecasts. Subsecond delays use the event tape. Timestamp ties select the last quote in archive order. These are exchange publication times with no measured client-network clock.

For aggressive entries, walk up to ten opposite-side levels for the specified quote amount. Reject an incomplete entry. Liquidate exactly the acquired or sold base quantity on the opposite side. Close at t + latency + horizon. The reversal alternative instead closes at the earlier of that time and the next opposite-sign prediction plus latency. Wait until a complete, fresh book is available if the scheduled exit has inadequate depth or invalid quotes. Count those delays, report both all completed and on-time outcomes and fail closed if an open position cannot be resolved. Gross movement is signed simple return on entry notional, in bps. Deduct fees on actual entry and exit turnover. Break-even bps per side equal total gross gains divided by two-sided turnover, in basis points.

## Passive entry proxies

A resting order is posted at the current same-side best quote. Check strictly later observations until half the horizon has elapsed. A mere touch does not count. The publication-clock proxy requires an opposite quote strictly through the posted price. Two secondary proxies additionally accept aggressor prints strictly through the price, first excluding RPI and then allowing all prints. The public print clock cannot demonstrate receipt time. The historical record cannot establish queue position, impact or an actual fill.

Assume a full execution at the posted price on a qualifying event and an aggressive close at posting time plus the original horizon. Markouts measure signed midpoint changes from the fill price. Report unfilled opportunities separately. An unfilled order releases at expiry. Model maker fees on entry and taker fees on exit. Highlight the zero maker and 2 bps taker combination. Treat passive results as scenario evidence only.

## Uncertainty and failure cases

Retain per-day denominators, activity, directional decomposition, adverse selection and capacity rejection rates. Resample paired UTC-day blocks with replacement, including all days on both instruments, and report 95% percentile intervals conditional on this month. Prespecify three-day circular blocks, 10,000 draws, seed 20261212. Slice the primary path by same-asset descriptive spread and volatility terciles. Report the worst five primary episodes and concentration. These retrospective summaries never change eligibility, weights, fees or model choice. Additional follow-up diagnostics must remain clearly labeled.
