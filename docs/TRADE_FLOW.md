# Trade-flow timing and feature attribution

## Scope fixed after the August book-only result

The June-fitted LightGBM models and July validation data already exist for the book, the book with all trade-flow proxies, and the book with non-RPI trade-flow proxies. This analysis uses those archived estimators. The 1 s and 60 s book forecasts must match the original release exactly. The remaining horizons and all trade-based variants are exploratory.

The public trade tape has one archive timestamp. It cannot establish when data reached a trading client. An assumed delay shifts the last usable trade back relative to each fixed decision cutoff. It does not change the order-arrival assumption. These forecasts are never passed to the execution engine.

## Comparisons

1. Compare all three original static tree specifications for the six trained horizons on BTC and ETH using the frozen evaluation rows. Keep feature order and volatility normalization fixed. Measure zero-benchmark R², daily Pearson IC and paired loss differences using the same UTC day blocks as the original study.
2. At one and 60 seconds, simulate additional trade delays of 25, 50, 100, 150, 200, 250, 500, 1,000 and 5,000 ms. Use open-left, closed-right windows ending at the shifted cutoff. Shift the complete normalization history as well. Require a full historical hour even for the longest delay and report variants on common slots. Keep all book inputs at the original publication cutoff.
3. Reconstruct zero-delay prints from the event tape against the stored per-second grid and recompute finite-window activity independently. Separate timing sensitivity from floating-point sensitivity at zero. Compare the all-print and non-RPI variants without using their rankings to pick a new strategy.
4. Recreate the July one-second nested book comparisons using the same 200 rounds for all input sets, June BTC fitting only. Match the July evaluation record. Evaluate the resulting cumulative groups on the fixed August rows for BTC and ETH. Compare forecast gains on the same labels and distinguish prediction of nonzero movement from signed returns conditional on movement.

All tests reuse the original time period. The calendar masks and models are fixed for comparison. Later outcomes may define explanatory subgroups. No re-selection, new external data or live orders.

## After inspecting archived-model delay results

The archived one-second trade models lose their incremental advantage under a hypothetical 200 ms delay. This combines the age of the prints, an input distribution shift and different numbers of boosting rounds. A second retrospective comparison will separate these effects as far as the available data permit.

- Use the audited June BTC rows for training only. Keep the book model's tree parameters, 200 rounds at 1 s and 134 at 60 s, fixed across the experiment. Evaluate all July BTC, August BTC and August ETH points on the original book clock. Match the original book-only forecasts before comparing any additions. July is development data, and both evaluation months have been seen.
- Rebuild exact event windows on all 123 asset-days at assumed lags of 0, 200 and 1,000 ms. For all trades and separately excluding RPI, train at each lag and evaluate at all three lags. Compare matching train and evaluation lags to training at zero and testing with the same delayed inputs. Keep both split and round settings constant. Do not infer a real receipt delay from this grid.
- For the one-second model with all prints, compare signed imbalance alone, intensity alone, their combination, and imbalance paired with a unit-invariant activity input. Use matched 0, 200 and 1,000 ms clocks. Contrast the archived log-intensity definition with log(1 + window volume / expected window volume) − log(2), using zero for an empty historical hour. The archived definition subtracts two logs after adding one base unit to each quantity, so rescaling quantities can change the resulting feature.
- Use the same calendar draws for each paired difference. All changes are descriptive. There are no new trading signals, estimators in the original study, selection rights or external downloads.

The zero-delay refit differed slightly from the archived all-print one-second model despite the same round count. Refit on the original June float32 matrix to require exact July reproduction, compare with fixed-point inputs, then restore the originally recorded values only at exact-zero trade imbalance cells. Keep evaluation features fixed for this attribution. This isolates sensitivity to training arithmetic without rewriting the original artifacts.
