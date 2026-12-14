# August 2025 | From midpoint predictions to execution

**Finding.** The frozen BTC model retained predictive power in August. At 10,000 USDT and 200 ms, the BTC one-second strategy earned 0.196 basis points per completed round trip before fees. It lost 3.804 bp after charging 2 bp on each side. The same model applied to ETH lost 0.074 bp before fees and 4.074 bp after them. These are historical counterfactuals with a symmetric inventory assumption.

## Scope and audit

The [protocol](../docs/AUGUST_PROTOCOL.md) was fixed before August scoring. Three August symbol-days had been read for source integrity. Model fitting, validation, threshold selection and decile definition used June and July BTC only. Source identifiers, serialized estimators and column order were checked on reload. The 52 inputs use book publications. Trades enter only as secondary diagnostics.

The full corpus includes 123 symbol-days, 246 archives (10.799 GB), 52,982,029 book events and 89,140,565 public prints. One-second grids use 2.035 GB and August event tapes 2.198 GB in decimal units. The 121 adjacent book handoffs matched, including July 31 to August 1. All 123 print files are internally numbered from 1 to their row counts. These IDs cannot certify cross-file completeness. All 121 adjacent trade files passed chronological ordering. There were 17 intervals over 2 seconds, 217.388 seconds of stale time, one minute without a book event and zero empty print minutes.

The August replay reconciled 26,714,045 quotes and 47,864,690 prints. Both assets had four long intervals over August 12, 21 and 30. Excess stale time was 19.461 seconds on BTC and 20.124 seconds on ETH. On August 23 the terminal ETH snapshot repeated the update ID with a different cross-sequence. The verifier checked all 400 levels against the preceding reconstruction, as well as exact equality with the next opening message. The warning remains on the source manifest.

## Sealed forecast evaluation

Each model was fitted to predict its own horizon. R² is relative to zero. IC is the equally weighted mean of within-day Pearson correlations. The paired uncertainty procedure resamples 31 UTC days in circular blocks of three, 10,000 times with a common draw across assets. Intervals are conditional on August.

| Asset | Horizon | Rows | R² (%) | 95% interval (%) | Non-overlap R² (%) | Daily IC | IC IR | IC HAC t | Loss gain HAC t | R² / July BTC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC | 1 s | 508,967 | 11.030 | 10.204 to 12.000 | 11.030 | .328 | 8.63 | 44.51 | 53.10 | 1.131 |
| BTC | 60 s | 508,967 | 0.762 | 0.558 to 1.027 | 0.921 | .109 | 2.72 | 15.35 | 11.39 | 1.066 |
| ETH | 1 s | 508,966 | 5.671 | 4.907 to 6.544 | 5.671 | .266 | 8.32 | 40.50 | 36.86 | 0.582 |
| ETH | 60 s | 508,966 | 0.053 | −0.148 to 0.244 | 0.008 | .052 | 1.87 | 10.92 | 0.78 | 0.074 |

The ETH 60-second signal has positive correlation but little reliable squared-error gain. For the one-second prediction, ETH minus BTC R² is −5.36 percentage points (95% paired interval −6.46 to −4.31). This measures transfer in one common market month. Both instruments had positive one-second R² on 31 days out of 31. At 60 seconds, BTC and ETH had 30 and 24 positive days respectively. The 5-second sampling grid already separates one-second labels. The 60-second non-overlap subset has 42,413 BTC and 42,414 ETH observations. Daily IC inference uses three daily lags. The squared-loss comparison uses 1 and 12 five-second lags respectively.

With July bin edges held fixed, the lowest and highest groups realized −0.308 and +0.305 bp on BTC, −0.318 and +0.371 bp on ETH. All ten means increase in each asset. ETH put 301,786 observations into the two extreme groups. The same absolute threshold triggered on 218,870 ETH points versus 51,980 BTC points. This difference in scale matters for workload and capacity. Holding the one-second signal fixed, its average IC falls below half between 10 and 30 seconds on BTC and between 5 and 10 seconds on ETH.

## Cost accounting

The table uses the frozen one-second threshold of 0.25366236 bp, symmetric fixed-horizon execution and 10,000 USDT after 200 ms. Each column holds the completed set constant. Values are cumulative mean basis points per completed round trip.

| Execution assumption | BTC | ETH |
|---|---:|---:|
| Decision-time midpoint | +0.402 | +0.359 |
| Delayed midpoint | +0.292 | +0.222 |
| Actual exit timing | +0.291 | +0.202 |
| Best ask or bid on each side | +0.281 | +0.175 |
| Ten-level volume-weighted prices | +0.196 | −0.074 |
| After 2 bp per side | −3.804 | −4.074 |
| Paired-day bootstrap 95% interval | −3.826 to −3.784 | −4.111 to −4.037 |

Of 51,979 BTC attempts, 50,051 filled and 115 required a delayed close. On ETH 169,052 of 218,850 filled and 6,309 had delayed closes. All anchor delays came from depth. Removing them gives −3.800 and −4.012 bp. All completed anchor positions closed without a gap exit under the predeclared buffer. Both assets lost money after costs every day in this scenario. The equal-fee break-even was 0.0979 bp per side on BTC (95% interval 0.0871 to 0.1080). On ETH, −0.0369 bp implies that even zero fees did not cover execution. Unmodeled impact, inventory, borrowing, order-size increments, partial execution and local network latency remain material limitations.

At 200 ms, BTC gross returns for 100, 10,000, 50,000 and 200,000 USDT averaged +0.287, +0.196, −0.046 and −0.880 bp. Ten levels could accommodate only 2.0% of the largest BTC attempts and 0.24% of the largest ETH attempts. At 10,000 USDT, the BTC gross mean decreased from +0.269 bp at zero latency to −0.047 bp at five seconds. Eligibility changes with timing and size. The 60-second fixed and reversal rules yielded −3.479 and −3.075 bp on BTC, −3.869 and −3.704 bp on ETH. The 1-second rules coincide on this decision grid.

There were 560 combinations before fee expansion. Thirty ETH passive 200,000 USDT paths remained open at month-end. Those paths and all 480 corresponding fee cases are explicitly unpriced. The other 530 paths were negative at the anchor fee settings (zero on passive entry and 2 bp on each aggressive leg). Across alternative fee pairs, 139 of the 4,640 priced combinations were positive. These are correlated sensitivity cases. They were given no model selection rights. The additional negative and positive scenarios cannot validate a separately optimized strategy.

### Passive selection

At a strict opposite-quote pass-through the BTC proxy filled 2,844 of 51,979 postings (5.47%). The one-, five-, ten- and 60-second signed markouts were −1.183, −1.256, −1.305 and −1.306 bp. The unfilled set moved +0.382 bp from posting midpoint to the scheduled close. Mean net outcomes were −3.194 bp per fill and −0.175 per posting. ETH filled 21,554 of 218,865 (9.85%), with markouts −1.288, −1.308, −1.320 and −1.309 bp, unfilled movement +0.450 bp and net outcomes −3.475 per fill or −0.342 per posting.

Including non-RPI trade-through evidence raised the counts to 3,218 and 25,567. Including all prints gave 3,218 and 25,610. These historical clocks do not establish actual fill probability. Full resting quantity, queue priority, exchange receipt and price impact cannot be inferred.

### Concentration and failure episodes

The three largest absolute daily net totals contributed 23.30% of BTC and 13.15% of ETH absolute daily net totals. Removing them gave −3.805 and −4.068 bp per fill. All spread and historical-volatility terciles remained negative. Spread groups can track changes in price when the quoted spread is one tick.

On August 24 at 19:36:09.999 UTC the BTC model forecast +0.407 bp with strongly bid-heavy top depth. From actual entry to exit the midpoint moved −26.501 bp. Insufficient depth pushed closure 30 ms later. The net loss was 31.165 bp. During the decision-to-exit window 2,007 public prints had a signed value imbalance of −71.5%. The worst ETH short on August 22 at 16:08:04.999 UTC lost 46.386 bp including a 728 ms deferred close. All ten worst episodes (five per asset) had adverse signed public flow. These are selected outcomes and subsequent prints supply context only.

## Follow-up evidence

The original scores are unchanged. The [diagnostic plan](../docs/DIAGNOSTICS.md) labels follow-up analyses separately.

- Replaying every anchor order with independent scalar logic checked 1,303,359 attempts and 449,841 simulated fills across horizons and alternative fill proxies. The counts overlap between scenarios.
- Direct floating-point sums moved 18 BTC and 27 ETH one-second signals across the cutoff. Replacing only the zero-numerator OFI inputs with the frozen values removed the score discrepancies above 10⁻⁹ bp. Integer micro-unit sums changed zero primary fills. They changed seven BTC and two ETH trigger states at 60 seconds.
- Removing retrospective pre-gap exclusions restored 181 BTC and 182 ETH decisions. One-second trades increased by 10 and 74 respectively. The absolute change in either mean net outcome was below 0.00005 bp. Missing return endpoints were counted separately.
- A Monday refit using the prior 14 days of BTC reproduced 66,000 July overlap values at both horizons. The one-second August R² moved to 10.855% on BTC and 5.117% on ETH. Paired changes versus static were −0.175 percentage points (−0.371 to +0.014) and −0.554 (−0.827 to −0.300). Both rolling net means remained negative. These refits use earlier August labels.

See [reproduction and field definitions](../docs/WEEK3.md). Only the static release is the original holdout test.
