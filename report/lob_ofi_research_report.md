# The cost of a one-second signal

A model trained on BTC spot order books reduced one-second squared forecast error by 11.03% in August. The average simulated trade earned just 0.196 basis points before fees. Charging 2 basis points on each side turned that into a loss of 3.804 basis points.

## What survived the test

The model also ranked short-term ETH returns using only its BTC training. The same order size consumed more visible liquidity on ETH. There, even fee-free execution lost money in the main scenario.

| August 2025 | Forecast R² | Daily IC | Fills | Gross, bp | Net, bp |
|---|---:|---:|---:|---:|---:|
| BTC / USDT | 11.03% | 0.328 | 50,051 | +0.196 | -3.804 |
| ETH / USDT | 5.67% | 0.266 | 169,052 | -0.074 | -4.074 |

*Main comparison. One-second signals, fixed holding period, 10,000 USDT per entry, 200 ms delay and aggressive execution. Each return is a mean per completed round trip. One basis point (bp) equals 0.01%.*

## Research design

I trained on June BTC and compared 96 combinations of model, horizon and update schedule on July data. The selected LightGBM model used 52 book features. I froze its parameters, thresholds and signal buckets before August scoring. Three August archive pairs had previously been inspected for data integrity only.

The main test covered 508,967 BTC and 508,966 ETH timestamps. Both assets used the same BTC model. One position per symbol was permitted, including the time spent waiting for execution.

## Decision

The evidence supports short-horizon forecasting and argues against deploying this trading rule under the stated costs. Both assets lost money on all 31 days in the main simulation. The study uses public Bybit spot archives and hypothetical orders. It contains no live fills or account-specific fee data.

---

## Where the signal comes from

The best bid and ask already carry much of the predictive information. A model with only returns, volatility and spread missed most of it. Adding the imbalance of the two best queues delivered the largest improvement in a matched tree comparison.

### Figure 1. Feature additions on July BTC

*One-second R² relative to a zero-return prediction. The last two columns compare squared errors with the first ridge model. The paired statistic uses a Bartlett Newey-West correction. Trade rows use an unverified print clock and were ineligible for selection.*

## Holding model complexity constant

The first ridge baseline already includes microprice skew, equal to half the level-one quantity imbalance. To isolate this contribution, I held the tree specification and 200 rounds fixed and repeated the July evaluation with nested feature sets.

| Tree inputs, cumulative | Columns | R² | Gain, pp | Paired t |
|---|---:|---:|---:|---:|
| Returns, volatility and spread | 8 | 1.015% | - | - |
| Add microprice skew | 9 | 9.145% | +8.130 | 42.68 |
| Add level-one flow and imbalance | 14 | 9.579% | +0.434 | 11.68 |
| Add deeper order book features | 52 | 9.751% | +0.172 | 5.73 |

*Gains in percentage points (pp) are relative to the previous row. These post-selection comparisons describe this ordering. The 52-feature control reproduced the stored predictions.*

## What was observable

Order flow imbalance (OFI) sums rank-level changes in displayed bid and ask quantities, accounting for price moves. I scaled flows by trailing one-hour median depth. The feature clock uses exchange book publication timestamps. Public trade files have only one time field, so the stronger trade-based fits remain diagnostic.

---

## Two different clocks for decay

A signal can predict the direction of a later move even when the best opportunity to trade has passed. I measured both the forecast horizon and the time between the decision and the simulated order.

### Figure 2. Forecast horizon and order delay

*Left, July BTC R² from a separate tree at each horizon. Right, August one-second signals with fixed 10,000 USDT entries and a full second of exposure after the delay. Points are ordered categories. The set of feasible trades changes with latency.*

## How long does one forecast retain information?

Holding the one-second model fixed, I correlated its forecasts with subsequent midpoint log returns. The mean daily time-series correlation (IC) fell below half its initial value between 10 and 30 seconds on BTC and between 5 and 10 seconds on ETH in August.

| Fixed one-second forecast | 1 s | 5 s | 10 s | 30 s | 60 s | 300 s |
|---|---:|---:|---:|---:|---:|---:|
| July BTC | 0.306 | 0.256 | 0.204 | 0.130 | 0.089 | 0.041 |
| August BTC | 0.328 | 0.273 | 0.216 | 0.135 | 0.093 | 0.040 |
| August ETH | 0.266 | 0.176 | 0.125 | 0.073 | 0.051 | 0.022 |

## Sampling and controls

I sampled every five seconds, forecast in trailing-volatility units and converted back to basis points. The daily process requires one uninterrupted hour of history and leaves 300 seconds for labels. It excludes observations within 300 seconds of a detected interruption. This retrospective filter never enters a feature.

A follow-up restored all 363 decisions excluded using future gap knowledge. The change in net mean was below 0.00005 bp on either asset. Some return endpoints were unavailable, so this control reports their absence separately.

---

## Transfer to a second order book

BTC and ETH both showed increasing average realized returns across all ten signal groups. ETH forecasts were more dispersed. Applying the July BTC boundaries placed 59.3% of ETH observations in the outer two groups, compared with 20.9% on BTC.

### Figure 3. Fixed July buckets applied in August

*Each group uses the one-second model. Bars show average realized midpoint log return. Circles denote the forecast mean. The dashed line is the positive median half-spread for each group, close to zero at this scale. Both panels share the same vertical range.*

## How reliable was the error reduction?

R² equals one minus forecast squared error divided by squared realized returns, both summed over the same observations. A positive correlation can coexist with weak R² when predicted magnitudes are poorly calibrated.

| Test | R² | 95% interval | Non-overlap R² | Daily IC | Gain t |
|---|---:|---:|---:|---:|---:|
| BTC, 1 s | 11.030% | 10.204 to 12.000% | 11.030% | 0.328 | 53.10 |
| BTC, 60 s | 0.762% | 0.558 to 1.027% | 0.921% | 0.109 | 11.39 |
| ETH, 1 s | 5.671% | 4.907 to 6.544% | 5.671% | 0.266 | 36.86 |
| ETH, 60 s | 0.053% | -0.148 to 0.244% | 0.008% | 0.052 | 0.78 |

*The 60-second reference uses its own model. The gain statistic compares squared loss with zero using lags of one or twelve five-second slots. The non-overlapping 60-second phase retains 42,413 BTC and 42,414 ETH rows.*

I drew 10,000 paired samples of circular three-day blocks. The ETH minus BTC one-second R² difference was -5.36 percentage points, with a 95% interval from -6.46 to -4.31. This interval describes one shared month. Transfer across later market conditions remains untested.

---

## What a fill costs

The simulator entered when the absolute one-second forecast exceeded 0.25366 bp. Aggressive orders walked up to ten visible levels. A passive buy required the ask to move strictly below the posted bid within 500 ms. The sell rule was symmetric.

### Figure 4. BTC execution accounting per completed trade

*The two paths condition on different fills. Midpoint returns use the decision-time move for the trades that ultimately filled. Timing includes the 200 ms delay and any deferred close. Touch and depth apply observed execution prices. Fees are 2 bp per aggressive leg and zero on passive entry.*

## Aggressive orders

The simulator rejected incomplete entries and closed the same base quantity, waiting for a complete quote when necessary. The BTC break-even fee was 0.098 bp per side. The 95% interval was 0.087 to 0.108 bp. With 2 bp per side the net interval was -3.826 to -3.784 bp. On ETH it was -4.111 to -4.037 bp.

For BTC, the midpoint move fell from +0.402 to +0.291 bp after shifting execution times. Crossing the spread cost 0.010 bp and walking depth cost 0.085 bp more. For ETH, depth alone cost 0.249 bp, exceeding the delayed midpoint gain.

## Resting orders and adverse selection

On BTC only 2,844 of 51,979 resting orders met the quote-through rule. The unfilled opportunities moved in the intended direction by 0.382 bp on average. The filled orders tended to face the opposite move.

| Passive proxy | Fill rate | 1 s mark | 5 s mark | Net per fill | Net per post |
|---|---:|---:|---:|---:|---:|
| BTC | 5.47% | -1.183 | -1.256 | -3.194 | -0.175 |
| ETH | 9.85% | -1.288 | -1.308 | -3.475 | -0.342 |

*Marks are directional midpoint changes from the passive price after the fill, in bp. Net values are also in bp. Per-post returns include zero for unfilled orders. Historical quotes cannot establish queue priority or full execution.*

---

## Capacity, stability and failure

At 200 ms, increasing the BTC entry from 10,000 to 50,000 USDT raised depth rejection from 3.71% to 51.52%. Mean gross return fell below zero. ETH reached a 90.63% rejection rate at the same size.

### Figure 5. Larger orders and weekly model updates

*Depth cost is the change from best price to volume-weighted return, shown as a positive cost. The weekly comparison refits on 14 prior BTC days each Monday. These exploratory updates used earlier August labels. The primary model remained fixed.*

## When liquidity disappears

On August 24 at 19:36:09.999 UTC a BTC buy signal of +0.407 bp preceded a 26.501 bp adverse midpoint move during exposure. The close waited another 30 ms for depth. The trade lost 31.165 bp. On both assets the five worst trades faced opposing public trade flow, measured retrospectively.

Across the grid, 530 of 560 execution paths could be fully priced. All 530 lost money at the designated fees. Thirty ETH passive paths at 200,000 USDT still held inventory at month-end. I left them unpriced. The simulator assumes available inventory for shorts, no impact and no queue competition. These limitations matter most for the largest orders.

## Evidence and limits

The audit covered 246 public archives, 52.98 million book events and 89.14 million prints. Adjacent book snapshots matched at 121 boundaries. File-local trade IDs cannot prove exchange completeness. An independent replay checked all 449,841 fills across the anchor scenarios. Integer flow arithmetic changed no primary fills.

*Sources. Bybit spot order book and trade archives, June to August 2025. Local run b97745654dd79de7. The accompanying evidence files contain daily counts, paired intervals, configuration hashes, net outcomes and the ten adverse episodes.*
