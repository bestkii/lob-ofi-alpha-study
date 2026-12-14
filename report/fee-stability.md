# How much evidence do 139 positive fee cases provide?

The August fee grid contained **136 positive aggressive results at zero fees on both sides and three positive passive results with a 1 bp rebate and a free exit**. No positive case paid an exit fee. At the original fees, every one of the 530 priced paths had a negative mean. The positive rows illustrate sensitivity to fee assumptions.

The finding uses the [original fee table](results/fees.csv) and follows the [retrospective design](../docs/FEE_STABILITY.md). We recomputed net sums by entry date for all priced cases and verified the monthly averages against the frozen replay. The original 30 passive ETH paths with open exposures and their 480 fee combinations remain unpriced.

## Separate repeated evidence from distinct daily outcomes

Of 4,640 priced cases, 3,360 have a unique daily profile and 1,280 form 640 matching pairs. Each pair has identical daily fill counts and sums of net basis points on every August date. This leaves 4,000 distinct profiles. Two mechanisms account for the paired profiles.

- For 320 pairs, the one-second fixed and reversal rules coincide because decisions are five seconds apart.
- For 320 more, the BTC passive variants that permit trade-through evidence with or without RPI prints have identical daily profiles. This is an empirical equality for specific cases in this sample.

The 139 positive rows reduce to **113 distinct positive profiles**. These still share many of the same signals. A profile is a way to count identical evidence, without assuming independence or order-by-order equality.

## Sensitivity to dates and the full grid

The table includes every asset, horizon and fee combination with any positive cases. Each count is a number of priced scenarios, including duplicates. “Both” requires positive pooled means on August 1–15 and August 16–31. “Drop week” requires a positive mean after removing each possible run of seven consecutive days. “Pointwise” and “Joint” count positive means with the corresponding 95% lower bound above zero. All intervals here use paired three-day blocks.

| Asset | Horizon | Entry / exit fee (bp) | Priced | Positive | Both | Drop week | Pointwise | Joint | Distinct joint |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 1 s | Aggressive 0 / 0 | 80 | 36 | 32 | 32 | 32 | 32 | 16 |
| BTC | 60 s | Aggressive 0 / 0 | 80 | 55 | 52 | 51 | 45 | 35 | 35 |
| ETH | 1 s | Aggressive 0 / 0 | 80 | 16 | 16 | 16 | 16 | 16 | 8 |
| ETH | 60 s | Aggressive 0 / 0 | 80 | 29 | 24 | 23 | 21 | 16 | 16 |
| BTC | 1 s | Passive −1 / 0 | 60 | 3 | 0 | 2 | 0 | 0 | 0 |

Among the original 139, 130 stayed positive after every one-day deletion, 124 after every seven-day deletion and 124 in both subperiods. These last two sets need not coincide. The three rebate cases all had negative means in the second half of August and pointwise intervals spanning zero. They used the same 100 USDT size, five-second delay and one-second BTC forecast, differing only in the fill proxy.

For each resample, compute the maximum absolute change from the full-month estimate across all 4,640 cases, scaling each change by that case's bootstrap standard deviation. Multiply each case's standard deviation by the 95th percentile of those maxima to obtain a joint half-width. This is an exploratory simultaneous band using a fixed scale. The primary study's pointwise intervals remain unchanged.

| Block (UTC days) | Draws | Joint multiplier | Pointwise positive | Joint positive | Distinct joint positive |
|---:|---:|---:|---:|---:|---:|
| 1 | 10,000 | 3.687 | 111 | 98 | 74 |
| 3 | 10,000 | 3.677 | 114 | 99 | 75 |
| 5 | 10,000 | 3.725 | 118 | 104 | 80 |
| 7 | 10,000 | 3.763 | 115 | 104 | 80 |

All 99 three-day joint positives also stayed positive in both halves and under both deletion checks. They represent 75 distinct profiles, **all assuming zero fees**. Dependence across different profiles remains substantial. These bands cover the listed fee grid only. One already inspected month cannot provide a prospective test of a strategy chosen from these results.

## What changes at the original fees?

Of 530 base-fee paths, all pointwise upper bounds were below zero. The three-day joint bands put 519 upper bounds below zero. The other 11 spanned zero and were all 200,000 USDT long-only cases. Large uncertainty leaves the sign unresolved for these cases under the joint check.

At 10,000 USDT and 200 ms, the one-second symmetric aggressive mean and joint band were as follows. Units are bp per completed round trip. The ETH result stayed slightly negative at zero fees.

| Asset | Fees per side (bp) | Mean | Joint band | Positive days |
|---|---:|---:|---:|---:|
| BTC | 0 | +0.196 | +0.156 to +0.235 | 31 |
| BTC | 2 | −3.804 | −3.844 to −3.765 | 0 |
| ETH | 0 | −0.074 | −0.144 to −0.004 | 6 |
| ETH | 2 | −4.074 | −4.144 to −4.004 | 0 |

## Reproduce

[Cases](results/fee-bands.csv) give per-path three-day results. [Panels](results/fee-panels.csv) group them by asset, horizon, style and fees. [Block sensitivity](results/fee-blocks.csv) gives grid-wide counts. Entry date determines each trade's day. Deleting or resampling days preserves the execution path, including position reservations. Unknown fill priority, market impact and actual account-specific fees still limit interpretation.

With [verified August files](../docs/WEEK3.md) in place, run the following commands from the repository root.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.diagnostics.fee_stability
python tests/check_fee_stability.py
```

The second script independently rebuilt all 208 fee cases for the 16 anchor ledgers from the original daily CSV and literal calendar indices. The smaller set had a maximum-deviation multiplier of 2.728. The standard-library checker reconciles the monthly results against all 4,640 fee rows, verifies the 530 pointwise anchor intervals at their original fees and recounts all 80 panels using the published files.
