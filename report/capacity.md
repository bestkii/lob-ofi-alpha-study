# What changes when the order gets larger?

All 36 aggressive size scenarios lost money at 2 bp per side in August 2025. At 10,000 USDT, walking the book on entry and exit explains most of the loss **relative to the 100 USDT order**. Even the small order lost more than 3.7 bp on average after fees. A different mechanism matters for 200,000 USDT on ETH. Waiting for sufficient exit depth accounted for −1.836 bp of the −2.832 bp difference, and only 487 round trips completed.

This [exploratory analysis](../docs/CAPACITY.md) extends the [frozen evaluation](week3-evaluation.md) after seeing August. It holds the signal, 200 ms delay and one-second fixed horizon constant. The model used the BTC development data only. Both directions are allowed under the same symmetric inventory assumption as the original simulation. No order was submitted.

## How often does the ten-level book support the order?

At the intended entry time, the median displayed value on the side to be consumed was 48,426 USDT for BTC and 19,250 USDT for ETH. The fifth percentiles were 11,611 and 4,911 USDT respectively. The [distribution](results/size-depth.csv) covers every trigger, including those during an open position. This measures the visible ten levels. It cannot establish available liquidity beyond them.

| Asset | USDT | Completed | % of triggers | Delayed exits | Gross (bp) | Net (bp) | 95% interval for net (bp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 100 | 51,980 | 100.00 | 0 | +0.287 | −3.713 | −3.728 to −3.701 |
| BTC | 10,000 | 50,051 | 96.29 | 115 | +0.196 | −3.804 | −3.826 to −3.784 |
| BTC | 50,000 | 25,198 | 48.48 | 1,750 | −0.046 | −4.046 | −4.080 to −4.020 |
| BTC | 200,000 | 1,035 | 1.99 | 610 | −0.880 | −4.880 | −5.039 to −4.732 |
| ETH | 100 | 218,870 | 100.00 | 0 | +0.247 | −3.753 | −3.762 to −3.743 |
| ETH | 10,000 | 169,052 | 77.24 | 6,309 | −0.074 | −4.074 | −4.111 to −4.037 |
| ETH | 50,000 | 20,402 | 9.32 | 9,884 | −0.832 | −4.832 | −4.976 to −4.710 |
| ETH | 200,000 | 487 | 0.22 | 417 | −2.584 | −6.584 | −8.590 to −5.030 |

Results are mean basis points per completed round trip. The support denominator is all 51,980 BTC or 218,870 ETH triggers. The 200,000 USDT ETH path waited up to 15,987,328 ms (4 h 26 min rounded) beyond the scheduled exit. Two positions crossed midnight in that path and one in the 150,000 USDT path. These aggressive orders all closed. The unresolved ETH passive orders in the primary study remain unpriced.

## Holding the reference order constant

Apply the larger order's entry depth condition to the 100 USDT reference, then exclude signals blocked by an open position. Reprice the remaining small orders at the larger orders' actual exit times. Finally substitute the larger orders' execution prices on both sides. The successive changes below are in bp per completed trade, including fees. The effects depend on the order of these substitutions.

| Asset | USDT | Entry selection | Occupied position | Exit timing | Price across levels | Total change | 95% interval for change |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 10,000 | −0.0064 | 0.0000 | −0.0011 | −0.0835 | −0.0910 | −0.103 to −0.080 |
| BTC | 50,000 | −0.0995 | 0.0000 | −0.0347 | −0.1983 | −0.3324 | −0.367 to −0.308 |
| BTC | 200,000 | −0.4163 | +0.0021 | −0.4267 | −0.3263 | −1.1671 | −1.327 to −1.015 |
| ETH | 10,000 | −0.0560 | 0.0000 | −0.0195 | −0.2458 | −0.3212 | −0.352 to −0.291 |
| ETH | 50,000 | −0.3708 | +0.0007 | −0.3033 | −0.4061 | −1.0795 | −1.219 to −0.965 |
| ETH | 200,000 | −0.2850 | +0.0163 | −1.8356 | −0.7275 | −2.8317 | −4.834 to −1.280 |

Rounding can affect the displayed sum. The [complete table](results/size-effects.csv) covers all 18 sizes per asset. Intervals recompute pooled means in 10,000 paired three-day circular block draws, preserving realized position paths and attributing each close to its entry day. They describe uncertainty within this month and are pointwise across scenarios. Conditional comparisons cannot identify a causal effect of changing an actual market order. The replay omits own impact, intervening cancellations, partial execution and lot-size constraints.

## Reconciliation

All four original sizes matched the fixed-horizon execution table on both assets, including net intervals. A separate scalar sweep recomputed the arithmetic from forecasts and displayed levels, using the frozen threshold and the two cash legs for fees. Across 4,875,300 signal and size combinations it matched daily accounting for 685,261 BTC and 2,273,408 ETH round trips, including all three overnight closes. The scenarios reuse the same signals and should never be pooled into portfolio P&L.

Reproduce with the verified [August artifacts](../docs/WEEK3.md) and the following commands from the repository root. The scalar check reuses the input files but imports no strategy or execution engine code.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.diagnostics.capacity --jobs 2
python tests/check_capacity.py --jobs 2
```

The replay writes the two tables under `data/diagnostics/capacity/` with a local daily ledger. The published copies in `report/results/` contain only aggregates. Run `python -I src/lob_study/reporting/summary_check.py` to check the published tables without the raw data.
