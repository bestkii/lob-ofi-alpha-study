# Quote timing and passive size | August 2025

**Exploratory follow-up.** The publication clock changes the apparent value of one millisecond. Across 40 delays and two quote conventions, every BTC and ETH monthly mean remained negative at 2 bp per aggressive leg. Passive losses per executed unit grew when order size was capped by public trade-through quantity. The [original evaluation](week3-evaluation.md) is unchanged.

## What can move within 200 milliseconds?

At each original one-second trigger, measure the age of the latest book and the wait until the next strictly later publication. Split the sample at the first message following the August 12 gap for each asset. The split was chosen after inspecting the timestamps.

| Asset | Period | Triggers | Median age (ms) | Median wait (ms) | Wait p5–p95 (ms) |
|---|---|---:|---:|---:|---:|
| BTC | Before | 16,482 | 35 | 165 | 165–166 |
| BTC | After | 35,498 | 169 | 30 | 30–31 |
| ETH | Before | 80,935 | 198 | 2 | 1–2 |
| ETH | After | 137,935 | 72 | 128 | 127–128 |

Before the change, nearly all completed BTC entries at a simulated 100 ms delay still used the decision book. After it, almost none did. A one-millisecond increment can cross a publication boundary or leave both prices unchanged. These data cannot identify the reason for the schedule change, the unobserved path between publications or a client's actual network delay.

## Aggressive orders on matched signals

Keep 10,000 USDT, the one-second trigger, the signed direction and the one-position constraint. The reference uses the last published quote at or before 200 ms after the signal and at the scheduled close one second later. The alternative waits for the first distinct publication strictly after each nominal timestamp, using the final update in that millisecond. Pending entry expires at the nominal exit. If depth is insufficient, entry is skipped or liquidation waits for a complete book. Duration can change. The next quote is never a forecast input.

Each comparison first uses its own feasible set. Then it restricts both sides to the same completed signal timestamps. Composition equals the difference of the two full-set means minus the paired mean change. Positive changes indicate a smaller loss. All numbers below are bp per completed trade, except counts and delays.

| Asset | Convention | Delay (ms) | Mean net | Matched | Paired change | 95% interval | Composition |
|---|---|---:|---:|---:|---:|---:|---:|
| BTC | As of | 0 | −3.731 | 48,675 | +0.067 | +0.056 to +0.080 | +0.006 |
| BTC | As of | 200 | −3.804 | 50,051 | 0 | reference | 0 |
| BTC | Next | 200 | −3.858 | 49,399 | −0.050 | −0.057 to −0.042 | −0.004 |
| BTC | As of | 1,000 | −3.940 | 49,358 | −0.130 | −0.145 to −0.114 | −0.006 |
| ETH | As of | 0 | −4.011 | 142,889 | +0.023 | +0.012 to +0.032 | +0.040 |
| ETH | As of | 200 | −4.074 | 169,052 | 0 | reference | 0 |
| ETH | Next | 200 | −4.117 | 155,980 | −0.004 | −0.012 to +0.003 | −0.039 |
| ETH | As of | 1,000 | −4.170 | 153,227 | −0.047 | −0.062 to −0.031 | −0.050 |

On ETH, the apparent benefit from reducing 200 ms to zero is about 0.063 bp. Only 0.023 bp comes from the paired comparison. Further restricting to fills that close on schedule for **all** tested delay and clock choices through one second leaves 46,283 BTC and 94,467 ETH signals. This is a retrospective liquidity filter. An online strategy cannot know which opportunities will survive it.

[Full timing sweep](results/latency.csv) and [clock percentiles](results/clock.csv). The full-month pointwise intervals use 10,000 common circular draws of three UTC days at a time. The per-asset simultaneous sensitivity band uses the 95th percentile of the maximum absolute centered paired change across both clocks and all 40 delays in each draw, with the identical reference fixed at zero. The two subperiods are descriptive. The bands are conditional on this month and the chosen grid.

## Does a quote crossing support a full passive fill?

Start with the original quote-through fills. Accumulate only opposite-aggressor, non-RPI trades strictly beyond the posted price after posting and up to expiry. Compare this amount in base units to the requested quantity. An equal-price trade provides no evidence under this rule. The count in the final column repeats the full-size test after cutting 100 ms off each end.

| Asset | Horizon | Quote fills | No volume | Partial | Full | Full share (95% interval) | Full after trim |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 1 s | 2,844 | 404 | 1,474 | 966 | 34.0% (31.6–36.5%) | 685 |
| ETH | 1 s | 21,554 | 4,825 | 12,543 | 4,186 | 19.4% (17.0–21.8%) | 2,762 |
| BTC | 60 s | 11,046 | 107 | 2,218 | 8,721 | 79.0% (76.8–80.9%) | 8,708 |
| ETH | 60 s | 23,083 | 372 | 4,730 | 17,981 | 77.9% (75.5–80.0%) | 17,935 |

For BTC at one second, gross outcomes by volume group were −0.438, −0.862 and −2.016 bp in increasing coverage order. The ETH means were −0.564, −1.395 and −2.764 bp. Stronger volume evidence coincided with larger adverse moves. Group membership uses the future tape. Trade and book timestamps are separate clocks. This exercise cannot determine queue position, fill probability or a bound on actual size.

## A separate partial-size simulation

Start over from all signals. Allocate up to the requested amount from eligible public through-volume at the posted price, including print-only opportunities. Cancel the residual at half the horizon. Keep the reservation until expiry for zero volume or until actual close otherwise. Liquidate the executed quantity through ten levels at the fixed horizon with 0 bp entry and 2 bp exit fees. This generous allocation gives the simulated order all qualifying volume up to its size and ignores competition. The sample and denominator differ from the quote-only scenario.

| Asset | Horizon | Attempts | Any size | Full | Executed / requested | Net per executed unit (bp) | Net per attempt (bp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 1 s | 51,980 | 2,814 | 1,036 | 2.82% | −3.682 | −0.104 |
| ETH | 1 s | 218,870 | 20,743 | 4,814 | 4.06% | −4.171 | −0.169 |
| BTC | 60 s | 23,410 | 11,040 | 8,781 | 40.88% | −3.607 | −1.475 |
| ETH | 60 s | 31,637 | 22,902 | 18,074 | 62.90% | −4.067 | −2.558 |

[Support by fill proxy](results/support.csv) and [partial-size outcomes](results/partial.csv) include all prints and 25/100 ms trims of the non-RPI window. The two outcome denominators are total executed entry value and total attempted entry value. All 16 partial-size scenarios lost after costs.

## Reproduction

With the [verified August artifacts](../docs/WEEK3.md) present, run from the project root.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.diagnostics.latency --jobs 2
python -m lob_study.diagnostics.passive --jobs 2
python tests/check_trade_sensitivity.py --jobs 2
```

The diagnostics matched 310 daily aggressive references and 372 passive fill masks. An independent scalar cashflow calculation validated 804 daily scenarios, 2,979,273 attempts and 2,085,487 fills. Counts overlap across scenarios. The check covers both clocks at 0, 200, 1,000 and 5,000 ms, five more delays around the schedule change, and non-RPI partial paths at both horizons with and without the 100 ms trim. Only aggregate tables are distributed.
