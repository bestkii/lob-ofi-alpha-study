# BTC order-book forecasts · July 2025 validation

**Development decision.** Freeze the static, book-only one-second LightGBM specification for a later test. July R² against a zero-return forecast was 9.7514%. All 31 July days had positive R² at one second. This is a development result selected using July. It establishes neither performance in August nor executable profit.

The run used 491,338 June training and 509,099 July validation timestamps. From 1,054,080 five-second grid points, 8,377 were excluded by the audit windows and another 45,266 by warm-up or label limits. All fits used identical timestamps. See [the protocol](../docs/WEEK2.md) and [source-data audit](btc-development.md).

## Horizon and update schedule

Each column through non-overlapping R² uses a model trained specifically for the row's horizon. The final column instead holds the one-second forecast fixed.

| Horizon (s) | Static R² (%) | Weekly R² (%) | Non-overlapping static R² (%) | Mean daily IC | Fixed 1 s signal IC |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.751 | 9.535 | 9.751 | 0.306 | 0.306 |
| 5 | 6.359 | 6.287 | 6.359 | 0.265 | 0.256 |
| 10 | 4.077 | 3.967 | 4.081 | 0.220 | 0.204 |
| 30 | 1.678 | 1.559 | 1.600 | 0.146 | 0.130 |
| 60 | 0.714 | 0.586 | 0.791 | 0.104 | 0.089 |
| 300 | −0.491 | −0.148 | −0.500 | 0.032 | 0.041 |

The same one-second forecast falls below half its initial average IC between the measured 10- and 30-second horizons. There is no exact half-life estimate. Static fits beat the 14-day weekly alternative at every measured horizon through 60 seconds. Both schedules lost to zero at 300 seconds. A positive correlation can coexist with negative R² when forecast magnitudes are poorly calibrated.

## Where the information came from

At one second the linear price/microprice baseline achieved 8.1642% R², level one 8.4465%, and ten levels 8.5483%. Microprice skew already contains half of level-one queue imbalance. A separate matched LightGBM check after selection isolates incremental feature groups more cleanly.

| Inputs, cumulative | Columns | One-second R² (%) | Change (percentage points) |
|---|---:|---:|---:|
| Returns, volatility, spread | 8 | 1.015 | — |
| Add microprice skew | 9 | 9.145 | +8.130 |
| Add level-one imbalance and flows | 14 | 9.579 | +0.434 |
| Add deeper imbalance and flows | 52 | 9.751 | +0.172 |

The three additional fits used the selected 200 rounds and had no selection rights. The 52-column control reproduced the saved validation forecast exactly. Both one- and five-second static book fits reached the 200-round cap. The cap was retained. The contribution order is conditional on this nesting and sample.

The one-second static tree using archive-time trades scored 10.9571%, rising to 10.9893% excluding RPI. The CSV does not establish print publication time. These variants remain diagnostics.

## Magnitudes and limits

The lowest and highest prediction deciles realized −0.2876 and +0.2863 bps in mean one-second midpoint changes. The frozen 90th percentile of absolute predictions is 0.25366 bps. The corresponding 50,910 timestamps averaged +0.3741 bps signed midpoint movement. This omits latency, spread crossing, available size, fees and inventory constraints.

An independent calculation checked all six labels against the second-level midpoint series and all 192 grid scores across the 96 main comparisons. Reloaded primary forecasts matched at every July timestamp. Other serialized static models were checked on 6,134 timestamps per horizon. This is a second calculation by the implementing agent, without a separate human review.

Run `b97745654dd79de7` stores local models, feature order, tuning histories, scores, diagnostic comparisons and SHA-256 evidence under `data/week2/runs/`. The frozen YAML includes the primary and 60-second reference. No August modeling or trading simulation was run.
