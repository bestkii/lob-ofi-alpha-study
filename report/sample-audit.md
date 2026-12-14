# Spot archive audit

5 UTC symbol-days, 2,156,310 in-day book events and 4,395,501 trades. August is integrity-only.

| Symbol | Day (UTC) | Book events | Prints | Invalid seconds | Max interval (ms) | ts − cts p50 / p95 / p99 (ms) | RPI by count | RPI by volume |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BTCUSDT | 2025-06-01 | 430,309 | 397,163 | 0 | 801 | 6 / 30 / 51 | 0.216% | 4.218% |
| BTCUSDT | 2025-07-15 | 431,792 | 1,361,065 | 2 | 800 | 4 / 18 / 36 | 0.180% | 2.802% |
| BTCUSDT | 2025-08-31 | 431,234 | 299,084 | 1 | 801 | 4 / 5 / 9 | 0.147% | 3.026% |
| ETHUSDT | 2025-08-01 | 431,657 | 997,596 | 2 | 1001 | 5 / 32 / 62 | 0.459% | 5.520% |
| ETHUSDT | 2025-08-15 | 431,318 | 1,340,593 | 1 | 801 | 3 / 6 / 6 | 0.590% | 8.176% |

## Integrity

| Symbol | Day | Leading (ms) | Outside UTC day (book) | seq jumps | u breaks | Crossed | Stale (ms) | Empty min book / prints | Matching resets / checked | Review flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BTCUSDT | 2025-06-01 | 948 | 6 | 430,308 | 0 | 0 | 0 | 0 / 0 | 1 / 1 | none |
| BTCUSDT | 2025-07-15 | 2474 | 14 | 431,790 | 0 | 0 | 0 | 0 / 0 | 1 / 1 | none |
| BTCUSDT | 2025-08-31 | 1230 | 8 | 431,233 | 0 | 0 | 0 | 0 / 0 | 1 / 1 | none |
| ETHUSDT | 2025-08-01 | 2001 | 12 | 431,656 | 0 | 0 | 0 | 0 / 0 | 1 / 1 | none |
| ETHUSDT | 2025-08-15 | 1726 | 10 | 431,317 | 0 | 0 | 0 | 0 / 0 | 1 / 1 | none |

- The first snapshot initializes each day. Rows before it are invalid. A matching reset compares both full sides when u and seq repeat, including in the excluded tail.
- [Bybit book fields](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook) distinguish cross sequence from update ID. A jump in seq alone cannot establish lost updates. The ts − cts interval measures exchange processing, excluding network delivery.
- The CSV has one timestamp. [Bybit trade messages](https://bybit-exchange.github.io/docs/v5/websocket/public/trade) distinguish publication from execution. Trade-time proxies stay separate from book features.

## Training-day future perturbation

UTC cutoff 2025-06-01 11:59:59.999 on BTCUSDT. After the cutoff, book publication was delayed by 375 ms, engine timestamps shifted back by 10 s, bid sizes doubled and ask sizes tripled. Trade sides were flipped and quantities tripled. All prefix comparisons were byte-exact.

| Data | Columns | Seconds compared | Columns changed afterwards |
|---|---:|---:|---:|
| archive_proxy_all | 8 | 43,200 | 8 |
| archive_proxy_ex_rpi | 8 | 43,200 | 8 |
| book_features | 52 | 43,200 | 52 |
| book_grid | 55 | 43,200 | 52 |
| trade_grid | 7 | 43,200 | 4 |

No model, execution profitability or out-of-sample evaluation is included.
