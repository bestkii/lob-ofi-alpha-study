# BTC/USDT spot data audit · June and July 2025

The local corpus contains all 61 daily book and trade pairs for the development window. A second implementation matched the per-second book levels, volumes and print counts. **Six days need gap handling.** The data builder and development audit both returned the documented review status (1). The offline reference replay completed with status 0.

| UTC period | Days | Book events | Trades | Long intervals | Stale time (s) | Invalid second ends |
|---|---:|---:|---:|---:|---:|---:|
| June | 30 | 12,932,361 | 20,148,368 | 5 | 165.133 | 180 |
| July | 31 | 13,335,623 | 21,127,507 | 4 | 12.670 | 55 |
| Total | 61 | 26,267,984 | 41,275,875 | 9 | 177.803 | 235 |

All 60 consecutive file boundaries matched. The 61 repeated snapshots matched the reconstructed books on both sides. There were no crossed or locked books, delta update-ID discontinuities or backward cross sequences. The daily ingestion excluded 550 out-of-day messages. Of 5,270,400 grid points, 57 preceded the first quote of a daily file and 178 exceeded the two-second freshness limit.

## Interruptions

| Date | Intervals over 2 s | Longest interval (s) | Stale time (s) | Prints strictly inside |
|---|---:|---:|---:|---:|
| June 3 | 1 | 6.161 | 4.161 | 32 |
| June 17 | 3 | 142.800 | 152.572 | 1,016 |
| June 19 | 1 | 10.400 | 8.400 | 2 |
| July 10 | 2 | 4.800 | 5.400 | 12 |
| July 11 | 1 | 5.782 | 3.782 | 71 |
| July 24 | 1 | 5.488 | 3.488 | 3 |

The longest interval ran from 03:38:14.488 to 03:40:37.288 UTC on June 17. There were 745 prints inside that interval on the archive trade clock. The records alone cannot establish what caused the missing book updates. Across all nine intervals there were 1,136 prints. The RPI flag covered 0.206% of all prints and 4.650% of base volume across the full period.

The proposed ex-post exclusion file contains 70 merged windows. It covers 41,938 grid points (0.796%), including 300-second buffers around gaps, daily leading silence and split edges. This leaves 5,228,462 grid points before feature warm-up and any additional modeling checks. The source data remains intact.

## Causality and evidence

On June 1, all 52 book features changed after a controlled future perturbation. Each prefix through 11:59:59.999 UTC matched byte for byte across 43,200 seconds. The two eight-column trade variants passed separate archive-time checks. Publication timestamps for those prints remain unknown.

The source archives occupy 5,060,812,017 bytes. The two Parquet tables per day occupy 904,436,812 bytes in total. The local audit JSON records source and output hashes, per-day counts, reference evidence and interruption timestamps. See the [reproduction instructions](../docs/DATA_PIPELINE.md) and [five-day sample](sample-audit.md).

No model was fitted and no August prediction, performance estimate or trading simulation was computed.
