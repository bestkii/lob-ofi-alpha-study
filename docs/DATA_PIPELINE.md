# Local spot-data pipeline

## Scope

June 2025 BTC/USDT is the development training period. July is reserved for validation. A five-day source audit also covers one August BTC day and two August ETH days. Those August checks concern file integrity only. Feature selection, modeling, thresholds and execution are outside this audit.

## Reproduction

Run in the repository root with Python 3.11 or newer. No account or API key is needed. The five-day sample and its perturbation check are described in the [README](../README.md). The following workflow reads the 61 BTC days only. Add `--download` to the first command to populate missing public archives when an online run is intended.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.cli build-data --btc-development
python tests/check_public_sample.py
python -m lob_study.cli verify-causality
python -m lob_study.cli audit-development
python -m lob_study.reporting.dashboard --output data/audit/view
```

1. The day builder reads one pair of compressed files at a time. Each validated cache entry has a source URL, size and local SHA-256. ZIP and gzip CRCs are checked on download. These locally computed hashes detect later changes. Publisher signatures are unavailable here. Requests are sequential and have no automatic retries. Partial responses fail closed. Rerunning verifies existing hashes and skips completed days.
2. A second implementation uses a dictionary keyed by decimal price, full sorting at each cutoff and Decimal trade aggregation. It checks every second's last publication time, update count, bid/ask prices and sizes, trade counts, base quantities and RPI subsets. Float volume comparisons use a relative tolerance of 1e-12 and absolute tolerance of 1e-13. It also compares canonical JSON digests of the last snapshot of one file and the first of its successor. The optional `--wait-seconds 420` waits for each pending partition during a long build. It makes no requests. Keep Python assertions enabled.
3. The causal check always runs on 2025-06-01 BTC. It reads the saved grid and replays raw events with changed future inputs. Every earlier feature value must match byte for byte, including missing values. Each feature must have real prefix data and a changed suffix. The result records the input and output digests and the exact configuration. Never use an ex-post gap mask as a predictive feature.
4. The development audit verifies hashes, counts, timestamps, reference evidence, repeated snapshots, boundaries and any intervals of stale quotes. It writes `data/audit/btc-development.json` and `data/audit/exclusions.csv`. A data-quality flag returns exit code 1 while retaining evidence for inspection. Exit code 2 indicates a failure to complete the command. Keep flagged data out of model fitting pending review.
5. The optional dashboard exports a standalone Chinese HTML viewer and three CSVs covering daily statistics, individual interruptions and merged exclusion windows. Event counts inside an interruption exclude trades on either boundary and use archive timestamps only. The export requires all days and the matching perturbation result. Table and chart values are local. The only external links are documentation.

For a fresh rebuild without replacing existing artifacts, choose a separate data root for the day builder. Keep all raw and derived data outside Git. The standalone reference checker uses the repository's default `data/` path and checks cached evidence against the current daily manifest. Never combine evidence from different builds.

## Layout and clocks

`data/raw_cache/<symbol>/` contains the original ZIP and CSV.GZ files. Each `data/parquet/symbol=<symbol>/date=<YYYY-MM-DD>/` has one manifest and two independent tables of 86,400 rows. Each UTC second ends at .999. Daily files are clipped to the half-open UTC interval. Some books continue after midnight and end with a repeated snapshot. The tail verifies replay integrity only. It never populates rows from another day.

| Table | Fields | Semantics |
|---|---|---|
| book.parquet | ts, book_ts, updates | Inclusive cutoff in Unix ms, most recent publication ms or -1, message count |
| book.parquet | valid, interrupted | A valid ten-level state at cutoff and a separate indicator for interrupted within-bin flow |
| book.parquet | bid_px_k, ask_px_k | Quote units per base unit, nearest price first |
| book.parquet | bid_qty_k, ask_qty_k, ofi_k | Base units at rank k and event-by-event net flow accumulated during the second |
| trades.parquet | trade_time, trades, rpi_trades | Inclusive archive-time cutoff in ms and print counts |
| trades.parquet | buy_qty, sell_qty, rpi_buy_qty, rpi_sell_qty | Base-unit totals by side, with separate RPI subsets |

The [Bybit order book specification](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook) distinguishes publication time (`ts`) from engine time (`cts`). Only `ts` controls the book. The difference measures an exchange-side interval and excludes network delivery. The historical CSV has one timestamp. The [public trade specification](https://bybit-exchange.github.io/docs/v5/websocket/public/trade) distinguishes execution and publication. No contemporaneous trade-publication timestamp can be recovered from this CSV alone. Its aggregates and trade-flow proxies remain separate from the publish-time feature matrix.

## Integrity and feature policy

- A snapshot replaces both sides. Deltas replace size at a price. Zero removes that price. Keep full depth during replay and materialize the ten closest levels per side. A mismatched update ID or backward sequence on a delta quarantines the chain until a snapshot. Cross-sequence jumps alone are descriptive. Decreasing publication timestamps fail the day.
- A state with fewer than ten levels per side, a locked or crossed spread, no known state, a suspect chain or a quote age above 2,000 ms is invalid. Invalid levels and undefined flow use NaN. A reset can produce a valid quote while its flow remains undefined. No later quote is used to fill an earlier gap.
- Continuous stale duration is the positive excess of an interval over the threshold. Leading silence before a day's first update is accounted for separately. Invalid sampled seconds count grid points. Stale time uses the underlying event intervals. Empty trade minutes do not establish data loss.
- The feature gate covers relative spread, skew, trailing returns, nonoverlapping five-second returns within each realized-volatility window, weighted queue imbalance, and ten per-rank flow series at four horizons. Each rank's flow is scaled by its trailing one-hour median combined bid and ask size and clipped to ±5. No normalization window borrows from a later observation. The separate trade proxy has one version including RPI and one excluding it.
- The diagnostic exclusion list is deliberately conservative. It expands each daily opening without a known quote, observed invalid cutoff, long update gap, intraday snapshot reset, split and endpoint by the configured 300 seconds on each side. It clips at the study edges and merges overlaps. Bounds are inclusive UTC millisecond instants. This is a retrospective exclusion proposal. It does not change the stored grid, account for all feature warm-up or establish eligibility for trading.
- The Parquet files retain one state per second. Latency-sensitive execution simulations would require replay of the original archives. The tested depth sweep handles visible book levels and fees only.
