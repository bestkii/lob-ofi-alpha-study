# August reproduction and evidence guide

The original [static forecast and execution protocol](AUGUST_PROTOCOL.md) was pinned before scoring. Read the [Week 3 findings](../report/week3-evaluation.md) and the [exploratory controls](DIAGNOSTICS.md) separately. The latter do not make August an independent sample again.

## Offline reproduction

Use the same repository, Python environment, archive cache, date partitions and exact [June/July run](WEEK2.md). All commands below are local. Set the working directory to the repository root. The data builder accepts `--symbol BTCUSDT --date 2025-08-01` and similar explicit days if the corresponding source archives are present. Source flags require a documented resolution. Retain checksums and manifests. Never delete a mismatched cache to suppress a hash warning.

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "2"
$python = ".\.venv\Scripts\python.exe"
& $python -m pytest -q
& $python -m lob_study.execution.tape
& $python -m lob_study.models.holdout
& $python -m lob_study.execution.grid
& $python tests/check_execution_paths.py
& $python -m lob_study.reporting.august
& $python -m lob_study.reporting.corpus
```

The first three research commands reuse matching verified days. The aggregation checks all source links and the scalar replay counts. For the optional diagnostics and dashboard, run the commands below after confirming the sealed result. The independent checker takes a NumPy path if pandas is unavailable.

```powershell
& $python tests/check_august_features.py
& $python tests/check_numeric_effects.py
& $python -m lob_study.reporting.clock_sensitivity
& $python -m lob_study.models.secondary --workers 2
& $python -m lob_study.models.calendar_check
& $python -m lob_study.reporting.august_view
```

## Reproduction keys

- Training run `b97745654dd79de7`, primary SHA-256 `58967db4decd81b44dd3eaaccae293988a186519c2f53f22ab390bd67b9387af`.
- Freeze record `0d0ae42fcaca8bbade627f941058b40547a6dcf6527e7436e0cd9fd4c174edb8`.
- August specification `69c2c8455e5273d6ed2029177a80444f6df9fbc7cb3532379540e4fa6389d3dc`.
- August study JSON `a07917d49646240c23d241a983cd373943e31b296e11bd9a70cded5ad1d19276`.

These digests identify this particular run, including its serialization and numerical environment. A different package build can change byte representations. Diagnose any difference before comparing outcomes. The archive digests are local integrity checks, with no exchange-issued signatures.

## How daily accounting works

1. Independent full-sort replay verifies every one-second grid and every print-count/volume bin, then stores quote and trade event tapes under `data/execution/events`. The quote clock uses exchange publication time. All trade clock analyses carry a receipt-time caveat.
2. The inference stage checks model and feature fingerprints, then saves daily forecasts, without fitting. The event-level simulator prices every eligible choice, then reserves the clock through the attempted entry, expiry or completed exit. Release at the next decision instant allows a new position.
3. If depth runs out, the next day's pre-decision window can be used for liquidation. If a position is still open at the first decision, replay the two days continuously and skip all overlapping triggers. The additional loop verifies that no earlier complete quote was missed. Assign a trade to its decision date. For the August 26 ETH cases the first feasible closure occurred at 01:08:15.127 UTC on August 27. All 34 affected scenario-day pairs were reconstructed. Thirty paths remained open on the last day of the month and remain unpriced throughout.
4. The standalone scalar checker reads the event files independently, with bisected clocks, a base-unit cash ledger, price-through scanning and separate reservation logic. It covers both assets, both horizons, fixed aggressive and all three passive anchor proxies. Wider grids use consistency and synthetic checks. Calendar refits and sensitivity controls are outside the primary grid.

## Tables and units

The authoritative aggregate is in `data/august/verified`. Intermediate per-day receipts live under `data/august/replay`. In particular, the unjoined daily files exclude unresolved continuations. The verified output includes the cross-midnight repair. All timestamps are UTC. The five-second grid is anchored on the last millisecond of each fifth second.

| File | Content |
|---|---|
| study.json | Full forecast metrics, day blocks, primary and reference scenarios, diagnostic slices and unresolved orders |
| manifest.json | SHA-256 hashes for the sealed tables and their parent manifests |
| coverage.csv | Source checks, observation counts and independent replay coverage by asset and UTC date |
| forecast-daily.csv, deciles.csv | Squared losses, Pearson IC, July-bounded calibration counts and mean log returns in bp |
| execution.csv | All 560 combinations at anchor fees. Status is explicit for paths without a final exit |
| fees.csv | 5,120 fee combinations with the same fills as the corresponding scenario |
| daily.csv | 496 anchor day rows covering two assets, two horizons and four execution paths |
| paired.csv | ETH minus BTC estimates and paired circular-day bootstrap intervals |
| regimes.csv, worst.csv | Primary completed-order terciles and the five lowest net outcomes per asset |
| settlements.csv | Extended holds beyond next-day warm-up, including skipped triggers |

`h` is seconds, `delay` is milliseconds, and `amount` is USDT. `triggers` count threshold crossings before position constraints. `attempts` count eligible orders after reservations. `fresh` uses quote age at most two seconds. `accepted` means sufficient entry depth for aggressive orders or valid postings for passive orders. `filled` counts completed trades. `taken_rate` divides by attempts and `fill_rate` by accepted. The latter is one for a fully priced aggressive scenario. `_n` fields are denominators.

`net_bps` is the mean per completed trade. `per_attempt_bps` and `per_accepted_bps` assign zero to unfilled members of the corresponding denominator. `entry_slip` and `exit_slip` are positive costs in bp relative to the touch. Signed `_change_bps` fields telescope from decision midpoint return to after-fee return. `turnover_multiple` is (entry USDT + exit USDT) / entry USDT. Break-even equal fees use aggregate gross return divided by aggregate turnover. A negative break-even requires rebates. Any blank from an unresolved path, absent subgroup or undefined interval must stay blank. Each row is an independent counterfactual. Summing fills or PnL across scenarios double-counts market opportunities.
