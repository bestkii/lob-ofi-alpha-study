# Can future inputs alter earlier training features?

**None of the 105 truncations changed an earlier feature byte.** This audit covers the 30 BTC training days in June 2025. It complements the [raw archive perturbation](btc-development.md) on June 1 and addresses a narrower question at many more time boundaries. It tests the transforms on the saved one-second grids, including the five long gaps during training.

## How the check works

We verified the development panel manifest against the frozen run, then checked the daily grid and panel hashes. For every date we recomputed 52 book features and 16 separate trade-time proxies. Every archived input and the volatility scale matched at all 491,338 retained decisions, a total of 33,902,322 values. The original model uses the 52 book inputs only.

For each cutoff, physically truncate both grids **before** computing any trailing statistic, run the same transforms again, and compare every output byte up to and including that cutoff. This includes missing values. The tests require a finite observation in every column. The five exceptional intervals come from June 3, 17 and 19.

| Type | Cuts | Purpose |
|---|---:|---|
| Early | 30 | End immediately after the first 4,800 seconds of each date |
| Midday | 30 | Rotate across all five offsets of the decision grid |
| Late | 30 | End after 85,200 seconds |
| Around gaps | 15 | Last quoted second, last second before the recovery bin, first recovered second |

The 286,335,692 comparisons reuse overlapping prefixes. They count individual values checked and cannot be interpreted as independent observations. A deliberate one-step lead of the timestamp failed the test at all 105 cutoffs. Removing the future really does change that column.

In a separate test at each midday cutoff, apply synthetic price, size, signed flow and trade-side changes only to the later portion of the daily grids. This combines deliberately artificial stresses. All 68 columns reacted after the cutoff on every day. All 88,132,080 earlier values remained byte-identical.

## Timing of inputs and labels

The [cutoff table](results/prefix-cuts.csv) also counts archived rows whose future return endpoint has not arrived at a given cutoff. At the ordinary early and late cuts, the one-second endpoint is still pending for one decision. The 300-second endpoint is still pending for 60. Near the five gaps, none were pending in the **retained** panel because the original retrospective masks already excluded those rows.

The [daily counts](results/prefix-days.csv) cover only the tested training files. This audit does not certify real-time data receipt, intrasecond book reconstruction or absence of every possible leak. Eligibility uses retrospective masks, and future returns remain targets. The feature checks bypass those masks and never include a target in the comparison. Trade timestamps are archive event times without observed publication or client receipt.

## Reproduce

Use the [frozen development artifacts](../docs/WEEK2.md) and the original selection record from the [August protocol](../docs/WEEK3.md). The script reads June grids and training decisions only, alongside the frozen configuration, model metadata and checksums. It writes two summary CSVs under `data/diagnostics/training_clock/`.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.diagnostics.training_clock --workers 3
python -m pytest -q tests/test_training_clock.py
```
