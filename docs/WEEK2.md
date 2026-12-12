# Development evaluation protocol

## Question and scope

How does short-horizon predictability change as book information is added? All model fitting and scoring uses BTCUSDT spot from June and July 2025 only. The five original source samples include three August symbol-days inspected for integrity before this work. Neither features nor labels for August are built here.

## Reproduce

The verified local Windows environment is under the ignored `.venv` directory. It inherits installed Python 3.12 packages and adds LightGBM 4.7.0. In PowerShell, the commands below can use `.\.venv\Scripts\python.exe` in place of `python`. The recorded NumPy and PyArrow versions are 2.4.4 and 24.0.0.

The source checks in [DATA_PIPELINE.md](DATA_PIPELINE.md) must reconcile before panel construction. Use the numerical dependencies in `pyproject.toml`, including LightGBM and the scikit-learn environment with threadpoolctl. Run in the repository root. No online calls are made.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.cli train-eval --btc-development --workers 2
# Use the run directory printed by the command above.
python tests/check_week2.py data/week2/runs/<run-id>
python -m lob_study.models.attribution data/week2/runs/<run-id>
python -m lob_study.reporting.validation data/week2/runs/<run-id> --output data/week2/view
```

The command hashes source partitions, feature code, configuration and the data audit. The panel cache is keyed by those hashes. Each training run records its own content-derived identifier, data checksums, package versions, fitted feature order, serialized static models, tuning paths, forecast files and comparison log. Derived files stay under ignored `data/week2/`. To recompute in a separate location, supply a fresh `--root` containing the same source partitions and audit evidence. The independent checker uses the default local data root.

## Clocks and eligibility

Use the last millisecond of every fifth UTC second. Build all causal features on the uninterrupted one-second grid first. Filter rows only after computing trailing windows. Remove all retrospective audit windows, undefined predictors and any row with insufficient time remaining before midnight for the 300-second label. All tiers share the same surviving timestamps. Check every target by comparing the log ratio with a separately computed difference of log prices.

The regression target is 10,000 times the log midpoint change divided by the trailing 30-minute volatility in bps, with a 1 bp floor. Volatility is the square root of the sum of squared non-overlapping 5-second returns. Predictions are multiplied by the same observed scale at the signal time. Evaluation uses raw bps.

## Models and timing

- Ridge 0 uses 9 price, volatility, spread and microprice variables.
- Ridge 1 adds level-one queue imbalance and four normalized order-flow windows. Queue imbalance equals twice the baseline microprice skew. Its duplication can affect ridge shrinkage. The change between these two fits cannot isolate an independent queue effect.
- Ridge 2 includes 52 book columns, adding weighted five- and ten-level imbalance and per-rank flow at levels 2 through 10. The book-only tree model uses the same inputs.
- Ridge 3 and the full tree add eight trade-flow and intensity proxies. Each has a counterpart excluding RPI prints. These four models use the archive trade clock and remain ineligible for selection.

For each horizon the first 26 June days fit the inner training model. The final four June days select the ridge penalty or boosting iteration by scaled squared loss. Ridge standardizes within each fit and minimizes mean square loss plus the chosen penalty on standardized slopes. The [LightGBM training interface](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.train.html) uses a maximum of 200 rounds with 20 rounds of patience. All hyperparameters and the seed are in the study YAML.

Static fits use all June rows after tuning. Weekly comparisons start on July 1, then refit each Monday using the prior 14 complete UTC days. Tuning decisions remain fixed. Thus later weekly models can use earlier July observations. The weekly and static methods differ in both update frequency and window length.

## Scoring and selection

- Zero-benchmark R² is one minus forecast SSE divided by the sum of squared raw returns. An improvement over zero earns a positive score. Daily IC is the within-day time-series Pearson correlation, averaged equally across UTC days. IC IR divides by the sample standard deviation without annualization.
- Report both the 5-second base grid and the UTC-anchored non-overlapping subset spaced at max(5, horizon) seconds. The first two horizons already have no overlapping returns on the base grid.
- Report Bartlett Newey-West t statistics for the mean daily IC at three daily lags and for the mean squared-loss improvement at max(1, ceil(horizon / grid step)) time lags. Missing grid slots contribute zero centered score. The paired improvement uses static Ridge 0 on identical timestamps. These are descriptive statistics across correlated comparisons. Selection and multiple testing preclude treating a large t value as independent confirmation.
- The protocol evaluates eight models, two update schedules and six horizons. Among static book-only fits, require positive R² on both grids and positive mean base-grid daily IC. Rank surviving candidates by base-grid R². Preserve the same specification at 60 seconds as a reference. Quantiles use July predictions only. The 90th percentile of absolute signal is the single illustrative cutoff. No profit optimization is involved.
- Fixed-profile IC and signed midpoint movement reuse the chosen signal across horizons. The separate horizon regressions answer a different question. Midpoint changes exclude latency, depth, fees and execution. Signal persistence cannot determine net returns on its own.

The run-specific `freeze.yaml` is separate from the input configuration to keep its hash stable. A later test would need separately authorized held-out data, a matching feature order and the exact frozen modeling choices. No validation-to-test retention ratio is available yet.

## Post-selection attribution

After the primary comparison was frozen, three additional July diagnostics used the selected one-second tree specification. Each held the fitting period, sample, input scale and 200 boosting rounds constant. Inputs were price/volatility/spread only, then those inputs plus microprice skew, then the level-one feature set. A fourth fit with all ten levels must reproduce the original static forecasts exactly. The extra comparisons are recorded separately in `attribution.json` and cannot affect the primary result. The dashboard describes this specific run.
