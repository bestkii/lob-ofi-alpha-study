# Reporting guide

The English Markdown source lives in `report/lob_ofi_research_report.md`. It uses one section per PDF page, with five numbered figure slots. The renderer reads the frozen July and August results and the exploratory Monday study. The figures are vector artwork with labeled quantities, direct values and shape or line-style differences. The report discusses the conditions under which passive and aggressive returns are measured.

## Local rendering

Run from the repository root after the checks in [Week 3](WEEK3.md). The packaged environment for research can build the interactive view and summary archive. The PDF script uses a separate existing ReportLab environment and Python's standard library. It does not require a change to the project runtime. The original build used ReportLab 4.4.9, Segoe UI, Georgia and Consolas. Review line wrapping if using another font environment.

```powershell
$env:PYTHONPATH = "src"
python -m lob_study.reporting.august_view
python -m lob_study.reporting.august_view --summary-only --output report/results/august.html
python -m lob_study.reporting.evidence
# With ReportLab available to the selected interpreter
python -m lob_study.reporting.paper --figures data/paper/figures
pdftoppm -png -scale-to 950 data/paper/Order-book-study.pdf data/paper/page
```

The HTML and archive default to `data/august/view`. The paper defaults to `data/paper`. The optional figure folder receives one vector PDF per chart. Render each using `pdftoppm -r 300 -singlefile -png <file.pdf> <prefix>` for a raster copy. The Markdown headings, numbers and paragraph layout are specific to this research release. Verify all table values against the matching run and inspect every rendered page before reuse.

## Scope

The interactive HTML is offline and embeds the complete execution grid. Model and horizon selection update the page. Fee, rule, direction, latency and size changes affect only the execution section. Unavailable month-end positions remain blank in the evidence tables. The dashboard reports the base fee intervals only at the matching fee settings.

The local evidence archive contains only selected summary tables, provenance hashes and method notes. Raw feeds, event tapes, models and per-order logs remain local. Each included file has an entry in `SHA256SUMS.txt` except the checksum list itself. The repository version of the HTML uses the summary export. It omits individual asset prices, detailed orders and the unpriced order records.
