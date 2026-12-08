# PREVAIL forecast — version v03 (8 December 2026)

v03 splits the v02 main report into 16 step notebooks. Each step solves one input that the simulation needs, shows
its evidence and calculation, and saves the result to a shared input ledger.

## Did any forecast number change? No.

Step 15 writes `outputs/results_main.json`. Apart from the version label, every value in it is identical to v02's:
stop for efficacy at the interim 11.9%, MACE-4 win by the full analysis 39.3%, final win if the trial continues 31.1%.
The appendix, the preview and the scenario report give the same numbers as in v02.

## The steps

| Step | Input it solves | v02 sections |
|---|---|---|
| 00 | Settings, seeds and tools | 0 |
| 01 | Event counts and timing (interim window: about 1,065-1,360 MACE-4 events) | 1, 2 |
| 02 | Noise of the test statistic (variance D/4) | 3 |
| 03 | Events added by counting all revascularizations (20-38%) | 4 |
| 04 | LDL-C path (31.5% in year 1, then 24.0-30.2%) | 5.1, first part |
| 05 | Lipid worth (0.78 ± 0.15, apoB-centred) | 5.1, second part |
| 06 | CTT benefit per mmol/L for each year | 5.2 |
| 07 | Delivery factor k (0.59 ± 0.20) and the CETP-inhibitor checks | 5.3, 5.4 |
| 08 | BROADWAY's MACE result as a weight (log HR −0.236, SE 0.193) | 5.5 |
| 09 | MACE-3 against MACE-4 (log ratio 1.23 ± 0.16) | 5.6, 5.7 |
| 10 | Event rates in recent trials; MACE-3 share | 6 |
| 11 | Interim and final boundaries; the double requirement | 7, 8 |
| 12 | The forecast | 9 |
| 13 | What a continue means; futility | 10 |
| 14 | Sensitivity | 11 |
| 15 | Frozen forecast, scoring, sources | 12, 13 |

Each step first runs the steps before it silently, so any step runs on its own from a fresh kernel and uses the same
data and random draws. Section numbers inside the steps are the v02 ones, so cross-references still hold.

`outputs/inputs_ledger.csv` lists every input with its value, unit, status (observed, company statement, assumed,
modelled) and source, and the step that made it (57 rows). `outputs/stepNN.json` holds each step's rows.

## Files

| File | What it is |
|---|---|
| `step00_settings.py` ... `step15_frozen_forecast.py`, `.ipynb` | The 16 step notebooks |
| `PREVAIL_appendix.py`, `.ipynb` | Appendix A1-A11 (runs the steps first) |
| `PREVAIL_preview.py`, `.ipynb` | Standalone preview, 20 pages (code copied from the steps) |
| `PREVAIL_scenario_A.py`, `.ipynb` | Scenario report on the 3 December broker case, 12 pages |
| `reports/stepNN_*_v03.pdf` / `.html` | One short report per step (4-9 pages each) |
| `reports/PREVAIL_steps_00-15_v03.pdf`, `.html` | All 16 step reports in one file (94 pages; the HTML has a linked contents list) |
| `reports/PREVAIL_appendix_v03.pdf`, `PREVAIL_preview_v03.pdf`, `PREVAIL_scenario_A_v03.pdf` | The other reports |
| `PREVAIL_v03_run_kit.zip` | Tested run kit: notebooks, .py files, requirements.txt, fonts/, sources/, HOW_TO_RUN.md, and every report as HTML |
| `outputs/` | Input ledger, step files, frozen forecast, key tables |
| `figures_*/` | Every chart as PNG (300 dpi) and PDF |

## Tests run

- Every step ran on its own from a clean kernel, with every `check(...)` assert active.
- Step 15's `results_main.json` equals v02's, value for value (only the version label differs).
- Appendix, preview and scenario ran from clean kernels on top of the steps; the preview's numbers equal the saved
  ones.
- The run kit was unzipped into an empty folder, installed into a fresh virtual environment, and every notebook ran.
- The excluded name appears nowhere in v03.

## Sources still to supply

1. PDF prints of the ClinicalTrials.gov record (with its last-verified date) and the EU CTR / EudraCT 2021-005092-39 record.
2. Optional for the event table: SPIRE-1/2, STRENGTH, ORION-4 results when published.
3. If it is ever disclosed: PREVAIL's statistical analysis plan or DSMB charter.

*Statistical forecast only. Not a prediction of committee or regulatory decisions. Not investment advice.*
