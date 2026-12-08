# PREVAIL forecast — version v04 (8 December 2026)

v04 makes **case A** the main forecast: the 17 numbers of the analysis of 3 December 2026 (user decision, 8 December
2026). Each number has its own step, with its source, the case for it and the counter-evidence. The forecast of v02
and v03, built on measured values, is now the **measured alternative**; its notebooks stay unchanged in `v03/`.

## What changed, with the numbers

| Quantity | v03 (now the measured alternative) | v04 (case A, main) | Change |
|---|---|---|---|
| Stop for efficacy at the interim | 11.9% | 68.9% | +57.0 points |
| MACE-4 crosses at the interim | 16.0% | 74.2% | +58.2 points |
| MACE-3 crosses at the interim | 21.7% | 75.1% | +53.4 points |
| MACE-4 win by the full analysis | 39.3% | 87.2% | +47.9 points |
| Final win if the trial continues | 31.1% | 58.8% | +27.7 points |
| True interim MACE-4 HR, drug works (median) | 0.920 | 0.800 | −0.120 |
| Observed MACE-4 HR if stopped (median) | 0.833 | 0.782 | −0.051 |
| Futility stop, if a dal-OUTCOMES-type rule applies | 37.7% | 10.3% | −27.4 points |

All values are modelled (200,000 worlds, seed 20261208). Case A in v04 reproduces v03's run of case A exactly
(68.9% / 87.2%; the 3 December analysis published 67% / 87%).

**Why the two forecasts differ (step 14).** Two numbers carry almost the whole gap. Replacing case A's full
statin-trial benefit per mmol/L (k = 1.0) with what newer add-on drugs delivered (0.59) gives 30.7%. Replacing
LDL-C lowering held at 36.5% with BROADWAY's fade in everyone randomized gives 38.7%. Both together give 12.3%, close
to the alternative's 11.9%.

**New evidence used for case A.** BROADWAY's on-treatment LDL-C fall (37% at day 84, 35% at day 365; topline results
10 Dec 2024, slide 9) and its 11.1% drug discontinuation in year 1 (slide 6); the peer-reviewed pooled analysis of
BROADWAY and BROOKLYN (Nicholls et al., JACC 2025: LDL-C −37.8% vs −4.6%; MACE-4 HR 0.77, 0.60 in months 6-12); the
company's decomposition of BROADWAY's 21% MACE cut (investor presentation 4 Nov 2026, slide 23).

**New analysis.** Step 12 asks the question the other way round: how many events a stop needs at each true HR, and
which true HR the 1,200 interim events need (0.851 for an even chance, 0.808 for 80%). Averaging the exact stop chance
over the worlds gives the same 68.9% (68.7% against 68.9%, simulation noise).

## The steps

| Step | What it solves | Case A numbers |
|---|---|---|
| 00 | settings, seeds, the map of the 17 numbers | - |
| 01 | MACE-4 and MACE-3 events at the interim and the final; CVOT baseline LDL-C vs placebo rates | 8, 9, 10 |
| 02 | from patient records to a test statistic | - |
| 03 | what MACE-4 counts; the mix of event types | 6 (mix) |
| 04 | LDL-C lowering (36.5% on 103 mg/dL) | 1, 17 |
| 05 | lipid worth (1.0) | 3 |
| 06 | CTT benefit per mmol/L by type and year; no benefit in months 0-6; event timing | 4, 5, 6 (timing) |
| 07 | delivered share of the statin benefit (k = 1.0 ± 0.25) | 2 |
| 08 | 10% chance of no benefit; BROADWAY's MACE result not used | 15, 16 |
| 09 | MACE-3 HR 0.01-0.07 below MACE-4's | 7 |
| 10 | bars (p < 0.01, p < 0.025), correlation 0.71, final bar z 1.97 | 11-14 |
| 11 | the forecast | - |
| 12 | events needed for a stop, and the chance of a stop | - |
| 13 | what "the trial continues" means; futility | - |
| 14 | case A against the measured alternative, one number at a time | - |
| 15 | frozen forecast, scoring, sources | - |

## How the notebooks work now

- **No shared helpers.** Each step defines everything it uses: plain `assert` for every quoted number, plain
  matplotlib for every chart, `display(Image(...))` for each source screenshot. No step runs another step's code.
- **One ledger.** Each step reads earlier results from `outputs/inputs_ledger.csv` and adds its own rows, each with
  a unit, a status, a source and the measured alternative's value. Steps 12-14 also read the worlds that step 11 saves
  (`outputs/worlds_case_a.npz`).
- **Any step runs alone.** The kit ships with a full ledger, so you can open any step and run it from a fresh kernel.
- **Exploring.** Set `CHECK = False` at the top of a step to skip the checks of quoted numbers.
- **The measured alternative** is read as data from `inputs/` (copies of v03's ledger and results).

## Files

| File | What it is |
|---|---|
| `step00_settings_and_map.py` ... `step15_frozen_forecast.py`, `.ipynb` | The 16 step notebooks |
| `prevail.mplstyle` | The chart style every step loads (fonts, sizes, gridlines) |
| `inputs/` | The measured alternative's ledger, results and tables (from v03) |
| `outputs/` | Input ledger, worlds, frozen forecast, results, key tables |
| `reports/stepNN_*_v04.pdf` / `.html` | One no-code report per step |
| `reports/PREVAIL_steps_00-15_v04.pdf`, `.html` | All 16 step reports in one file |
| `PREVAIL_v04_run_kit.zip` | Tested run kit |
| `figures_stepNN/` | Every chart as PNG (300 dpi) and PDF |
| `sources/` | Cropped screenshots of the source pages |

v04 has no separate appendix, preview or scenario report: step 14 compares the two forecasts, step 15 holds the
record, and v03's reports remain the full documentation of the measured alternative.

## Tests run

- All 16 steps ran in order from an empty ledger, each in a clean kernel, with every check active.
- Each step then ran alone from a clean kernel on the full ledger.
- Step 11 reproduces v03's run of case A exactly; step 14 reproduces v03's one-at-a-time results for the five changes
  it computes (within 0.15 points) and step 11 exactly for its base row; step 12's two views agree within the noise.
- The run kit was unzipped into an empty folder, installed into a fresh virtual environment, and every notebook ran.
- The excluded name appears nowhere in v04.

## Sources still to supply

1. PDF prints of the ClinicalTrials.gov record and the EU CTR / EudraCT 2021-005092-39 record.
2. If disclosed: PREVAIL's statistical analysis plan or DSMB charter (the bars and any futility rule).
3. Any PREVAIL lipid data beyond baseline (tests case A's number 1).

*Statistical forecast only. Not a prediction of committee or regulatory decisions. Not investment advice.*
