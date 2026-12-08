# PREVAIL forecast — version v05 (8 December 2026)

v05 changes **only the charts**. Every chart now states its finding in its title, uses one colour per entity across
all 16 steps, and nine new charts show how the model works and what drives the result. **No forecast number
changed**: the input ledger is identical to v04's in all 76 rows apart from the version tag, and the frozen forecast
equals v04's in every cell.

## The forecast (unchanged from v04)

| Quantity | Case A (main) | Measured alternative (v03) | Gap in obicetrapib's favour |
|---|---|---|---|
| Stop for efficacy at the interim | 68.9% | 11.9% | 57.0 points |
| MACE-4 crosses at the interim | 74.2% | 16.0% | 58.2 points |
| MACE-3 crosses at the interim | 75.1% | 21.7% | 53.4 points |
| MACE-4 win by the full analysis | 87.2% | 39.3% | 47.9 points |
| Final win if the trial continues | 58.8% | 31.1% | 27.7 points |
| Futility stop, if a dal-OUTCOMES-type rule applies | 10.3% | 37.7% | 27.5 points (lower is better) |

All values are modelled (200,000 worlds, seed 20261208).

## Colours in every chart

| Colour | Means |
|---|---|
| Plum `#442142` | Placebo |
| Teal `#3F8373` | Obicetrapib: its trial arm and its own trials (BROADWAY); a stop for efficacy |
| Gold `#B4A87D` | Case A, the main forecast |
| Dark grey `#585858`, dashed lines or open markers | The measured alternative |
| Black | Text, other trials, statistical bars |
| Light grey | Background ranges, "continue" or "no win" |

The brand colours are close in lightness (the palette check fails its chroma floor; dark grey against teal differs by
12.5 ΔE in normal vision), so wherever two of them must be told apart a second cue carries the difference: line style,
open against filled markers, hatching, or a direct label.

## New charts (9)

| Step | Chart | What it shows |
|---|---|---|
| 00 | `fig01_method_map` | How case A's inputs become one world's true effect, noisy test and decision, and how 200,000 worlds become a chance |
| 02 | `fig02_shortcut_check` | 400 simulated patient-level trials: the log-rank Z follows the shortcut's Normal curve (noise mean −0.05, SD 1.01) |
| 04 | `fig02_adherence_needed` | Case A's 36.5% in everyone randomized needs at least 91% of patients on the drug for the whole trial (99% if the on-treatment fall is 37%); BROADWAY had 88.9% at day 365 |
| 10 | `fig02_double_requirement` | 2,000 draws of the two interim test statistics: both cross in 84% of draws at a true HR of 0.80 and 10% at 0.92 |
| 12 | `fig02_events_needed` | Events a stop needs: 655 at HR 0.80, 1,182 at 0.85, 4,056 at 0.92 (50% chance) |
| 13 | `fig02_interim_outcomes` | Efficacy stop, futility stop and continue for both forecasts, with and without a dal-OUTCOMES-type rule |
| 14 | `fig02_bridge` | From case A to the alternative one change after another: k 0.59 → 30.7%; + BROADWAY's LDL-C fade → 12.3%; + apoB worth → 7.0%; + MACE-3 ratio → 5.7%; + BROADWAY weight → 6.1%; v03's other choices → 11.9% |
| 14 | `fig03_stop_by_k_and_ldl` | Stop chance over mean k 0.4-1.2 × LDL-C lowering 24-40%: a stop is more likely than not only when both are high (k 0.6 with 40%: 38%; 24% with k 1.2: 52%) |
| 15 | `fig01_case_a_vs_alternative` | The six headline outcomes side by side, with the gap in points |

The bridge and the grid are new calculations with case A's model and saved worlds; they change no forecast number.
The grid is saved as `outputs/table_stop_by_k_and_ldl.csv`.

## Revised charts (all 16 from v04)

| Step | Chart | Change |
|---|---|---|
| 01 | `fig01_event_accrual` | Case A's 1,200 and 1,530 as gold lines; interim window as a grey band; takeaway title |
| 01 | `fig02_cvot_ldl_vs_rate` | Placebo in plum, filled 3-point and open 4-point; PREVAIL's blinded rate as a black diamond; r = −0.26 in the title |
| 02 | `fig01_simulated_trial_km` | At-risk table with line keys; Z in the title |
| 03 | `fig01_event_mix` | Year 1 against later years as light and dark gold; a rule between MACE-3 types and revascularizations |
| 04 | `fig01_ldl_paths` | All BROADWAY marks teal; case A as a gold line; labels moved off the data |
| 05 | `fig01_worth_readings` | Values in the row labels; case A gold; alternative open and dashed |
| 06 | `fig01_hr_build` | The two-scale chart replaced by two stacked panels (HR per half-year; share of events) |
| 07 | `fig01_k_evidence` | Values in the row labels; BROADWAY's off-scale estimate as a teal arrow; case A and alternative lines |
| 08 | `fig01_broadway_weight` | Outline histograms (gold against dashed teal) with means in the key |
| 09 | `fig01_mace3_vs_mace4` | Case A gold band, alternative dashed, BROADWAY teal; labels on white patches |
| 10 | `fig01_bars` | Three bars as solid, dashed and dotted black; case A's counts as gold dots with leaders |
| 11 | `fig01_true_hr` | Both forecasts' medians and 80% ranges as rows above the histogram; no-benefit bar hatched |
| 11 | `fig02_outcomes` | Two stacked bars (stop, continue and win, no win) with white gaps |
| 12 | `fig01_stop_vs_true_hr` | Stop and MACE-4-alone curves in gold; the alternative's range in the lower panel |
| 13 | `fig01_early_stop_bias` | Stop and continue stacked; every world inside the bins |
| 14 | `fig01_one_at_a_time` | Filled dots for the stop chance, open diamonds for the win; lines from case A; both forecasts as reference lines |

Rules applied to every chart: a one-sentence takeaway title, left-aligned; one y scale (no two-scale charts); text in
black or dark grey, never in a series colour; a key or direct labels for every series; "lower = more benefit" on every
hazard-ratio axis; white gaps between touching bars. Each chart passed an automatic layout check (no overlapping or
cut text, no key on the data) and was then looked at by eye; the labels in step 09 sit on lines deliberately, on white
patches.

## The steps

| Step | What it solves | Case A numbers |
|---|---|---|
| 00 | settings, seeds, the map of the 17 numbers, how the model works | - |
| 01 | MACE-4 and MACE-3 events at the interim and the final; CVOT baseline LDL-C vs placebo rates | 8, 9, 10 |
| 02 | from patient records to a test statistic; the shortcut checked | - |
| 03 | what MACE-4 counts; the mix of event types | 6 (mix) |
| 04 | LDL-C lowering (36.5% on 103 mg/dL); the adherence it needs | 1, 17 |
| 05 | lipid worth (1.0) | 3 |
| 06 | CTT benefit per mmol/L by type and year; no benefit in months 0-6; event timing | 4, 5, 6 (timing) |
| 07 | delivered share of the statin benefit (k = 1.0 ± 0.25) | 2 |
| 08 | 10% chance of no benefit; BROADWAY's MACE result not used | 15, 16 |
| 09 | MACE-3 HR 0.01-0.07 below MACE-4's | 7 |
| 10 | bars (p < 0.01, p < 0.025), correlation 0.71, final bar z 1.97 | 11-14 |
| 11 | the forecast | - |
| 12 | events needed for a stop, and the chance of a stop | - |
| 13 | what "the trial continues" means; futility | - |
| 14 | case A against the measured alternative: one number at a time, the bridge, the k × LDL-C grid | - |
| 15 | frozen forecast, scoring, sources | - |

## Files

| File | What it is |
|---|---|
| `step00_settings_and_map.py` ... `step15_frozen_forecast.py`, `.ipynb` | The 16 step notebooks |
| `prevail.mplstyle` | The chart style every step loads (fonts, sizes, left-aligned titles, gridlines) |
| `inputs/` | The measured alternative's ledger, results and tables (from v03) |
| `outputs/` | Input ledger, worlds, frozen forecast, results, key tables |
| `reports/stepNN_*_v05.pdf` / `.html` | One no-code report per step |
| `reports/PREVAIL_steps_00-15_v05.pdf`, `.html` | All 16 step reports in one file |
| `PREVAIL_v05_run_kit.zip` | Tested run kit |
| `figures_stepNN/` | Every chart as PNG (300 dpi) and PDF |
| `sources/` | Cropped screenshots of the source pages |

## Tests run

- All 16 steps ran in order from an empty ledger, each in a clean kernel, with every check active; then each step ran
  alone on the full ledger. The ledger was the same after both passes.
- The v05 ledger equals v04's in all 76 rows apart from the version tag; the frozen forecast equals v04's.
- Every number quoted for the new charts has a plain `assert` (for example the bridge's 30.7% and 12.3%, the grid's
  case A cell equal to step 11's 68.9%, the 91% adherence and the 84% / 10% double-requirement shares).
- The run kit was unzipped into an empty folder, installed into a fresh virtual environment, and every notebook ran.
- The excluded name appears nowhere in v05.

## Sources still to supply

1. PDF prints of the ClinicalTrials.gov record and the EU CTR / EudraCT 2021-005092-39 record.
2. If disclosed: PREVAIL's statistical analysis plan or DSMB charter (the bars and any futility rule).
3. Any PREVAIL lipid data beyond baseline (tests case A's number 1).

*Statistical forecast only. Not a prediction of committee or regulatory decisions. Not investment advice.*
