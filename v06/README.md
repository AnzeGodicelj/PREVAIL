# PREVAIL forecast — version v06 (9 December 2026; forecast frozen on 8 December 2026)

v06 rewrites the notebooks for a reader who is new to statistics and to Python, adds a step that compares standard
and Bayesian statistics and a step on diabetes, and acts on a figure review and a code review of v05. **No forecast
number changed**: the 76 ledger rows of v05 are identical apart from the version tag, and the frozen forecast equals
v05's in every cell. v06 adds 15 ledger rows.

## The forecast (unchanged)

| Quantity | Case A (main) | Measured alternative (v03) |
|---|---|---|
| Stop for efficacy at the interim | 68.9% | 11.9% |
| MACE-4 win by the full analysis | 87.2% | 39.3% |
| Final win if the trial continues | 58.8% | 31.1% |

All values are modelled (200,000 worlds, seed 20261208).

## What changed

**1. Written for a beginner.**

- Step 00 now starts with the answer (Figure 1) and has two primers: the Python the steps use (names, lists, loops,
  functions, arrays, random numbers, tables, checks) and the statistics they use (a chance as a share of worlds, the
  Normal curve, the hazard ratio and its logarithm, Z, the p-value), each with a runnable example.
- Every step starts with "Before you start" (the idea in plain words, the words used, the Python used) and ends
  with "Check yourself" (questions with answers) and "Try one change" (a prediction, a cell that makes the change,
  and the answer). Every number in an answer has a check.
- Step 02 is rewritten around four named patients (A to D): a timeline, the risk set at each event, expected and
  observed events, the variance, the running score (1.0, variance 0.50, Z 1.41), two controlled edits (7/6 and
  17/36 by hand and in code), then the null distribution, the hazard ratio and its standard error, and only then
  the PREVAIL-sized trial. The fast log-rank function equals SciPy's to 6 decimals.

**2. New step 16: standard and Bayesian statistics on the same result.**

| Question | Standard | Bayesian |
|---|---|---|
| Chance of a stop | power: 84.2% at a true HR of 0.80, 7.8% at 0.92 | assurance: 68.9% (case A), 11.9% (alternative), 65.0% (enthusiast), 13.1% (sceptic) |
| A result exactly at the bar (HR 0.862) | two-sided p = 0.01 | chance of a benefit 99.1% to 99.9% across five priors |
| Size of the effect at the bar | 0.862 (0.770-0.965) | 0.830 (case A), 0.882 (sceptic), 0.906 (alternative) |
| After an early stop | reported HR too good by 1.6% (case A worlds) to 8% (alternative worlds) | right on average under the world's own prior |
| k from five add-on trials | 0.59 (0.45-0.73); new drug 0.36-0.82 | 0.61 (0.40-0.85); new drug 0.21-1.06; chance of k ≥ 1.0: 3.4% |
| If the drug does nothing | false stop 0.2%, false win 2.4% | no such guarantee without a prior |

Verdict: neither is better in general. Use the standard test for the verdict (regulators do), and the Bayesian
reading for the chance of success and the size of the effect. With 1,200 events the two agree on direction and
differ on size; the difference is the prior.

**3. New step 17: diabetes.**

- Diabetes raises the event rate 1.2 to 1.65 times. That moves the date of the interim, not its result.
- It does not weaken the relative benefit: ratio of hazard ratios (with ÷ without diabetes) 1.03 (0.96-1.09) in 26
  statin trials (CTT); 0.90 (0.84-0.97) pooled over IMPROVE-IT, CLEAR Outcomes, REVEAL and ACCELERATE (subgroup
  evidence; one value derived, one with approximate errors).
- For PREVAIL (40-50% diabetes; user's figure, not yet from a primary source): no change on the statin evidence; if
  the benefit is 10% better with diabetes, case A's stop chance would be 77.5% (+8.6 points). Not in the forecast.

**4. A finding to note (step 04, Section 4).** BROADWAY's supplementary Figure S3B gives the LDL-C fall by baseline
LDL-C: 44.5% below 70 mg/dL, 35.5% at 70 to below 100, and 24.7% at 100 mg/dL or more. PREVAIL's mean baseline is
103 mg/dL. Exploratory, and it points against case A's 36.5%. Case A is unchanged (user decision).

**5. Reviews acted on** (`review/`).

- Figure review: the answer now comes first; seven missing charts added; no chart cut. One piece of advice is open
  (a chart of single worlds in step 11).
- Code review: 12 findings; 10 fixed, 1 kept and explained, 1 partly fixed. New `tools/check_steps.py` fails if the
  repeated setup lines drift apart, a code line has no comment, or the excluded name appears.

## The steps

| Step | What it solves |
|---|---|
| 00 | the answer first; Python and statistics primers; settings; the map of the 17 numbers |
| 01 | events at the interim and the final; **table of baseline LDL-C against placebo event rates** (nine trials) |
| 02 | from four patients to the log-rank test, the hazard ratio and its standard error |
| 03 | what MACE-4 counts; the mix of event types |
| 04 | LDL-C lowering (36.5% on 103 mg/dL); the adherence it needs; the fall by baseline LDL-C |
| 05 | lipid worth |
| 06 | benefit per mmol/L by type and year; the 6-month delay; event timing |
| 07 | k: the share of the statin benefit delivered |
| 08 | the chance of no benefit; BROADWAY's MACE result |
| 09 | MACE-3 effect against MACE-4 effect |
| 10 | the bars and the correlation of the two tests |
| 11 | the forecast |
| 12 | events needed for a stop |
| 13 | what stop and continue mean; futility |
| 14 | case A against the measured alternative |
| 15 | frozen forecast, scoring, sources |
| 16 | standard and Bayesian statistics compared |
| 17 | diabetes and the hazard ratio |

## Files

| File | What it is |
|---|---|
| `step00_...py` to `step17_...py`, `.ipynb` | The 18 step notebooks |
| `review/` | `brief.json`, `review.json` (figure review), `code_review.md` |
| `outputs/` | Ledger (91 rows), worlds, frozen forecast, tables (new: `table_diabetes_sensitivity.csv`) |
| `reports/` | One no-code report per step, and all steps in one file (HTML and PDF) |
| `PREVAIL_v06_run_kit.zip` | Tested run kit |
| `figures_stepNN/` | 36 charts as PNG and PDF (v05 had 25) |
| `sources/` | Source screenshots (9 new: diabetes subgroups and BROADWAY's LDL-C subgroups) |

## Tests run

- All 18 steps ran in order from an empty ledger, each in a clean kernel, with every check on; a second full run
  left the ledger unchanged.
- Ledger: 76 rows shared with v05, all identical apart from the version tag; frozen forecast identical to v05.
- `python tools/check_steps.py v06`: 18 steps, 0 problems.
- Hand cases: four patients (1.0, 0.50; 7/6, 17/36); false-win chance if the drug does nothing (2.4%).
- New charts passed the automatic layout check and were looked at.
- The run kit was unzipped into an empty folder, installed into a fresh virtual environment, and every notebook ran.
- The excluded name appears nowhere in v06.

## Open points

1. PREVAIL's diabetes share needs a primary source (the user's 40-50% is used).
2. Step 16's literature citations come from a search of 9 December 2026 and were not re-checked against the papers.
3. The diabetes analyses of FOURIER and ODYSSEY OUTCOMES, and CTT's 2008 diabetes paper, are not in the project.
4. The figure-review brief (`review/brief.json`) was derived by the reviewer and is not yet confirmed by the user.
5. Sources still to supply, as before: registry prints, PREVAIL's analysis plan or DSMB charter, PREVAIL lipid data.

*Statistical forecast only. Not a prediction of committee or regulatory decisions. Not investment advice.*
