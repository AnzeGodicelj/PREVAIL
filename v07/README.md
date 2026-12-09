# PREVAIL forecast — version v07 (9 December 2026; forecast frozen on 8 December 2026)

v07 makes the 3 December inputs **the base case** and treats every other set of inputs as an alternative scenario
with a stated reason why it is judged less likely. It adds the events needed for 80% power at the interim and at the
final, the source screenshots behind the LDL-C rule, a step on the trial populations, and a register of every
assumption. **No forecast number changed**: the 91 ledger rows of v06 hold the same numbers (six rows have renamed
labels; the version tag changed), and the frozen forecast equals v06's in every cell. v07 adds 8 ledger rows.

## The forecast (unchanged)

| Quantity | Base case | Measured-inputs scenario (v03) |
|---|---|---|
| Stop for efficacy at the interim | 68.9% | 11.9% |
| MACE-4 win by the full analysis | 87.2% | 39.3% |
| Final win if the trial continues | 58.8% | 31.1% |

All values are modelled (200,000 worlds, seed 20261208).

## What changed

**1. One base case; every other case is an alternative scenario (steps 00, 04, 05, 07, 14).**
"Case A" is now the base case and the "measured alternative" is the measured-inputs scenario. Step 14, Section 3
lists the ten alternative scenarios with the argument for judging each less likely, what speaks for the scenario, and
a rating of the argument.

| Alternative scenario | Stop chance | Change | Argument for judging it less likely |
|---|---|---|---|
| Benefit per mmol/L as add-on drugs delivered (k 0.59) | 30.7% | −38 points | weak |
| LDL-C fades as in BROADWAY (to 24%) | 38.7% | −30 points | weak |
| Lipid worth centred on apoB (0.78) | 48.5% | −20 points | moderate |
| LDL-C fade and k 0.59 together | 12.3% | −57 points | weak |
| The measured-inputs scenario (all of them) | 11.9% | −57 points | weak |
| Five others (MACE-3 rule, BROADWAY weight, effect from day 0, drawn counts, other bars) | 67.4% to 73.9% | −1.5 to +5 points | not needed |

"Weak" means: the evidence held in this project leans toward the scenario's value, and the base case keeps its value
as a working assumption (user decision). This is stated in the steps and is the main caution on the 68.9%.

**2. Events needed for 80% power, at the interim and at the final (step 12, Section 5, Figure 3).**

| True MACE-4 HR | Events for 80%: interim stop (both tests) | Interim, MACE-4 alone | Final test | Power with 1,200: interim stop | Power with 1,530: final test |
|---|---|---|---|---|---|
| 0.70 | 458 | 367 | 249 | 99.9% | 100% |
| 0.75 | 686 | 565 | 382 | 97.7% | 100% |
| 0.80 | 1,101 | 938 | 636 | 84.2% | 99.2% |
| 0.85 | 1,980 | 1,769 | 1,198 | 50.9% | 88.6% |
| 0.90 | 4,424 | 4,208 | 2,851 | 17.7% | 53.6% |
| 0.92 | 6,885 | 6,719 | 4,552 | 9.7% | 36.7% |
| 0.95 | 17,782 | 17,756 | 12,029 | 3.3% | 16.7% |

With the planned events PREVAIL has 80% power for a true hazard ratio of 0.808 at the interim (0.821 for MACE-4
alone) and 0.866 at the final. The hazard ratio is the average over the events of that analysis.

**3. Source screenshots for the LDL-C rule (step 07).** Step 07 now shows the CTT abstract and, for each of the five
add-on trials, the screenshots of its LDL-C difference and hazard ratio. Step 18 adds Table 1 of seven trial papers.

**4. New step 18: the trial populations behind the LDL-C rule.**

- Placebo event rates across eight trials do not follow baseline LDL-C (correlation −0.09). They follow the kind of
  patient and the events counted: a wide endpoint counted 1.40 to 2.05 times as many patients as a hard endpoint in
  the same trial. These things move PREVAIL's calendar, not its result.
- No trial or patient feature explains the k of the five add-on trials. A weighted line of k on baseline LDL-C is
  flat (−0.003 per 10 mg/dL; 95% interval −0.09 to +0.09) and reads k = 0.59 (0.45 to 0.74) at PREVAIL's 103 mg/dL.
- BROADWAY is the closest population (distance 0.32; five of six design features) and is too small to fix k. Among
  the large trials FOURIER (k 0.61) and REVEAL (k 0.66) are closest, each in a different way.
- Ways to adjust: fixed event counts (used), re-weighting subgroup results (used for diabetes, step 17),
  meta-regression (tried here), a risk score and matching with patient-level data (not possible with public data).
- PREVAIL's baseline is known only from company slides: age 65, LDL-C 103 mg/dL, diabetes 49%, earlier MI 50%.

**5. New step 19 and report: the assumptions of the forecast.** 32 numbered assumptions in seven families, each with
its value (read from the ledger), kind of statement, source, what it feeds, its alternative value and the stop
chance if the alternative is used; and ten structural assumptions. 14 are model judgments, 10 sponsor statements or
decisions, 1 empirical (the statin rule). Two carry the answer: k = 1.0 and a flat 36.5% LDL-C fall. Issued on its
own as `reports/PREVAIL_assumptions_v07.pdf`.

**6. `run_all_steps.py`** runs the 20 steps in order from an empty ledger and checks the two headline numbers.

## Tests run

- All 20 steps run twice from an empty ledger; the ledger (99 rows) is identical after the second pass.
- Ledger against v06: 91 shared rows, same numbers; frozen forecast identical.
- `tools/check_steps.py v07`: 20 steps, 0 problems (every code line commented; version lines; section endings).
- Layout check and visual check of the five new or changed charts.
- Run kit unpacked into a clean folder with a fresh Python environment: `python run_all_steps.py` passes.
- The excluded name does not occur in any v07 file.

## Open points

1. The arguments for k = 1.0 and for a flat 36.5% LDL-C fall are weak (step 14, Section 3). PREVAIL's own lipid
   data, or a company statement on LDL-C over time in everyone randomized, would settle the second.
2. PREVAIL's baseline characteristics are company statements; no baseline paper is in the project.
3. Step 18 names three pooled analyses and one risk score from a research report that are not in the project files;
   no number is taken from them. Adding the papers would let the step check them.
4. The primary endpoint wording differs between company documents (non-elective or all coronary
   revascularization); the base case's event counts follow the company's latest statements (step 01).
5. The offline Mac kit is tested on Linux with the same steps; it has not been run on a Mac.

## Files

- `step00_...py/.ipynb` to `step19_...py/.ipynb`: the 20 steps. `HOW_TO_RUN.md`: how to run them.
- `reports/PREVAIL_steps_00-19_v07.pdf` and `.html`: all steps, code hidden.
- `reports/PREVAIL_assumptions_v07.pdf` and `.html`: the assumptions report (step 19).
- `outputs/`: the ledger, the frozen forecast, the worlds file and the tables, including
  `table_events_for_80pct_power.csv`, `table_alternative_scenarios.csv`, `table_trial_populations.csv` and
  `table_assumption_register.csv`.
- `sources/`: 55 source screenshots. `PREVAIL_v07_run_kit.zip`: everything needed to run the steps.
