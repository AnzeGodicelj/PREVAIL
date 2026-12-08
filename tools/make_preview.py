"""Build v01/PREVAIL_preview.py: short standalone preview whose code cells are copied verbatim from the main report.

Copying the code (not importing it) keeps the preview standalone while guaranteeing the same numbers.
Usage: python tools/make_preview.py
"""
from pathlib import Path

import jupytext
from nbformat.v4 import new_markdown_cell, new_code_cell

ROOT = Path(__file__).resolve().parents[1] / "v01"
main = jupytext.read(ROOT / "PREVAIL_main.py")
code = [c for c in main.cells if c.cell_type == "code"]


def grab(marker):
    """Return the source of the single main-report code cell that contains `marker`."""
    hits = [c.source for c in code if marker in c.source]
    assert len(hits) == 1, (marker, len(hits))
    return hits[0]


def md(text):
    return new_markdown_cell(text.strip("\n"))


cells = []
cells.append(md("""
# PREVAIL forecast: short preview

**Preview, version v01.** Frozen on 8 December 2026. No PREVAIL outcome data are public on this date.

This preview gives the key findings of the main report in about 20 pages. It has its own data and code (copied from
the main report) and runs on its own. Its last section checks that its numbers match the main report.

**What changed in version 01.** First version under the new brief: a new, independent analysis from primary sources.
Every forecast number changed compared with the work of 3 December 2026.

**The answer in one paragraph.** PREVAIL compares obicetrapib with placebo in 9,541 patients with atherosclerotic
disease. We forecast a **10% chance that the trial stops for efficacy at the interim** (DSMB review, 1Q 2027) and a
**43% chance of a win on the primary endpoint (MACE-4) by the full analysis**. If the trial continues, the chance of a
final win is 36%. All three numbers are modelled. The main reason the chances are modest: the lipid evidence predicts a
true hazard ratio near 0.91, while a stop needs an observed hazard ratio of about 0.86 or lower on MACE-4 and about
0.85 on MACE-3.
"""))
cells.append(md("""
## Section P0. Settings and tools

**The question.** Which settings control the numbers?

**Why it matters.** The reader can change a setting and re-run the preview.

**What we do.** We set the seeds, the number of simulated worlds, the colours and the chart tools. These are the same
as in the main report.
"""))
cells.append(new_code_cell(grab('VERSION = "v01"').replace('FIG_DIR = Path("figures_main")', 'FIG_DIR = Path("figures_preview")')))
cells.append(md("""
## Section P1. How many events, and when

**The question.** How many MACE-4 events will the interim and the full analysis include?

**Why it matters.** In an event-driven trial, the number of events (first heart attacks, strokes, coronary deaths
and coronary revascularizations), not the number of patients, sets the power. The event targets are not public.

**What we do.** We follow 26 monthly enrolment groups (March 2022 to April 2024). Each patient has a first-event rate
of 4.5 per 100 patient-years in year 1 (the company's blinded chart) and 3.0 to 4.2 later (the company said "lower than
expected"; the range is a modelling choice). We add up the expected events on each day.

**Toy example: an event-driven trial.** 1,000 patients with 5 events per 100 patient-years reach 100 events in about
2.1 years; at 4 per 100 patient-years they need about 2.6 years. The event target fixes the evidence; the rate fixes
the date.
"""))
cells.append(new_code_cell(grab("AXIS_ZERO_PX")))
cells.append(new_code_cell(grab('show_plot("event_accrual"')))
cells.append(new_code_cell(grab("MEDIAN_FU_DEC1 =")))
cells.append(md("""
**What it shows.** The 4Q 2026 interim window holds about 1,065 to 1,360 MACE-4 events (modelled). The final adds
25-30% (company statement).

**What Section P1 showed.** The interim will include about 1,065 to 1,360 MACE-4 events and the final 25-30% more.
A lower event rate delays the analysis; it does not weaken it.
"""))
cells.append(md("""
## Section P2. The expected effect

**The question.** What hazard ratio should we expect from obicetrapib's lipid lowering?

**Why it matters.** The chance of a stop depends mostly on the true hazard ratio (HR: how fast events happen on
obicetrapib, compared with placebo).

**What we do.** Four steps. (1) BROADWAY gives obicetrapib's placebo-adjusted LDL-C fall: 31.5% averaged over year 1,
24-30% later. apoB falls only 0.57 times as much. (2) The Cholesterol Treatment Trialists' (CTT) meta-analysis gives
the risk cut per mmol/L of LDL-C, smaller in year 1 than later (the lag). (3) Five newer add-on drugs delivered on
average 64% of the CTT-predicted benefit (the delivery factor k). (4) BROADWAY's own noisy MACE result (HR 0.79)
reweights the simulated worlds a little toward a working drug.

**Toy example: the LDL-to-risk relationship with a lag.** A drug lowers LDL-C by 0.5 mmol/L. In year 1 the rate ratio
is 0.88^0.5 = 0.94; later it is 0.77^0.5 = 0.88. A trial with 30% of its events in year 1 sees an HR of about 0.90.
"""))
cells.append(new_code_cell(grab("toy_ldl, toy_fall = 103.0, 0.30")))
cells.append(new_code_cell(grab("toy_d = 0.5")))
cells.append(new_code_cell(grab("BROADWAY = pd.read_csv")))
cells.append(new_code_cell(grab('show_plot("broadway_lipid_path"')))
cells.append(new_code_cell(grab("CTT = pd.read_csv")))
cells.append(new_code_cell(grab('show_plot("ctt_lag"')))
cells.append(new_code_cell(grab("ADDON = pd.read_csv")))
cells.append(new_code_cell(grab('show_plot("addon_calibration"')))
cells.append(new_code_cell(grab("CETP = pd.read_csv")))
cells.append(new_code_cell(grab("LHR_BW_OBS = np.log(0.79)")))
cells.append(md("""
**What it shows.** Obicetrapib keeps a sizeable LDL-C fall, but its apoB fall is small. Newer add-on drugs delivered
about 64% of the statin-based benefit per mmol/L (spread 0.22 across five trials). The same method predicts REVEAL
(anacetrapib) well: 0.94 predicted against 0.93 observed.

**What Section P2 showed.** The lipid evidence points to a true MACE-4 hazard ratio near 0.91 at the interim, with an
80% range of about 0.88 to 0.95 when the drug works (Section P5).
"""))
cells.append(md("""
## Section P3. Baseline LDL-C and placebo event rates in recent outcome trials

**The question.** How do placebo event rates in recent lipid-lowering outcome trials relate to their baseline LDL-C?

**Why it matters.** The company says PREVAIL's blinded event rates are lower than in other trials. This table puts the
published numbers side by side.

**What we do.** We type in, from each paper, the control arm's baseline LDL-C, follow-up and event counts, and convert
them to events per 100 patient-years (PY).

**Toy example: a count to a rate.** 120 events in 1,000 patients over a median of 3 years is 120 / 3,000 = 4.0 events
per 100 patient-years.
"""))
cells.append(new_code_cell(grab("CVOT = pd.read_csv")))
cells.append(new_code_cell(grab('show_plot("cvot_ldl_vs_rate"')))
cells.append(new_code_cell(grab('show_plot("blinded_two_readings"')))
cells.append(md("""
**What it shows.** Control-arm 3-point rates run from 1.7 (VESALIUS-CV) to 4.0 per 100 patient-years (ODYSSEY
OUTCOMES). Baseline LDL-C does not predict the rate (correlation −0.26 across 8 trials); population risk does.
PREVAIL's blinded year-1 MACE-4 rate (4.5, both arms) is ordinary. The second chart shows why a lower blinded rate in
year 2 cannot prove a drug effect: a pooled rate is the average of both arms, so a lower placebo rate and a stronger drug
effect give the same pooled number.

**What Section P3 showed.** In recent outcome trials, the placebo event rate depends on who is enrolled, not on
baseline LDL-C. PREVAIL's blinded rate does not, by itself, signal a drug effect.
"""))
cells.append(md("""
## Section P4. The interim bar

**The question.** Which observed hazard ratios clear the interim bar?

**Why it matters.** A stop needs MACE-4 at p < 0.01 (company statement) and a significant MACE-3 (threshold not public).

**What we do.** We compute the observed HR needed at 1,200 MACE-4 and 690 MACE-3 events for several plausible
group-sequential rules. The main forecast uses p < 0.01 two-sided for MACE-4 and an O'Brien-Fleming-type bar for
MACE-3.

**Toy example: two looks.** Testing twice at p < 0.05 gives an 8% false-win chance, not 5%. A stricter bar at the first
look keeps the total at 5%.
"""))
cells.append(new_code_cell(grab("def interim_z")))
cells.append(new_code_cell(grab('show_plot("boundaries"')))
cells.append(md("""
**What it shows.** MACE-4 needs an observed HR of 0.862 or lower; MACE-3 needs 0.845 (O'Brien-Fleming-type) or 0.822
(p < 0.01). The final MACE-4 test then needs two-sided p < 0.049.

**What Section P4 showed.** The interim bar is an observed HR of about 0.86 for MACE-4 and 0.82-0.85 for MACE-3.
"""))
cells.append(md("""
## Section P5. The forecast

**The question.** What are the chances of a stop at the interim and of a win by the full analysis?

**Why it matters.** These are the two decisions forecast here.

**What we do.** We simulate 200,000 possible worlds. Each draws every uncertain input, computes the true hazard ratios,
and draws noisy test results at the interim and the final.

**Toy example: noise around the truth.** With 1,200 events, the standard error of a log hazard ratio is 2/√1,200 =
0.058. A true HR of 0.91 gives an observed HR between about 0.81 and 1.02 in 95% of trials.
"""))
cells.append(new_code_cell('''toy_se = 2 / np.sqrt(1200)  # toy: standard error of a log HR with 1,200 events
toy_lo, toy_hi = np.exp(np.log(0.91) + np.array([-1.96, 1.96]) * toy_se)  # toy: 95% range of the observed HR
print(f"Toy: true HR 0.91, observed HR between {toy_lo:.2f} and {toy_hi:.2f} in 95% of trials")  # toy result
check("toy_obs_lo", toy_lo, 0.81, 0.005)  # quoted above
check("toy_obs_hi", toy_hi, 1.02, 0.005)  # quoted above'''))
cells.append(new_code_cell(grab("def forecast(")))
cells.append(new_code_cell(grab("def wmean(")))
cells.append(new_code_cell(grab("HR_TABLE = pd.DataFrame")))
cells.append(new_code_cell(grab('show_plot("hr_forecast"')))
cells.append(new_code_cell(grab('show_plot("chances"')))
cells.append(new_code_cell(grab('show_plot("expected_km"')))
cells.append(new_code_cell('''cont, sel_s = ~W["stop"], W["stop"]  # worlds that continue; worlds that stop
obs_stop = wq(np.exp(-2 * W["z4i"][sel_s] / np.sqrt(W["d4i"][sel_s])), WT[sel_s], [10, 50, 90])  # observed MACE-4 HR if stopped
obs_fin = wq(np.exp(-2 * W["z4f"][cont] / np.sqrt(W["d4f"][cont])), WT[cont], [10, 50, 90])  # observed MACE-4 HR at the final if continued
print(f"Observed MACE-4 HR if stopped: median {obs_stop[1]:.3f} (80% range {obs_stop[0]:.3f}-{obs_stop[2]:.3f})")  # print
print(f"Observed MACE-4 HR at the final if continued: median {obs_fin[1]:.3f} (80% range {obs_fin[0]:.3f}-{obs_fin[2]:.3f})")  # print
for name, value, quoted in [("stop_10", obs_stop[0], 0.785), ("stop_50", obs_stop[1], 0.828), ("stop_90", obs_stop[2], 0.856),
                            ("fin_10", obs_fin[0], 0.862), ("fin_50", obs_fin[1], 0.923), ("fin_90", obs_fin[2], 1.001)]:  # quoted in Section P7
    check(name, value, quoted, 0.001)  # stop if a quoted number moves'''))
cells.append(md("""
**What it shows.** A **10% chance of a stop at the interim** (10.5%) and a **43% chance of a MACE-4 win by the full
analysis** (42.6%); 36% if the trial continues. The median true MACE-4 HR is 0.913 in the worlds where the drug works.

**What Section P5 showed.** The stop chance is about 10% and the win chance by the full analysis about 43%, because the
typical true effect (HR about 0.91) is weaker than the effect a stop needs to observe (about 0.86).
"""))
cells.append(md("""
## Section P6. What moves the answer

**The question.** Which assumptions move the forecast most?

**Why it matters.** It tells the reader which evidence to watch.

**What we do.** We change one setting at a time, with the same random draws.

**Toy example: ranking assumptions.** If one change moves a forecast by 15 points and another by 1 point, research the
first one first.
"""))
cells.append(new_code_cell(grab("SENS = [")))
cells.append(new_code_cell(grab('show_plot("sensitivity"')))
cells.append(md("""
**What it shows.** The delivery factor k moves the answer most (stop 4% to 25%, win 27% to 74%), then the lipid worth
(apoB against LDL-C) and the lag. The event rate hardly matters.

**What Section P6 showed.** The forecast turns on how much benefit per mmol/L obicetrapib delivers. Under every single
change, a stop stays unlikely.

## Section P7. Frozen forecast and scoring

| Quantity | Forecast (8 Dec 2026, v01) |
|---|---|
| Stop for efficacy at the interim | 10% (10.5%) |
| MACE-4 win by the full analysis | 43% (42.6%) |
| Final win if the trial continues | 36% (35.8%) |
| Observed MACE-4 HR if stopped | median 0.828, 80% range 0.785-0.856 |
| Observed MACE-4 HR at the final if continued | median 0.923, 80% range 0.862-1.001 |

**Scoring at the interim:** Brier score (outcome − 0.105)², where the outcome is 1 for a stop. If stopped, check the
observed MACE-4 HR against 0.785-0.856. If continued, the chance of a final win becomes 36%.

**What Section P7 showed.** The forecast is frozen with its date and a scoring rule written before the readout.
"""))
cells.append(md("""
## Section P8. Check against the main report

**The question.** Do the preview's numbers match the main report's?

**Why it matters.** The preview must not drift from the main report.

**What we do.** We read the main report's saved results (`outputs/results_main.json`, written when the main report
runs) and compare. Run the main report first.

**Toy example: a match check.** 10.48% and 10.48% match; 10.48% and 10.9% do not.
"""))
cells.append(new_code_cell('''MAIN_SAVED = json.loads((OUT_DIR / "results_main.json").read_text(encoding="utf-8"))  # the main report's frozen results
pairs = {"p_stop_interim": P_STOP, "p_win_by_full_analysis": P_SUCCESS, "p_win_at_final_if_continued": P_WIN_IF_CONT,
         "p_mace4_cross_interim": P_CROSS4, "p_mace3_cross_interim": P_CROSS3}  # preview values to compare
for key, value in pairs.items():  # each headline number
    assert abs(value - MAIN_SAVED[key]) < 1e-4, f"{key}: preview {value:.4f}, main {MAIN_SAVED[key]}"  # stop if they differ
    print(f"{key}: preview {value:.4f} = main {MAIN_SAVED[key]:.4f}")  # print the match
assert MAIN_SAVED["version"] == VERSION, "versions differ"  # same version
print("All preview numbers match the main report.")  # result'''))
cells.append(md("""
**What it shows.** Every headline number of the preview equals the main report's saved number.

**What Section P8 showed.** The preview and the main report agree.

## Sources

The preview uses the primary sources listed in the main report, Section 13: the BROADWAY, REVEAL, ACCELERATE,
FOURIER, ODYSSEY OUTCOMES, IMPROVE-IT, CLEAR Outcomes, REDUCE-IT and VESALIUS-CV papers (NEJM), the CTT 2010
meta-analysis (Lancet), NewAmsterdam's press releases of 7 May and 4 November 2026, its investor presentations of
5 August and 4 November 2026, the transcript of 30 November 2026 and the ClinicalTrials.gov record NCT05202509.

- BROADWAY: https://doi.org/10.1056/NEJMoa2415820
- CTT 2010: https://doi.org/10.1016/S0140-6736(10)61350-5
- REVEAL: https://doi.org/10.1056/NEJMoa1706444
- ACCELERATE: https://doi.org/10.1056/NEJMoa1609581
- FOURIER: https://doi.org/10.1056/NEJMoa1615664
- ODYSSEY OUTCOMES: https://doi.org/10.1056/NEJMoa1801174
- IMPROVE-IT: https://doi.org/10.1056/NEJMoa1410489
- CLEAR Outcomes: https://doi.org/10.1056/NEJMoa2215024
- REDUCE-IT: https://doi.org/10.1056/NEJMoa1812792
- VESALIUS-CV: https://doi.org/10.1056/NEJMoa2514428
- PREVAIL registry: https://clinicaltrials.gov/study/NCT05202509
- Transcript of 30 Nov 2026: https://www.investing.com/news/transcripts/newamsterdam-pharma-at-healthconx-interim-data-could-speed-launch-93CH-5056720
- Press release 7 May 2026: https://finviz.com/news/351832/newamsterdam-pharma-provides-corporate-update-and-reports-first-quarter-financial-results
- Press release 4 Nov 2026: https://finviz.com/news/415306/newamsterdam-pharma-provides-corporate-update-and-reports-third-quarter-financial-results
"""))

nb = jupytext.read(ROOT / "PREVAIL_main.py")
nb.cells = cells
jupytext.write(nb, ROOT / "PREVAIL_preview.py", fmt="py:percent")
print("wrote", ROOT / "PREVAIL_preview.py", len(cells), "cells")
