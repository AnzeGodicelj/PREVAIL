# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PREVAIL step 15: Frozen forecast, scoring and sources
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** The numbers on record before the DSMB result, how they will be scored, and every source.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** A forecast is only worth something if it is written down before the result and scored after. This step freezes both forecasts, says how they will be scored, and lists the sources.
#
# **Words used here** (see also step 00, Section 4): Brier score (the squared distance between a forecast chance and what happened: 0 is perfect, 0.25 is what a 50% forecast always gets, 1 is the worst).
#
# **Python used here** (step 00, Section 3 has the basics): nothing new.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # read small text tables typed into this notebook
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display  # show tables

THIS_STEP = "15"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
ALT = json.loads(Path("inputs/v03_results_main.json").read_text())  # results of the measured-inputs scenario (v03)
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 15. Frozen forecast, scoring and sources
#
# **The question.** What exactly is on record before the DSMB result, and how will we know whether it was good?

# %% [markdown]
# ## Section 1. The frozen forecast
#
# **Why it matters.** A forecast is useful only if it is written down before the result and scored after it.
#
# **What we do.** We collect the main numbers of the base case (steps 11-13) and of the measured-inputs scenario (v03) in one
# table, and save them to `outputs/frozen_forecast_v08.csv` and `outputs/results_main.json`.

# %%
obs = VALUE["observed_hr4_if_stopped_pct"]  # the base case: observed HR if stopped, 10th/50th/90th percentile (step 11)
hr = VALUE["true_hr4_interim_works_pct"]  # the base case: true HR where the drug works (step 11)
alt_obs = ALT["observed_hr4_if_stopped_pct"]  # the scenario's observed HR if stopped
fut_alt = ALT["if_dal_outcomes_type_futility_rule"]  # the scenario's futility results
FROZEN = pd.DataFrame([
    ("Stop for efficacy at the interim", f"{100 * VALUE['p_stop_interim']:.1f}%", f"{100 * ALT['p_stop_interim']:.1f}%"),
    ("MACE-4 crosses at the interim", f"{100 * VALUE['p_mace4_cross_interim']:.1f}%", f"{100 * ALT['p_mace4_cross_interim']:.1f}%"),
    ("MACE-3 crosses at the interim", f"{100 * VALUE['p_mace3_cross_interim']:.1f}%", f"{100 * ALT['p_mace3_cross_interim']:.1f}%"),
    ("MACE-4 win by the full analysis", f"{100 * VALUE['p_win_by_full_analysis']:.1f}%", f"{100 * ALT['p_win_by_full_analysis']:.1f}%"),
    ("Final win if the trial continues", f"{100 * VALUE['p_win_at_final_if_continued']:.1f}%", f"{100 * ALT['p_win_at_final_if_continued']:.1f}%"),
    ("True interim MACE-4 HR, drug works (median, 80% range)", f"{hr[1]:.3f} ({hr[0]:.3f}-{hr[2]:.3f})", "0.920 (0.879-0.955)"),
    ("Observed MACE-4 HR if stopped (median, 80% range)", f"{obs[1]:.3f} ({obs[0]:.3f}-{obs[2]:.3f})", f"{alt_obs['50']:.3f} ({alt_obs['10']:.3f}-{alt_obs['90']:.3f})"),
    ("True MACE-4 HR for a 50% stop chance with 1,200 events", f"{VALUE['hr_needed_at_interim'][0]:.3f}", "0.853 (v03 bars)"),
    ("If a dal-OUTCOMES-type futility rule applies: futility stop", f"{100 * VALUE['p_futility_stop_dal_rule']:.1f}%", f"{100 * fut_alt['p_futility_stop']:.1f}%"),
    ("If that rule applies: final win after a continue", f"{100 * VALUE['p_win_after_continue_dal_rule']:.1f}%", f"{100 * fut_alt['p_win_at_final_if_continued']:.1f}%"),
], columns=["quantity", "base case", "measured-inputs scenario (v03)"])  # the frozen record
display(FROZEN)  # show it
FROZEN.to_csv("outputs/frozen_forecast_v08.csv", index=False)  # save it
RESULTS = {"version": VALUE["version"], "frozen_on": VALUE["as_of"], "n_worlds": VALUE["n_worlds"], "seed": VALUE["seed"],
           "main_forecast": "the base case (17 numbers of 3 Dec 2026; user decision 8 Dec 2026)",
           "p_stop_interim": VALUE["p_stop_interim"], "p_mace4_cross_interim": VALUE["p_mace4_cross_interim"],
           "p_mace3_cross_interim": VALUE["p_mace3_cross_interim"], "p_win_by_full_analysis": VALUE["p_win_by_full_analysis"],
           "p_win_at_final_if_continued": VALUE["p_win_at_final_if_continued"], "true_hr4_interim_works_pct_10_50_90": hr,
           "observed_hr4_if_stopped_pct_10_50_90": obs, "hr_needed_at_interim_50_80": VALUE["hr_needed_at_interim"],
           "if_dal_outcomes_type_futility_rule": {"p_futility_stop": VALUE["p_futility_stop_dal_rule"], "p_continue": VALUE["p_continue_dal_rule"],
                                                  "p_win_at_final_if_continued": VALUE["p_win_after_continue_dal_rule"]},
           "measured_scenario_v03": {"p_stop_interim": ALT["p_stop_interim"], "p_win_by_full_analysis": ALT["p_win_by_full_analysis"],
                                        "p_win_at_final_if_continued": ALT["p_win_at_final_if_continued"]}}  # the record as JSON
Path("outputs/results_main.json").write_text(json.dumps(RESULTS, indent=2))  # save it
if CHECK:  # stop if a quoted number moves
    assert FROZEN.iloc[0, 1] == "68.9%" and FROZEN.iloc[3, 1] == "87.2%" and FROZEN.iloc[0, 2] == "11.9%" and FROZEN.iloc[3, 2] == "39.3%"  # quoted below

# %% [markdown]

# %%
DUMB = pd.DataFrame([  # outcome, the base case, alternative, whether higher is better for obicetrapib
    ("Stop for efficacy at the interim", VALUE["p_stop_interim"], ALT["p_stop_interim"], True),
    ("MACE-4 crosses at the interim", VALUE["p_mace4_cross_interim"], ALT["p_mace4_cross_interim"], True),
    ("MACE-3 crosses at the interim", VALUE["p_mace3_cross_interim"], ALT["p_mace3_cross_interim"], True),
    ("MACE-4 win by the full analysis", VALUE["p_win_by_full_analysis"], ALT["p_win_by_full_analysis"], True),
    ("Final win if the trial continues", VALUE["p_win_at_final_if_continued"], ALT["p_win_at_final_if_continued"], True),
    ("Futility stop, if a dal-OUTCOMES-type rule applies", VALUE["p_futility_stop_dal_rule"], ALT["if_dal_outcomes_type_futility_rule"]["p_futility_stop"], False),
], columns=["outcome", "base_case", "alt", "higher_better"])  # the headline numbers
TYPED = VALUE["headline_typed_pct"]  # the headline numbers typed into step 00, Section 1
TYPED_ALT = json.loads(LEDGER.set_index("name").alternative["headline_typed_pct"])  # and the scenario's
if CHECK:  # stop if step 00's typed headline differs from the computed forecast
    for row in DUMB.itertuples():  # each headline outcome
        assert abs(TYPED[row.outcome] - 100 * row.base_case) < 0.05 and abs(TYPED_ALT[row.outcome] - 100 * row.alt) < 0.05, f"step 00's headline for '{row.outcome}' does not match the forecast"  # typed = computed
DUMB["gap"] = 100 * (DUMB.base_case - DUMB.alt) * np.where(DUMB.higher_better, 1, -1)  # points in obicetrapib's favour
fig, ax = plt.subplots(figsize=(6.5, 3.4))  # one chart
y = np.arange(len(DUMB))  # one row per outcome
ax.hlines(y, 100 * DUMB.alt, 100 * DUMB.base_case, color=GREY, lw=3)  # the gap
ax.plot(100 * DUMB.alt, y, "o", color=NOTE, mfc="white", mew=1.6, ms=8, label="Measured-inputs scenario (v03)")  # alternative: open dark grey
ax.plot(100 * DUMB.base_case, y, "o", color=GOLD, ms=9, mec="white", mew=1.0, label="Base case")  # the base case: gold
for yy, r in zip(y, DUMB.itertuples()):  # values beside the dots
    lo, hi = sorted([100 * r.base_case, 100 * r.alt])  # left and right ends
    ax.text(lo - 1.5, yy, f"{lo:.1f}", ha="right", va="center", fontsize=8, color=INK)  # left value
    ax.text(hi + 1.5, yy, f"{hi:.1f}", ha="left", va="center", fontsize=8, color=INK)  # right value
    ax.text(104, yy, f"{r.gap:+.1f}", ha="left", va="center", fontsize=8, color=INK)  # gap in obicetrapib's favour
ax.text(104, -0.85, "Points in\nobicetrapib's favour", fontsize=8, color=NOTE, va="bottom")  # column header
ax.set_yticks(y)  # one tick per outcome
ax.set_yticklabels(DUMB.outcome)  # outcome names
ax.invert_yaxis()  # first outcome on top
ax.set_xlim(0, 100)  # x range
ax.set_ylim(len(DUMB) - 0.4, -1.0)  # y range with room for the header
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=2)  # which dot is which, below the axis
ax.set_xlabel("Chance (%)")  # x axis
ax.set_title("On every outcome the base case is 27-58 points more favourable to obicetrapib than the scenario")  # takeaway
fig.savefig(FIG_DIR / "fig01_base_case_vs_scenario.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_base_case_vs_scenario.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart
if CHECK:  # stop if a quoted number moves
    assert abs(DUMB.gap.min() - 27.4) < 0.1 and abs(DUMB.gap.max() - 58.2) < 0.1, DUMB.gap  # quoted in the title as 27-58

# %% [markdown]
# **Figure 1.** The frozen forecasts side by side. Gold dots: the base case; open dark grey dots: the
# measured-inputs scenario (v03); the grey bar is the gap, and the right-hand column gives it in points in obicetrapib's
# favour (for a futility stop, lower is better for obicetrapib). Modelled; 200,000 worlds each, the same seed and noise.
# Source: steps 11 and 13; v03 results.
#
# **What it shows.** On 8 December 2026, the base case gives a 68.9% chance of a stop for efficacy at the
# interim and an 87.2% chance of a MACE-4 win by the full analysis. The measured-inputs scenario gives 11.9% and 39.3%.
# Both are on record. Every number is modelled; none is a PREVAIL observation.
#
# **What Section 1 showed.** The frozen record holds one base case and the measured-inputs scenario beside
# it, with the same definitions.

# %% [markdown]
# ## Section 2. The record of forecasts so far
#
# **The question.** How has the forecast moved, and why?

# %%
RECORD = pd.read_csv(io.StringIO("""date|version|stop at interim (%)|win by full analysis (%)|what it was
3 Dec 2026|analysis of 3 Dec, the base case|67|87|published; the same 17 numbers as v04-v08 (this model gives 68.9 and 87.2)
8 Dec 2026|v01|10.5|42.6|measured inputs, first version
8 Dec 2026|v02 = v03|11.9|39.3|measured inputs; now the measured-inputs scenario
8 Dec 2026|v04 = v05 = v06 = v07 = v08|68.9|87.2|one base case (user decision); v05 changes only the charts; v07 only the names and four sections; v08 only the sources shown in step 19; v06 the teaching text, the reviews and two new steps
"""), sep="|")  # the record of frozen forecasts
display(RECORD)  # show it
if CHECK:  # stop if a quoted number moves
    assert abs(RECORD.iloc[-1, 2] - round(100 * VALUE["p_stop_interim"], 1)) < 1e-9 and abs(RECORD.iloc[2, 2] - round(100 * ALT["p_stop_interim"], 1)) < 1e-9  # consistent with the results

# %% [markdown]
# **What Section 2 showed.** v04 fixed the base case and did not change the arithmetic, v05 changed only the charts, v07 only the names and four sections, v08 only the sources shown in step 19, and v06 the teaching text and two new steps (16 and 17): the base case and the measured
# alternative are both computed with the same worlds and noise, and step 14 shows that two numbers explain the gap.

# %% [markdown]
# ## Section 3. How the forecasts will be scored
#
# **The question.** When the DSMB result is public, how do we score each forecast?
#
# **What we do.** The **Brier score** is (forecast probability − outcome)², where the outcome is 1 if the event
# happens and 0 if not. Lower is better; 0 is perfect. We write down now what each forecast will score for each
# outcome.
#
# **Toy example.** A 70% forecast scores (0.7 − 1)² = 0.09 if the event happens and (0.7 − 0)² = 0.49 if not.

# %%
print(f"Toy: (0.7 - 1)^2 = {(0.7 - 1) ** 2:.2f}; (0.7 - 0)^2 = {0.7 ** 2:.2f}")  # toy result
p_a, p_alt = VALUE["p_stop_interim"], ALT["p_stop_interim"]  # the two stop forecasts
SCORES = pd.DataFrame({"interim outcome": ["stop for efficacy", "no stop for efficacy"],
                       "the base case Brier": [(p_a - 1) ** 2, p_a ** 2], "measured-inputs scenario Brier": [(p_alt - 1) ** 2, p_alt ** 2]})  # scores by outcome
display(SCORES.round(3))  # show them
if CHECK:  # stop if a quoted number moves
    assert abs(SCORES.iloc[0, 1] - 0.097) < 0.0005 and abs(SCORES.iloc[1, 1] - 0.474) < 0.0005  # quoted below
    assert abs(SCORES.iloc[0, 2] - 0.777) < 0.0005 and abs(SCORES.iloc[1, 2] - 0.014) < 0.0005  # quoted below

# %% [markdown]
# **What it shows.** If the trial stops for efficacy, the base case scores 0.097 and the scenario 0.777. If it does not,
# the base case scores 0.474 and the scenario 0.014. The interim decision is a sharp test between the two.
#
# **The checklist for the announcement.**
#
# 1. **Stop or not.** Score the base case and the measured-inputs scenario with the table above.
# 2. **If it stops:** compare the announced MACE-4 HR with the base case's 80% range for an observed HR after a stop
#    (0.713-0.838) and the scenario's (0.790-0.857). A stop with an HR near 0.85 fits the scenario's lucky worlds
#    better; an HR near 0.78 fits the base case.
# 3. **If it continues:** the base case's chance of a final win falls from 87.2% to 58.8%, and its share of no-benefit worlds
#    rises from 10% to 32% (step 13). If the company says a futility rule existed and was not met, the base case's final-win
#    chance after the continue is 86.3%.
# 4. **Anything disclosed about the bars or the futility rule:** re-run steps 10-15 with the new numbers.
#
# **What Section 3 showed.** The interim decision alone separates the base case from the measured-inputs scenario sharply; the announced HR and any
# disclosed rules add more.

# %% [markdown]
# ## Section 4. The input ledger
#
# **The question.** Which numbers did every step use, and what is the status of each?
#
# **What we do.** We show the ledger, with the measured-inputs scenario's value beside each input. The ledger is in
# `outputs/inputs_ledger.csv`.

# %%
display(LEDGER[["step", "name", "value", "status", "alternative"]])  # the full ledger
STATUS = LEDGER.status.str.split(r"[;(]").str[0].str.strip().value_counts()  # first word of each status
print(STATUS.to_string())  # how many inputs of each status
if CHECK:  # stop if a quoted number moves
    assert LEDGER.name.is_unique  # every input has one row

# %% [markdown]
# **What Section 4 showed.** Every input carries its status (observed, company statement, secondary, meeting notes,
# assumed or modelled) and its source.

# %% [markdown]
# ## Section 5. Sources
#
# **Peer-reviewed.** CTT Collaboration, Lancet 2010;376:1670-81 and web appendix
# (https://doi.org/10.1016/S0140-6736(10)61350-5). BROADWAY: Nicholls SJ et al., N Engl J Med 2025;393:51-62
# (https://doi.org/10.1056/NEJMoa2415820). Pooled analysis: Nicholls SJ et al., JACC 2025;86:1046-56
# (https://doi.org/10.1016/j.jacc.2025.07.056). Ference BA et al., JAMA 2017;318:947-56
# (https://doi.org/10.1001/jama.2017.11467). FOURIER, N Engl J Med 2017;376:1713-22. IMPROVE-IT, N Engl J Med
# 2015;372:2387-97. ODYSSEY OUTCOMES, N Engl J Med 2018;379:2097-107. CLEAR Outcomes, N Engl J Med 2023;388:1353-64.
# VESALIUS-CV, N Engl J Med 2026;394:117-28. REVEAL, N Engl J Med 2017;377:1217-27. ACCELERATE, N Engl J Med
# 2017;376:1933-42. ILLUMINATE, N Engl J Med 2007;357:2109-22. dal-OUTCOMES, N Engl J Med 2012;367:2089-99 and
# supplementary appendix. REDUCE-IT, N Engl J Med 2019;380:11-22.
#
# **Company statements** (https://ir.newamsterdampharma.com/). BROADWAY topline results, 10 December 2024; Investor
# Day, 5 August 2026; investor presentation as of 4 November 2026; press releases of 7 May and 4 November 2026; 10-Q
# for Q3 2026; transcripts of the update call (7 May 2026), the Goldman Sachs conference (9 June 2026), the conference
# of 30 November 2026 and the fireside chat after the AHA 2026 meeting.
#
# **Secondary, cited only by date.** Broker notes of 18 May, 8 September and 13 September 2026. The analysis of
# 3 December 2026 and its patient-level model (the 3 Dec model).
#
# **Not public.** The user's notes of a management meeting, 2 December 2026 (MACE-3 bar p < 0.025).
#
# **Registry.** ClinicalTrials.gov NCT05202509 (status UNKNOWN, out of date); EU CTR 2021-005092-39.
#
# **What Section 5 showed.** Each number in steps 01-14 traces to one of these sources or to a labelled modelling
# choice.

# %% [markdown]
# ### Check yourself
#
# 1. The base case gives a stop a 68.9% chance. What is its Brier score if the trial stops, and if it does not?
#
# <details><summary>Answer</summary>
#
# If it stops: (1 − 0.689)² = 0.097. If it does not: (0 − 0.689)² = 0.474.
#
# </details>
#
# 2. Why is a forecast frozen before the result?
#
# <details><summary>Answer</summary>
#
# So that it cannot be adjusted afterwards to look right. Only a forecast fixed in advance can be scored fairly.
#
# </details>
#
# ### Try one change
#
# **Predict:** which forecast would score better if the trial stops: one that said 50%, or the base case's 68.9%? The next cell computes the Brier scores of three forecasts for both outcomes.

# %%
for name, chance in [("a 50% forecast", 0.50), ("the base case", VALUE["p_stop_interim"]), ("the measured-inputs scenario", ALT["p_stop_interim"])]:  # three forecast chances of a stop
    print(f"{name:<25} Brier if the trial stops: {(1 - chance) ** 2:.3f}; if it does not: {(0 - chance) ** 2:.3f}")  # squared distance to the outcome

# %% [markdown]
# **Answer.** The base case scores better if the trial stops (0.097 against 0.250), and worse if it does not (0.474 against 0.250). A confident forecast wins more when right and loses more when wrong.

# %% [markdown]
# ### What step 15 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("frozen_p_stop_interim", round(VALUE["p_stop_interim"], 4), "probability", "modelled, frozen 8 Dec 2026", "Step 15", ALT["p_stop_interim"]),
    ("frozen_p_win_by_full_analysis", round(VALUE["p_win_by_full_analysis"], 4), "probability", "modelled, frozen 8 Dec 2026", "Step 15", ALT["p_win_by_full_analysis"]),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per result
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text
rows["alternative"] = rows["alternative"].map(json.dumps)  # the scenario's value as JSON text
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str)  # earlier rows
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 15 showed.** Frozen on 8 December 2026: the base case, gives a 68.9% chance of a stop for
# efficacy and an 87.2% chance of a MACE-4 win by the full analysis; the measured-inputs scenario gives 11.9% and 39.3%. A
# stop scores the base case 0.097 and the scenario 0.777; no stop scores them 0.474 and 0.014.
