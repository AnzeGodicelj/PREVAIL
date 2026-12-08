# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PREVAIL step 09: MACE-3 against MACE-4
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How MACE-3's effect relates to MACE-4's, from trials that report both.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("09", globals())  # run steps 01 to 08 silently, once per kernel
THIS_STEP = "09"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 09. MACE-3 against MACE-4
#
# **The question.** How MACE-3's effect relates to MACE-4's, from trials that report both.

# %% [markdown]
# ### 5.6 MACE-3 against MACE-4: what six outcome trials show
#
# **What we do.** We need MACE-3's effect relative to MACE-4's. CTT gives rate ratios by event type, but building MACE-3
# from them makes MACE-3 slightly weaker than MACE-4 (revascularization has the largest late CTT effect). The outcome
# trials themselves show the opposite. We type in, from six papers, the hazard ratio for a 3-point composite (hard
# events) and for a wider 4- or 5-point composite (with revascularization) in the same trial. For each trial we compute
# the **log ratio** r = ln(HR, 3-point) / ln(HR, 4-point): how much larger the 3-point effect is on the log scale.
# ACCELERATE's 4-point HR (1.01) is above 1, so its ratio has no meaning; we keep it in the table and in a pooled check.
#
# **Toy example: a log ratio.** A drug has a MACE-4 HR of 0.85 (log −0.163). If MACE-3's log effect is 1.23 times as
# large, MACE-3's HR is exp(1.23 × −0.163) = 0.82. The gap is 0.03.

# %%
toy_hr3 = np.exp(1.23 * np.log(0.85))  # toy: MACE-3 HR from a log ratio of 1.23
print(f"Toy: MACE-3 HR = exp(1.23 x ln 0.85) = {toy_hr3:.3f}; gap {0.85 - toy_hr3:.3f}")  # toy result
PAIRS = pd.read_csv(io.StringIO("""trial|hr3|hr4|three_point|wider_composite|source
FOURIER|0.80|0.83|CV death, MI or stroke|coronary death, MI, stroke or coronary revascularization (CTTC)|NEJM 2017;376:1713-22, Table 2 p.1718
VESALIUS-CV|0.75|0.81|CHD death, MI or ischaemic stroke|3-point plus ischaemia-driven arterial revascularization|NEJM 2026;394:117-28, abstract p.117
CLEAR Outcomes|0.85|0.87|CV death, non-fatal stroke or non-fatal MI|CV death, MI, stroke or coronary revascularization|NEJM 2023;388:1353-64, abstract p.1353
IMPROVE-IT|0.90|0.928|CV death, MI or stroke|CHD death, MI, stroke or coronary revascularization >=30 days|NEJM 2015;372:2387-97, Table 2 p.2393
REVEAL|0.93|0.93|coronary death, MI or presumed ischaemic stroke|major coronary event or presumed ischaemic stroke|NEJM 2017;377:1217-27, Figure 2 p.1224
ACCELERATE|0.97|1.01|CV death, MI or stroke|CV death, MI, stroke, unstable angina or coronary revascularization|NEJM 2017;376:1933-42, Table 2 p.1939
"""), sep="|")  # control-adjusted hazard ratios in the same trial (observed)
PAIRS["gap"] = PAIRS.hr4 - PAIRS.hr3  # 4-point HR minus 3-point HR
PAIRS["log_ratio"] = np.where(PAIRS.hr4 < 1, np.log(PAIRS.hr3) / np.log(PAIRS.hr4), np.nan)  # r; undefined if the 4-point HR is 1 or more
display(PAIRS[["trial", "hr3", "hr4", "gap", "log_ratio"]].round(3))  # show the table
R3_MEAN = float(PAIRS.log_ratio.mean())  # mean log ratio over the five trials with a defined ratio
R3_SD = float(PAIRS.log_ratio.std(ddof=1))  # spread of the five ratios
R3_POOLED = float(np.log(PAIRS.hr3).sum() / np.log(PAIRS.hr4).sum())  # pooled ratio over all six trials (check)
GAP_MEAN = float(PAIRS.gap.mean())  # mean HR gap, six trials
print(f"Log ratio r: mean {R3_MEAN:.2f}, spread (SD) {R3_SD:.2f}; pooled over six trials {R3_POOLED:.2f}; mean HR gap {GAP_MEAN:.3f}")  # print
check("r3_mean", R3_MEAN, 1.23, 0.005)  # quoted below
check("r3_sd", R3_SD, 0.165, 0.002)  # quoted below (0.16 rounded)
check("broadway_hard_counts", 5 + 8 + 11 + 20 + 5 + 14, 63, 0)  # CHD death, non-fatal MI and stroke counts, both arms (slide 21); quoted below
check("r3_pooled", R3_POOLED, 1.31, 0.005)  # quoted below
check("gap_mean", GAP_MEAN, 0.03, 0.002)  # quoted below

# %% [markdown]
# **What it shows.** In all six trials the 3-point HR was equal to or below the wider composite's: the gap ran from
# 0 (REVEAL) to 0.06 (VESALIUS-CV), 0.03 on average. On the log scale, the 3-point effect was on average 1.23 times the
# wider one (spread 0.16 across five trials; 1.31 pooled over all six). Each world draws r from a Normal distribution
# with mean 1.23 and standard deviation 0.16, and sets MACE-3's log HR to r × MACE-4's. This replaces v01's event-type
# construction of MACE-3. Against it stands BROADWAY's first year: management gave a MACE-3 HR of 0.95 against 0.79 for
# MACE-4 (transcript of 30 November 2026), on only 63 hard-event counts in both arms (slide 21); most of the early benefit
# was in revascularization.
# The model treats this as noise of a small sample; Section 11 shows the v01 construction as a sensitivity.
#
# ### 5.7 The hazard ratio in PREVAIL
#
# **How the numbers here are made.** In each simulated world, the log hazard ratio of each event type in follow-up
# year y is k × (LDL-C fall in year y, mmol/L) × (lipid worth) × ln(CTT rate ratio for that type and year). The
# PREVAIL MACE-4 hazard ratio is the event-weighted average over the follow-up years of the interim (or final) events,
# from Section 2, and over its event types: coronary events and stroke (68% and 32% of the hard events, REVEAL's split)
# and revascularization; the hard events make up 50% to 65% of MACE-4 events in each world (modelling choice; Section 6
# shows the trial evidence). MACE-3's log hazard ratio is r × MACE-4's (Section 5.6).
#
# The distribution of the hazard ratios comes out of the full forecast in Section 9 (step 12). Step 12, Figure 1, shows it.
# BROADWAY's weighting (5.5) raises the chance that the drug works from 90% to 92.2% and the mean k from 0.59 to
# 0.61 (computed in Section 9).
#
# **What would change this view.** Long-term lipid data from PREVAIL; evidence that apoB, not LDL-C, measures
# obicetrapib's benefit (or the reverse); a CETP class result such as an Lp(a) or apoB analysis of REVEAL.
#
# **What Section 5 showed.** Obicetrapib lowers LDL-C by about 31.5% in year 1 and 24-30% later, but apoB by only
# 0.57 times as much, and genetic evidence says the benefit follows apoB. CTT predicts little benefit in year 1 and
# more later. Newer add-on drugs delivered about 59% of the CTT benefit; the same method predicts REVEAL's result well. BROADWAY's own noisy MACE result shifts the weights a
# little toward a working drug. In six outcome trials, the 3-point effect was 1.23 times the wider composite's on the
# log scale, so MACE-3's effect is set a little stronger than MACE-4's. Section 9 turns these inputs into hazard ratios.

# %% [markdown]
# ### What step 09 passes on
#
# The values below go to `outputs/step09.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("mace3_log_ratio", [R3_MEAN, R3_SD], "ln HR3 / ln HR4, mean and SD", "observed in five trials; SD as spread", "six outcome trials, Step 09"),
 ("mace3_log_ratio_pooled", R3_POOLED, "pooled over six trials", "observed", "Step 09"),
 ("mace3_hr_gap_mean", GAP_MEAN, "HR4 - HR3", "observed", "Step 09")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 09 showed.** In six outcome trials the 3-point HR was 0 to 0.06 below the wider composite's; on the log scale MACE-3's effect is 1.23 times MACE-4's.
