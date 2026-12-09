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
# # PREVAIL step 07: How much of the statin-trial benefit obicetrapib delivers (k)
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case number 2: obicetrapib delivers the full CTT benefit per mmol/L, k = 1.0, with a
# spread of 0.25 across the simulated worlds.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** Step 06 used the statin trials to turn LDL-C lowering into fewer events. But newer drugs added to statins have often delivered less than the statin trials predict. The number k says what share of the predicted benefit a drug delivers: 1 is all of it, 0.5 is half.
#
# **Words used here** (see also step 00, Section 4): k (the delivered share, on the log scale: ln(observed HR) / ln(predicted HR)), confidence interval, random-effects mean (an average over trials that allows the trials to differ truly, not only by chance).
#
# **Python used here** (step 00, Section 3 has the basics): `x ** k` raises x to the power k; `table.column.map(dictionary)` looks each value up in a dictionary.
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
from IPython.display import display, Image  # show tables and source screenshots

THIS_STEP = "07"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
ALT_LEDGER = pd.read_csv("inputs/v03_inputs_ledger.csv", dtype=str)  # inputs of the measured-inputs scenario (v03)
ALT = dict(zip(ALT_LEDGER.name, ALT_LEDGER.value.map(json.loads)))  # alternative input name -> value
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 07. How much of the statin-trial benefit obicetrapib delivers (k)
#
# **The question.** Does each mmol/L of LDL-C that obicetrapib removes cut risk as much as a mmol/L removed by a statin?

# %% [markdown]
# ## Section 1. What k means
#
# **Why it matters.** Step 06 built the hazard ratio from the statin trials' benefit per mmol/L. The **delivery
# factor k** scales that benefit on the log scale: log HR = k × (log HR predicted from CTT). k = 1 means the full
# statin benefit; k = 0.5 means half of the log benefit. This is the second-largest input of the forecast (step 14).
#
# **What we do.** For a trial with an observed hazard ratio and a CTT prediction, k = ln(observed HR) / ln(predicted
# HR). The base case draws k in each world from a Normal distribution with mean 1.0 and standard deviation 0.25, cut at 0.
#
# **Toy example.** A trial predicted to give HR 0.80 gives 0.88. Then k = ln 0.88 / ln 0.80 = 0.57.

# %%
print(f"Toy: k = ln 0.88 / ln 0.80 = {np.log(0.88) / np.log(0.80):.2f}")  # 0.57
K_MEAN, K_SD = 1.0, 0.25  # the base case: mean and spread of k (working assumption and 3 Dec model)
HR_AT_K1 = VALUE["hr4_interim_at_k1"]  # the base case's interim MACE-4 HR at k = 1 (step 06)
for k in (0.75, 1.0, 1.25):  # k at -1 SD, the mean and +1 SD
    print(f"k = {k:.2f}: interim MACE-4 HR = {HR_AT_K1 ** k:.3f}")  # HR = HR(k=1) ^ k
if CHECK:  # stop if a quoted number moves
    assert abs(HR_AT_K1 ** 0.75 - 0.846) < 0.0005 and abs(HR_AT_K1 ** 1.25 - 0.757) < 0.0005  # quoted below

# %% [markdown]
# Since log HR = k × log HR(k = 1), the HR at any k is 0.800^k: 0.846 at k = 0.75 and 0.757 at k = 1.25. So the base case's
# spread of k covers true interim HRs of about 0.76 to 0.85 for two worlds in three.
#
# **What Section 1 showed.** k scales the statin-trial benefit. In the base case, k = 1.0 ± 0.25 gives a true interim MACE-4
# HR of 0.800, with two-thirds of worlds between 0.76 and 0.85.

# %% [markdown]
# ## Section 2. The case for k = 1
#
# **Where it comes from.** A working assumption of 3 December 2026 (assumed); the spread of 0.25 from the 3 Dec model.
#
# **The case for it.**
#
# 1. **The CTT rule is general.** CTT found the risk cut proportional to the absolute LDL-C reduction, "just over a
#    fifth" per mmol/L, in every type of patient studied, with no threshold (Lancet 2010, Interpretation).
# 2. **The cleanest add-on trial delivered all of it.** Among five newer add-on drugs, CLEAR Outcomes (bempedoic
#    acid), which reports a time-averaged LDL-C difference, delivered k = 1.01 (computed in v03 step 07 with the CTT
#    values by year). The two lowest values (FOURIER 0.61, VESALIUS-CV 0.51) use the LDL-C difference at 48 weeks,
#    which overstates the difference over the whole trial and so understates k.
# 3. **Obicetrapib's own outcome data point above 1.** BROADWAY's MACE-4 HR was 0.79 (95% CI 0.54-1.15) after one
#    year; the pooled analysis with BROOKLYN gave 0.77 (0.54-1.11). The base case's model predicts only about 0.94 for
#    BROADWAY at k = 1, because of the 6-month delay and year 1's weak CTT values (computed below). The company makes the
#    same point: the CTT line predicts 9% for BROADWAY's LDL-C fall after 12 months, against 21% observed (slide 23,
#    step 05).
# 4. **The company's own estimate is k = 1.** Management expects an 18-22% MACE-4 reduction in PREVAIL (fireside chat
#    after the AHA 2026 meeting). The base case at k = 1 gives 20% (step 06).

# %%
display(Image(filename="sources/src_ctt2010_interpretation.png", width=600))  # CTT interpretation

# %% [markdown]
# *Source.* CTT Collaboration. Lancet 2010;376:1670-81, Summary (Interpretation), page 1670. Peer-reviewed.

# %%
display(Image(filename="sources/src_broadway_mace.png", width=356))  # BROADWAY MACE result

# %% [markdown]
# *Source.* BROADWAY. N Engl J Med 2025;393:51-62, Results, page 59 (MACE, exploratory). Peer-reviewed.

# %%
BW_BASE = 98.4  # BROADWAY mean baseline LDL-C, mg/dL (NEJM 2025, Table 1)
BW_LOG_HR, BW_SE = np.log(0.79), (np.log(1.15) - np.log(0.54)) / (2 * 1.96)  # BROADWAY MACE-4 log HR and its standard error
mix1 = np.array(VALUE["mix_year1"])  # year-1 event mix (step 03)
rr1 = np.array(VALUE["rr_by_type"]["rr_year1"])  # year-1 rate ratios per mmol/L (step 06)
b1 = float(np.sum(mix1 / mix1.sum() * np.log(rr1)))  # mixed year-1 log rate ratio per mmol/L
BW_MMOL = BW_BASE * VALUE["ldl_fall_pct_by_half_year"][1] / 100 / VALUE["mgdl_per_mmol"]  # the base case's LDL-C fall applied to BROADWAY, mmol/L
SHARE_6_12 = 0.5  # share of BROADWAY's 1-year events in months 6-12 (modelling choice: steady event rate)
BW_PRED = SHARE_6_12 * BW_MMOL * b1  # predicted BROADWAY log HR at k = 1 (no benefit in months 0-6)
K_BW = BW_LOG_HR / BW_PRED  # the k that BROADWAY's own result implies
K_BW_CI = ((BW_LOG_HR + 1.96 * BW_SE) / BW_PRED, (BW_LOG_HR - 1.96 * BW_SE) / BW_PRED)  # its 95% interval
print(f"BROADWAY at k = 1: predicted HR {np.exp(BW_PRED):.3f}; observed 0.79 -> k = {K_BW:.1f} (95% CI {K_BW_CI[0]:.1f} to {K_BW_CI[1]:.1f})")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(np.exp(BW_PRED) - 0.94) < 0.005, np.exp(BW_PRED)  # quoted as about 0.94
    assert abs(K_BW - 3.8) < 0.05 and abs(K_BW_CI[0] + 2.3) < 0.05 and abs(K_BW_CI[1] - 9.8) < 0.05, (K_BW, K_BW_CI)  # quoted below

# %% [markdown]
# **What it shows.** At k = 1, the base case predicts a BROADWAY HR of about 0.94. BROADWAY observed 0.79, which implies
# k = 3.8 with a 95% interval of −2.3 to 9.8. The interval is very wide (114 events), so BROADWAY alone cannot fix k,
# but it points above 1, not below.
#
# **What Section 2 showed.** The CTT rule, CLEAR Outcomes (k = 1.01), obicetrapib's own 1-year outcome data and the
# company's 18-22% all fit k = 1 or more.

# %% [markdown]
# ## Section 3. The counter-evidence: what newer drugs and CETP inhibitors delivered
#
# **The question.** How much of the CTT benefit did other LDL-C-lowering drugs deliver in their outcome trials?
#
# **What we do.** We take the k of each of five add-on trials from v03 step 07 (each trial's observed HR against the
# CTT prediction from its LDL-C difference, follow-up and the CTT values by year). We add the two CETP inhibitors with
# LDL-C-lowering outcome trials: anacetrapib (REVEAL) and evacetrapib (ACCELERATE).
#
# **Toy example: a k interval.** A trial with HR 0.85 (95% CI 0.78-0.93) and a CTT prediction of 0.75 has
# k = ln 0.85 / ln 0.75 = 0.56, with an interval from ln 0.93 / ln 0.75 = 0.25 to ln 0.78 / ln 0.75 = 0.86.

# %%
print(f"Toy: k = {np.log(0.85) / np.log(0.75):.2f} ({np.log(0.93) / np.log(0.75):.2f} to {np.log(0.78) / np.log(0.75):.2f})")  # toy
ADDON = pd.read_csv(io.StringIO("""trial|drug|hr|low95|high95|ldl_note
IMPROVE-IT|ezetimibe|0.928|0.88|0.98|time-weighted average
FOURIER|evolocumab|0.83|0.77|0.90|at 48 weeks
ODYSSEY OUTCOMES|alirocumab|0.85|0.78|0.93|average over the trial
CLEAR Outcomes|bempedoic acid|0.87|0.79|0.96|time-averaged
VESALIUS-CV|evolocumab|0.81|0.73|0.89|at 48 weeks
"""), sep="|")  # observed HRs and 95% CIs (trial papers; v03 step 07 lists pages)
ADDON["k"] = ADDON.trial.map(ALT["k_by_trial"])  # k of each trial, computed in v03 step 07
pred = np.log(ADDON.hr) / ADDON.k  # the CTT-predicted log HR behind each k
ADDON["k_low"] = np.log(ADDON.high95) / pred  # k at the upper HR limit (smaller benefit)
ADDON["k_high"] = np.log(ADDON.low95) / pred  # k at the lower HR limit (larger benefit)
REVEAL_K = np.log(0.93) / (0.44 * np.log(0.78))  # REVEAL: major vascular events 0.93 against CTT 0.78 per mmol/L of non-HDL-C (0.44 mmol/L)
REVEAL_CI = (np.log(0.99) / (0.44 * np.log(0.78)), np.log(0.88) / (0.44 * np.log(0.78)))  # from REVEAL's 95% CI 0.88-0.99
ACC_K = np.log(1.01) / ((81.1 * (31.1 + 6.0) / 100 / VALUE["mgdl_per_mmol"]) * np.log(0.78))  # ACCELERATE: HR 1.01 against a 30 mg/dL LDL-C fall
display(ADDON[["trial", "drug", "hr", "low95", "high95", "ldl_note", "k", "k_low", "k_high"]].round(2))  # show the table
print(f"Five add-on trials: random-effects mean k = {ALT['k'][0]:.2f} (SE {ALT['k_standard_error']:.2f}), spread {ALT['k'][1]:.2f}")  # 0.59
print(f"REVEAL (non-HDL-C at face value, summary CTT): k = {REVEAL_K:.2f} ({REVEAL_CI[0]:.2f} to {REVEAL_CI[1]:.2f}); ACCELERATE: k = {ACC_K:.2f}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(ADDON.set_index("trial").k["CLEAR Outcomes"] - 1.01) < 0.005  # quoted as 1.01
    assert abs(ADDON.set_index("trial").k["FOURIER"] - 0.61) < 0.005 and abs(ADDON.set_index("trial").k["VESALIUS-CV"] - 0.51) < 0.005  # quoted
    assert abs(ALT["k"][0] - 0.59) < 0.005 and abs(ALT["k_standard_error"] - 0.07) < 0.005  # quoted as 0.59 (SE 0.07)
    assert abs(REVEAL_K - 0.66) < 0.005 and abs(ACC_K) < 0.1  # quoted below (ACCELERATE: about 0)

# %%
display(Image(filename="sources/src_ctt2010_abstract.png", width=600))  # CTT 2010: the statin rule per mmol/L
display(Image(filename="sources/src_improveit_ldl.png", width=600))  # IMPROVE-IT: LDL-C levels and hazard ratio
display(Image(filename="sources/src_fourier_ldl.png", width=600))  # FOURIER: LDL-C levels and hazard ratio
display(Image(filename="sources/src_odyssey_ldl.png", width=600))  # ODYSSEY OUTCOMES: LDL-C levels
display(Image(filename="sources/src_odyssey_tab2.png", width=600))  # ODYSSEY OUTCOMES: hazard ratio
display(Image(filename="sources/src_clear_abstract.png", width=600))  # CLEAR Outcomes: LDL-C difference and hazard ratio
display(Image(filename="sources/src_vesalius_abstract.png", width=600))  # VESALIUS-CV: hazard ratios
display(Image(filename="sources/src_vesalius_ldl.png", width=600))  # VESALIUS-CV: LDL-C levels

# %% [markdown]
# *Sources for the table, in the order shown.* (1) Cholesterol Treatment Trialists' (CTT) Collaboration. Lancet
# 2010;376:1670-81, abstract: the statin rule per mmol/L. (2) IMPROVE-IT. N Engl J Med 2015;372:2387-97, abstract,
# page 2387. (3) FOURIER. N Engl J Med 2017;376:1713-22, abstract, page 1713. (4) ODYSSEY OUTCOMES. N Engl J Med
# 2018;379:2097-107, Results, page 2102 (LDL-C). (5) The same paper, Table 2, page 2103 (hazard ratio). (6) CLEAR
# Outcomes. N Engl J Med 2023;388:1353-64, abstract, page 1353; the time-averaged difference of 22.0 mg/dL is in the
# Results. (7) VESALIUS-CV. N Engl J Med 2026;394:117-28, abstract, page 117. (8) The same paper, Results (LDL-C). All
# peer-reviewed. The calculation of each k from these numbers is in `v03/step07`; step 18 shows each trial's Table 1.

# %%
display(Image(filename="sources/src_reveal_fig2.png", width=580))  # REVEAL Figure 2

# %% [markdown]
# *Source.* HPS3/TIMI55-REVEAL Collaborative Group. Effects of anacetrapib in patients with atherosclerotic vascular
# disease (REVEAL). N Engl J Med 2017;377:1217-27, Figure 2, page 1224. Peer-reviewed. Non-HDL-C 17 mg/dL (0.44 mmol/L)
# lower at the midpoint (abstract, page 1217).

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.9))  # one chart
rows_plot = ADDON[["trial", "k", "k_low", "k_high"]].values.tolist()  # the five add-on trials
rows_plot += [["REVEAL (anacetrapib)", REVEAL_K, *REVEAL_CI], ["ACCELERATE (evacetrapib)", ACC_K, np.nan, np.nan]]  # CETP inhibitors
y = np.arange(len(rows_plot) + 1)[::-1]  # one row per trial, BROADWAY at the bottom
ax.axvline(ALT["k"][0], color=NOTE, ls="--", lw=1.2)  # measured-inputs scenario: mean of the five add-on trials
ax.axvline(1.0, color=GOLD, lw=2.2)  # the base case
for yy, (name, k, lo, hi) in zip(y, rows_plot):  # each trial
    if not np.isnan(lo):  # interval available
        ax.hlines(yy, lo, hi, color=INK, lw=1.0)  # 95% interval of k
    ax.plot(k, yy, "o", color=INK, ms=6, mec="white", mew=1.0)  # k
ax.plot(2.45, y[-1], ">", color=TEAL, ms=8)  # BROADWAY: point off the chart to the right
ax.hlines(y[-1], 1.6, 2.4, color=TEAL, lw=1.0)  # its interval runs past the chart
ax.set_yticks(y)  # one tick per trial
ax.set_yticklabels([f"{name}: {k:.2f}" for name, k, *_ in rows_plot] + [f"BROADWAY (obicetrapib): {K_BW:.1f}, 95% CI {K_BW_CI[0]:.1f} to {K_BW_CI[1]:.1f}"])  # labels with values
ax.text(1.03, y[0] + 0.6, "Base case: k = 1.0", color=INK, fontsize=8)  # label next to the gold line
ax.text(ALT["k"][0] - 0.03, y[0] + 0.6, f"Scenario: {ALT['k'][0]:.2f}", color=NOTE, fontsize=8, ha="right")  # label next to the dashed line
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.set_xlim(-0.3, 2.55)  # x range
ax.set_ylim(-0.7, len(y) + 0.2)  # y range
ax.set_xlabel("Delivered share of the CTT-predicted log benefit (k; higher = more benefit per mmol/L)")  # x axis
ax.set_title("Most LDL-C-lowering drugs delivered about 0.6 of the statin benefit; obicetrapib's small trial points higher")  # takeaway
fig.savefig(FIG_DIR / "fig01_k_evidence.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_k_evidence.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Most other LDL-C-lowering drugs delivered well under the full statin benefit per mmol/L; CLEAR Outcomes
# and obicetrapib's own small trial delivered all of it or more. Black dots: k = observed log HR / CTT-predicted log
# HR; thin lines: k at the ends of each trial's 95% CI. Add-on trials as in v03 step 07 (CTT values by year); REVEAL
# with non-HDL-C at face value and the CTT summary 0.78; ACCELERATE with LDL-C at face value (interval not shown). Teal
# arrow: BROADWAY with the base case's model, off the chart (value in its label). Gold line: the base case (k = 1.0); dashed dark grey
# line: the measured-inputs scenario (0.59). Observed HRs; k modelled. Source: trial papers; CTT 2010; v03 step 07.
#
# **What it shows.** Four of the five add-on drugs sit between 0.51 and 0.70; their random-effects mean is 0.59
# (standard error 0.07). The two CETP inhibitors with LDL-C-lowering outcome trials delivered 0.66 (REVEAL, read
# through non-HDL-C) and nothing (ACCELERATE, k about 0, after a 30 mg/dL LDL-C fall over 26 months). IMPROVE-IT and
# ODYSSEY OUTCOMES used averages over the trial and still gave 0.70 and 0.58, so the 48-week measurement explains only
# part of the shortfall.
#
# **The alternative scenario's value, and the evidence for it.** The large, long trials say that newer drugs deliver about 0.6 of the statin benefit
# per mmol/L. Obicetrapib's own evidence for more than 1 rests on 114 events in one year, and the effect in those
# events came mostly from revascularization (step 09). Replacing k = 1.0 with 0.59 is the largest single change in
# step 14: it lowers the base case's stop chance by about 38 points.
#
# **Why the base case does not use it.** The five add-on trials may understate k. FOURIER and VESALIUS-CV, the two
# lowest, use the LDL-C difference at week 48, which is larger than the difference over the whole trial; CLEAR
# Outcomes, which reports a time-averaged difference, gives 1.01. And CTT found the same benefit per mmol/L in every
# patient group it studied.
#
# **How strong this argument is: weak.** Pooled, the five trials give a new add-on drug about 1 chance in 30 of a k
# of 1.0 or more (step 16, Section 6). REVEAL, the one CETP inhibitor that reduced events, gives 0.66. To hold k = 1.0
# one must argue that obicetrapib differs from these drugs, and the only direct evidence for that is 114 events in
# BROADWAY. Step 18 looks for a trial or patient feature that explains the low k of the add-on trials, and finds
# none. The base case keeps 1.0 as its working assumption (user decision). PREVAIL itself is the test.
#
# **What Section 3 showed.** The five add-on trials give k = 0.59 on average; REVEAL gives 0.66 and ACCELERATE about
# 0. The base case's k = 1.0 rests on CTT's generality, CLEAR Outcomes and obicetrapib's own small trial.

# %% [markdown]
# ### Check yourself
#
# 1. A trial was predicted to give HR 0.80 and observed 0.88. What is k?
#
# <details><summary>Answer</summary>
#
# k = ln(0.88) / ln(0.80) = 0.57.
#
# </details>
#
# 2. BROADWAY's result implies k = 3.8. Why does the base case not use it?
#
# <details><summary>Answer</summary>
#
# Its 95% interval runs from −2.3 to 9.8. With 114 events over one year the estimate says almost nothing about k.
#
# </details>
#
# 3. What k did five add-on trials deliver on average?
#
# <details><summary>Answer</summary>
#
# 0.59. Four of the five lie between 0.51 and 0.70; CLEAR Outcomes gives 1.01.
#
# </details>
#
# ### Try one change
#
# **Predict:** with k = 0.59 in place of 1.0, is the base case's interim hazard ratio nearer 0.80 or nearer 0.90? The next cell computes it.

# %%
for k_try in (1.0, 0.59):  # the base case's k and the add-on trials' mean
    print(f"k = {k_try:.2f}: interim MACE-4 HR = {HR_AT_K1 ** k_try:.3f}")  # HR at any k is the k = 1 value to the power k

# %% [markdown]
# **Answer.** Nearer 0.90: it is 0.877. This single change takes the stop chance from 68.9% to 30.7% (step 14).

# %% [markdown]
# ### What step 07 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("k", [K_MEAN, K_SD], "mean and SD of the delivered share of the CTT log benefit (Normal, cut at 0)", "assumed", "working assumption of 3 Dec 2026; spread from the 3 Dec model", ALT["k"]),
    ("k_addon_trials", {r.trial: [round(float(r.k), 4), round(float(r.k_low), 4), round(float(r.k_high), 4)] for r in ADDON.itertuples()}, "k and its 95% interval for each add-on trial", "modelled from observed hazard ratios", "v03 step 07; trial papers in the table", "same"),
    ("k_broadway_implied", [round(K_BW, 3), round(K_BW_CI[0], 3), round(K_BW_CI[1], 3)], "k and 95% CI from BROADWAY's MACE-4 HR", "modelled from an observed (exploratory) HR", "BROADWAY NEJM 2025; Step 07", "not computed"),
    ("k_reveal_nonhdl", round(REVEAL_K, 3), "k from REVEAL (non-HDL-C, CTT summary)", "modelled from observed values", "REVEAL NEJM 2017; CTT 2010", "REVEAL predicted HR 0.94 at k = 0.59"),
    ("broadway_log_hr", [round(BW_LOG_HR, 6), round(BW_SE, 6)], "log HR and its SE, MACE-4, 1 year", "observed (exploratory)", "BROADWAY NEJM 2025; investor presentation slide 20", [ALT["broadway_log_hr"], ALT["broadway_log_hr_se"]]),
    ("broadway_baseline_ldl_mgdl", BW_BASE, "mg/dL", "observed", "BROADWAY NEJM 2025, Table 1", "same"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per input
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text
rows["alternative"] = rows["alternative"].map(json.dumps)  # the scenario's value as JSON text
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str)  # earlier rows
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 07 showed.** The base case assumes obicetrapib delivers the full statin-trial benefit per mmol/L (k = 1.0 ±
# 0.25), as CTT's general rule, CLEAR Outcomes (1.01), BROADWAY's own result (3.8, very wide) and the company's 18-22%
# suggest. Four of five newer add-on drugs delivered 0.51-0.70 (mean 0.59), and the CETP inhibitors 0.66 and about 0.
