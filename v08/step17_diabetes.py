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
# # PREVAIL step 17: Diabetes and the hazard ratio
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Whether the share of patients with diabetes in PREVAIL (40-50%) changes the forecast. It
# changes no forecast number; it adds one sensitivity test.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** Diabetes can matter for a trial in two different ways. First, people with diabetes
# have more heart attacks and strokes, so a trial with many of them collects its events sooner. Second, a drug might
# work better or worse in people with diabetes: its hazard ratio might differ. The first changes the calendar. Only the
# second changes the chance of a win.
#
# **Words used here.**
#
# - **Subgroup:** a part of the trial's patients, here those with diabetes at the start and those without.
# - **Relative effect:** the hazard ratio. **Absolute effect:** events prevented per 100 patients. A drug with the same
#   hazard ratio prevents more events in a group that has more events.
# - **Interaction:** a difference in the hazard ratio between two subgroups. Its p-value asks whether the difference
#   could be luck. Trials test many subgroups, so one small interaction p-value is weak evidence.
# - **Ratio of hazard ratios:** the hazard ratio with diabetes divided by the hazard ratio without. A value of 1.00
#   means diabetes makes no difference; below 1.00 means the drug works better with diabetes.
#
# **Python used here** (step 00, Section 3): tables, arrays, a loop. Nothing new.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # lets pandas read a table typed in as text
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # the Normal curve
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display, Image  # show tables and source screenshots

THIS_STEP = "17"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
W = np.load("outputs/worlds_base_case.npz")  # the base case's 200,000 worlds (step 11)
D4I, D3I, D4F = VALUE["d4_interim"], VALUE["d3_interim"], VALUE["d4_final"]  # event counts (step 01)
C4, C3, CF = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"], VALUE["z_final_bar"]  # the three bars (step 10)
print(f"Ledger: {len(LEDGER)} rows; worlds: {len(W['stop']):,}; stop chance {W['stop'].mean():.1%}")  # confirm

# %% [markdown]
# ## Step 17. Diabetes and the hazard ratio
#
# **The question.** What does diabetes do to the hazard ratio of a lipid-lowering drug, and does PREVAIL's high share
# of patients with diabetes make a difference to the forecast?

# %% [markdown]
# ## Section 1. How many patients have diabetes
#
# **The question.** How does PREVAIL's diabetes share compare with other trials?
#
# **Why it matters.** The evidence behind the forecast comes from other trials. If PREVAIL has many more patients with
# diabetes than they had, and if diabetes changes the drug's effect, the evidence would not transfer cleanly.
#
# **What we do.** We type in the share of patients with diabetes at the start of each trial, from each paper's table of
# baseline characteristics. **PREVAIL's own share is not in the company material held in this project.** The value
# used here, 40-50%, is the user's figure of 9 December 2026; a project memo of 30 November 2026 gives about 45%
# (secondary). It needs a primary source.
#
# **Toy example.** 4,300 patients with diabetes among 9,541 is 45%.

# %%
print(f"Toy: 4300 / 9541 = {4300 / 9541:.0%}")  # the toy line
SHARES = pd.read_csv(io.StringIO("""trial|drug|diabetes_pct|status|source
PREVAIL|obicetrapib|40-50|user's figure; about 45 in a project memo (secondary)|not in a primary source in this project
BROADWAY|obicetrapib|37.9|observed|NEJM 2025;393:51-62, Table 1: 624 + 336 of 2,530
Pooled obicetrapib trials|obicetrapib|35.8|observed|Nicholls et al., JACC 2025;86:1046-56, Table 1
IMPROVE-IT|ezetimibe|27.2|observed|NEJM 2015;372:2387-97, Table 1
ODYSSEY OUTCOMES|alirocumab|28.8|observed|NEJM 2018;379:2097-107, Table 1
FOURIER|evolocumab|36.6|observed|NEJM 2017;376:1713-22, Table 1
REVEAL|anacetrapib|37.2|observed|NEJM 2017;377:1217-27, Table 1
CLEAR Outcomes|bempedoic acid|45.6|observed|NEJM 2023;388:1353-64, Table 1
ACCELERATE|evacetrapib|68.1|observed|NEJM 2017;376:1933-42, Table 1
"""), sep="|")  # share of patients with diabetes at baseline
display(SHARES)  # show the table
if CHECK:  # stop if a quoted number moves
    assert abs((624 + 336) / 2530 - 0.379) < 0.001 and abs((4127 + 4109) / 12092 - 0.681) < 0.001, "BROADWAY 37.9% and ACCELERATE 68.1%"  # counts from the papers' tables

# %% [markdown]
# **What it shows.** At 40-50%, PREVAIL would have more patients with diabetes than BROADWAY (38%), FOURIER (37%) or
# REVEAL (37%), about as many as CLEAR Outcomes (46%), and fewer than ACCELERATE (68%). It is at the high end of the
# trials behind the forecast, not outside them.
#
# **What Section 1 showed.** PREVAIL's diabetes share (40-50%, not yet from a primary source) is high but within the
# range of the trials used as evidence.

# %% [markdown]
# ## Section 2. Diabetes raises the event rate
#
# **The question.** How many more events do patients with diabetes have, and what does that do to PREVAIL?
#
# **Why it matters.** A higher event rate brings the event target forward. It also means that patients with diabetes
# supply more than their share of the events, which matters for Section 4.
#
# **What we do.** From four trials we take the control-arm event risk with and without diabetes and form the ratio.
# Then, for a diabetes share s and a rate ratio r, the share of all events that come from patients with diabetes is
#
# w = s × r / (s × r + 1 − s).
#
# **Toy example.** With 45% of patients having diabetes and 1.5 times the event rate, they supply
# 0.45 × 1.5 / (0.45 × 1.5 + 0.55) = 55% of the events.

# %%
print(f"Toy: 0.45 x 1.5 / (0.45 x 1.5 + 0.55) = {0.45 * 1.5 / (0.45 * 1.5 + 0.55):.0%}")  # the toy line
RATES = pd.DataFrame([  # control-arm event risk with and without diabetes
    ("CTT 2010 (26 statin trials)", "events per year, control arms, type 2 diabetes vs none", 5.1, 4.0, "Lancet 2010;376:1670-81, Figure 3"),
    ("IMPROVE-IT", "7-year Kaplan-Meier %, simvastatin arm", 45.51, 30.84, "NEJM 2015, appendix Figure S2B"),
    ("ACCELERATE", "% with an event, placebo: 596 of 4,109 vs 180 of 1,945", 100 * 596 / 4109, 100 * 180 / 1945, "NEJM 2017, appendix Figure S6"),
    ("CLEAR Outcomes", "% with an event, placebo: diabetes vs normal glucose", 14.2, 11.9, "NEJM 2023, appendix Figure S3"),
], columns=["trial", "measure", "with_diabetes", "without", "source"])  # typed from the source figures shown in Section 3
RATES["ratio"] = RATES.with_diabetes / RATES.without  # how many times higher the risk is with diabetes
km = RATES.trial == "IMPROVE-IT"  # IMPROVE-IT gives a cumulative percentage after 7 years
RATES.loc[km, "ratio"] = np.log(1 - RATES.with_diabetes[km] / 100) / np.log(1 - RATES.without[km] / 100)  # for a cumulative %, compare the rates: -ln(1 - share)
display(RATES.round(2))  # show the table
R_LOW, R_HIGH = RATES.ratio.min(), RATES.ratio.max()  # the range of the rate ratio
EVENT_SHARE = pd.DataFrame({f"rate ratio {r:.2f}": [s * r / (s * r + 1 - s) for s in (0.38, 0.40, 0.45, 0.50)] for r in (R_LOW, 1.4, R_HIGH)}, index=["38% diabetes", "40%", "45%", "50%"])  # share of events from patients with diabetes
display((100 * EVENT_SHARE).round(0))  # show it in percent
W_PREVAIL = 0.45 * 1.4 / (0.45 * 1.4 + 0.55)  # central value: 45% diabetes, rate ratio 1.4
print(f"Rate ratio with diabetes: {R_LOW:.2f} to {R_HIGH:.2f}; central share of PREVAIL's events from patients with diabetes: {W_PREVAIL:.0%}")  # the range and the central value
if CHECK:  # stop if a quoted number moves
    assert abs(R_LOW - 1.19) < 0.01 and abs(R_HIGH - 1.65) < 0.01 and abs(W_PREVAIL - 0.53) < 0.005, (R_LOW, R_HIGH, W_PREVAIL)  # quoted below

# %% [markdown]
# **What it shows.** In these trials, patients with diabetes had 1.2 to 1.65 times the event rate of patients
# without. With 45% of patients and 1.4 times the rate, they would supply about 53% of PREVAIL's events.
#
# **What this does to the forecast: nothing directly.** The base case fixes the number of events at the interim (1,200,
# step 01). More patients with diabetes means the trial reaches that number sooner; the test at 1,200 events is the
# same. PREVAIL's blinded event rate (4.5 per 100 patient-years in year 1, step 01) already includes its patients with
# diabetes.
#
# **What Section 2 showed.** Diabetes raises the event rate by 20% to 65%. In PREVAIL this moves the date of the
# interim, not its result.

# %% [markdown]
# ## Section 3. Does the drug work differently with diabetes?
#
# **The question.** Is the hazard ratio of a lipid-lowering drug different in patients with diabetes?
#
# **Why it matters.** This is the only way diabetes could change the chance of a win.
#
# **What we do.** We type in the hazard ratio with and without diabetes from every outcome-trial paper in this project
# that reports it, and compute the **ratio of hazard ratios** (with diabetes ÷ without) and its 95% interval. The
# standard error of a ln(HR) is the width of its 95% interval on the log scale divided by 3.92; the variances of the
# two subgroups add.
#
# - **CTT 2010** (26 statin trials, per mmol/L): rate ratio 0.80 with type 2 diabetes, 0.78 without (99% intervals).
# - **IMPROVE-IT** (ezetimibe): 0.856 with, 0.977 without; interaction p = 0.023.
# - **CLEAR Outcomes** (bempedoic acid): 0.83 with diabetes; 0.94 with prediabetes and 0.84 with normal glucose, which
#   we pool as "without".
# - **REVEAL** (anacetrapib, a CETP inhibitor): 0.90 with diabetes against 0.91 overall. The paper gives no "without"
#   row, so we derive it from the overall result and the diabetes row (derived, not reported).
# - **ACCELERATE** (evacetrapib, a CETP inhibitor): 0.95 with, 1.18 without; interaction p = 0.07. The figure prints
#   no intervals; we approximate each standard error from the event counts, √(1/events on drug + 1/events on placebo).
# - For reference only, not pooled: **REDUCE-IT** (icosapent ethyl, which does not work through LDL-C): 0.77 with,
#   0.73 without. **VESALIUS-CV** (evolocumab): 0.71 in patients with high-risk diabetes and no atherosclerosis
#   against 0.76 in patients with atherosclerosis (3-point MACE), which is not a clean diabetes split.
#
# FOURIER's and ODYSSEY OUTCOMES' subgroup figures in this project have no diabetes row.
#
# **Toy example.** Hazard ratios of 0.85 with diabetes and 0.95 without give a ratio of 0.85 / 0.95 = 0.89: the drug
# works about 11% better, in relative terms, with diabetes.

# %%
display(Image(filename="sources/src_ctt2010_fig3_diabetes.png", width=620))  # the source figure

# %% [markdown]
# *Source.* CTT Collaboration. Lancet 2010;376:1670-81, Figure 3 (effects per 1.0 mmol/L by baseline factors), page 1675. Peer-reviewed. Lines show 99% intervals.

# %%
display(Image(filename="sources/src_improveit_s2b_diabetes.png", width=620))  # the source figure

# %% [markdown]
# *Source.* IMPROVE-IT. N Engl J Med 2015;372:2387-97, supplementary appendix, Figure S2B, page 41. Peer-reviewed.

# %%
display(Image(filename="sources/src_clear_s3_glycemic.png", width=620))  # the source figure

# %% [markdown]
# *Source.* CLEAR Outcomes. N Engl J Med 2023;388:1353-64, supplementary appendix, Figure S3 (continued), page 51. Peer-reviewed.

# %%
display(Image(filename="sources/src_reveal_s2_diabetes.png", width=620))  # the source figure

# %% [markdown]
# *Source.* REVEAL. N Engl J Med 2017;377:1217-27, supplementary appendix 1, Figure S2, page 34 (rows cut to prior disease and the total). Peer-reviewed.

# %%
display(Image(filename="sources/src_accelerate_s6_diabetes.png", width=620))  # the source figure

# %% [markdown]
# *Source.* ACCELERATE. N Engl J Med 2017;376:1933-42, supplementary appendix, Figure S6, page 26 (rows cut to the total and diabetes). Peer-reviewed.

# %%
display(Image(filename="sources/src_reduceit_fig2_diabetes.png", width=620))  # the source figure

# %% [markdown]
# *Source.* REDUCE-IT. N Engl J Med 2019;380:11-22, Figure 2 (primary endpoint in subgroups), page 16. Peer-reviewed. Reference only.

# %%
display(Image(filename="sources/src_vesalius_fig2_diabetes.png", width=620))  # the source figure

# %% [markdown]
# *Source.* VESALIUS-CV. N Engl J Med 2026;394:117-28, Figure 2A (3-point MACE in subgroups), page 124. Peer-reviewed. Reference only.

# %%
print(f"Toy: 0.85 / 0.95 = {0.85 / 0.95:.2f}")  # the toy line


def log_hr_and_se(hr, low, high, level=1.96):  # ln(HR) and its standard error from an interval (1.96 for 95%, 2.576 for 99%)
    return np.log(hr), (np.log(high) - np.log(low)) / (2 * level)  # centre, and interval width on the log scale divided by 2 x level


ctt_dm = log_hr_and_se(0.80, 0.74, 0.86, 2.576)  # CTT, type 2 diabetes (99% interval)
ctt_no = log_hr_and_se(0.78, 0.75, 0.81, 2.576)  # CTT, no diabetes (99% interval)
imp_dm = log_hr_and_se(0.856, 0.779, 0.939)  # IMPROVE-IT, diabetes
imp_no = log_hr_and_se(0.977, 0.915, 1.044)  # IMPROVE-IT, no diabetes
clear_dm = log_hr_and_se(0.83, 0.72, 0.95)  # CLEAR Outcomes, diabetes
clear_pre = log_hr_and_se(0.94, 0.81, 1.09)  # CLEAR Outcomes, prediabetes
clear_norm = log_hr_and_se(0.84, 0.63, 1.10)  # CLEAR Outcomes, normal glucose
w_pre, w_norm = 1 / clear_pre[1] ** 2, 1 / clear_norm[1] ** 2  # weights (1 / variance) of the two groups without diabetes
clear_no = ((w_pre * clear_pre[0] + w_norm * clear_norm[0]) / (w_pre + w_norm), np.sqrt(1 / (w_pre + w_norm)))  # their weighted average and its standard error
rev_dm = log_hr_and_se(0.90, 0.82, 0.99)  # REVEAL, diabetes
rev_all = log_hr_and_se(0.91, 0.85, 0.97)  # REVEAL, all patients
w_all, w_dm = 1 / rev_all[1] ** 2, 1 / rev_dm[1] ** 2  # weights of all patients and of the diabetes subgroup
rev_no = ((w_all * rev_all[0] - w_dm * rev_dm[0]) / (w_all - w_dm), np.sqrt(1 / (w_all - w_dm)))  # what is left when the diabetes subgroup is taken out of the total (derived)
acc_dm = (np.log(0.95), np.sqrt(1 / 572 + 1 / 596))  # ACCELERATE, diabetes: SE approximated from the event counts
acc_no = (np.log(1.18), np.sqrt(1 / 207 + 1 / 180))  # ACCELERATE, no diabetes: SE approximated from the event counts

rows = []  # one row per trial
for trial, kind, dm, no, pooled in [("CTT 2010: 26 statin trials", "statin", ctt_dm, ctt_no, False), ("IMPROVE-IT: ezetimibe", "add-on", imp_dm, imp_no, True),
                                    ("CLEAR Outcomes: bempedoic acid", "add-on", clear_dm, clear_no, True), ("REVEAL: anacetrapib (derived)", "CETP inhibitor", rev_dm, rev_no, True),
                                    ("ACCELERATE: evacetrapib (approx. SE)", "CETP inhibitor", acc_dm, acc_no, True)]:  # the five trials with both subgroups
    diff = dm[0] - no[0]  # ln(ratio of hazard ratios): ln(HR with) - ln(HR without)
    se = np.sqrt(dm[1] ** 2 + no[1] ** 2)  # the two variances add
    rows.append({"trial": trial, "kind": kind, "HR with diabetes": np.exp(dm[0]), "HR without": np.exp(no[0]), "ratio": np.exp(diff),
                 "low 95%": np.exp(diff - 1.96 * se), "high 95%": np.exp(diff + 1.96 * se), "log_ratio": diff, "se": se, "pooled": pooled})  # one row
RATIO = pd.DataFrame(rows)  # the table behind Figure 1
later = RATIO[RATIO.pooled]  # the four trials of drugs added to statins and of CETP inhibitors
weight = 1 / later.se ** 2  # weight of each: 1 / variance
POOL_LOG = float(np.sum(weight * later.log_ratio) / np.sum(weight))  # weighted average of the ln(ratio)
POOL_SE = float(np.sqrt(1 / np.sum(weight)))  # its standard error
POOL = (np.exp(POOL_LOG), np.exp(POOL_LOG - 1.96 * POOL_SE), np.exp(POOL_LOG + 1.96 * POOL_SE))  # pooled ratio and 95% interval
display(RATIO[["trial", "kind", "HR with diabetes", "HR without", "ratio", "low 95%", "high 95%"]].round(3))  # show the table
print(f"Statin trials (CTT): ratio {RATIO.ratio[0]:.2f} ({RATIO['low 95%'][0]:.2f} to {RATIO['high 95%'][0]:.2f}); four later trials pooled: {POOL[0]:.2f} ({POOL[1]:.2f} to {POOL[2]:.2f})")  # the two findings
acc_p = RATIO.set_index("trial").loc["ACCELERATE: evacetrapib (approx. SE)"]  # ACCELERATE's row, to check the approximation
if CHECK:  # stop if a quoted number moves
    assert abs(RATIO.ratio[0] - 1.03) < 0.005 and RATIO["low 95%"][0] < 1 < RATIO["high 95%"][0], "CTT: ratio 1.03, interval includes 1"  # quoted below
    assert abs(POOL[0] - 0.90) < 0.006 and abs(POOL[1] - 0.84) < 0.01 and abs(POOL[2] - 0.97) < 0.01, POOL  # quoted below
    assert abs(np.exp(rev_no[0]) - 0.92) < 0.005 and abs(np.exp(clear_no[0]) - 0.92) < 0.005, "derived 'without' values: REVEAL 0.92, CLEAR 0.92"  # quoted below
    assert 0.05 < 2 * stats.norm.sf(abs(acc_p.log_ratio) / acc_p.se) < 0.09, "the approximate ACCELERATE interaction p should be near the published 0.07"  # the approximation is fair

# %%
PLOT = pd.concat([RATIO[["trial", "ratio", "low 95%", "high 95%"]], pd.DataFrame([{"trial": "Four later trials, pooled", "ratio": POOL[0], "low 95%": POOL[1], "high 95%": POOL[2]}])], ignore_index=True)  # the trials and the pooled row
fig, ax = plt.subplots(figsize=(6.5, 3.0))  # one chart
for yy, row in enumerate(PLOT.itertuples()):  # one row per trial
    is_pool = row.trial.startswith("Four later")  # the pooled row
    ax.hlines(yy, row[3], row[4], color=INK, lw=2.2 if is_pool else 1.2)  # the 95% interval
    ax.plot(row.ratio, yy, "D" if is_pool else "o", color=INK, ms=8 if is_pool else 6, mec="white", mew=1.0)  # the ratio
    ax.text(1.42, yy, f"{row.ratio:.2f} ({row[3]:.2f} to {row[4]:.2f})", va="center", fontsize=8, color=INK)  # its value
ax.axvline(1.0, color=INK, lw=0.8)  # no difference between the subgroups
ax.axhline(0.5, color=NOTE, lw=0.8)  # rule under the statin trials
ax.text(0.57, -0.72, "Drug works better with diabetes", fontsize=8, color=NOTE, va="center")  # direction cue, left
ax.text(1.02, -0.72, "better without", fontsize=8, color=NOTE, va="center")  # direction cue, right
ax.set_yticks(range(len(PLOT)))  # one tick per row
ax.set_yticklabels(PLOT.trial)  # row names
ax.set_ylim(len(PLOT) - 0.5, -1.1)  # first row on top, with room for the cue
ax.set_xscale("log")  # ratios are symmetric on a log scale
ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0, 1.2])  # readable ticks
ax.set_xticklabels(["0.6", "0.7", "0.8", "0.9", "1.0", "1.2"])  # as plain numbers
ax.minorticks_off()  # no minor ticks
ax.set_xlim(0.56, 1.95)  # room for the value column
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.set_xlabel("Hazard ratio with diabetes ÷ hazard ratio without (95% interval)")  # x axis
ax.set_title("Statins work equally well with and without diabetes; four later drugs look about 10% better with it")  # takeaway
fig.savefig(FIG_DIR / "fig01_ratio_of_hazard_ratios.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_ratio_of_hazard_ratios.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** The hazard ratio in patients with diabetes divided by the hazard ratio in patients without, with 95%
# intervals. Top row: 26 statin trials (CTT), per mmol/L of LDL-C lowering. Next four rows: two drugs added to statins
# and two CETP inhibitors. Diamond: those four pooled (inverse-variance weights). REVEAL's "without" value is derived
# from its total; ACCELERATE's standard errors are approximated from event counts. Subgroup analyses; observed values
# from the papers' figures. Source: Section 3.
#
# **What it shows.**
#
# - **Statins: no difference.** In 26 statin trials the benefit per mmol/L was the same with type 2 diabetes (0.80)
#   and without (0.78); the ratio is 1.03 and its interval includes 1. This is the evidence the base case rests on.
# - **Later drugs: a little better with diabetes.** All four later trials point the same way, and pooled they give a
#   ratio of 0.90 (95% interval 0.84 to 0.97). Only IMPROVE-IT's own interaction was nominally significant (p = 0.023).
# - **How far to trust the second finding.** These are subgroup analyses, each one of a dozen or more in its trial. The
#   two trials with the most patients with diabetes whose papers are in this project without a diabetes row (FOURIER,
#   ODYSSEY OUTCOMES) are missing from the pool. One value is derived and one uses approximate errors. Treat 0.90 as a
#   possibility to test, not as a result.
#
# **Obicetrapib's LDL-C lowering with diabetes.** In BROADWAY the placebo-adjusted LDL-C fall was 36.1% with diabetes
# (95% CI 31.2 to 41.1) and 31.5% without (27.5 to 35.4) (supplementary Figure S3A; exploratory). So the drug lowers
# LDL-C at least as much in patients with diabetes.
#
# **What Section 3 showed.** Diabetes does not weaken the relative benefit of LDL-C lowering. In statin trials it
# makes no difference; in four later trials the benefit looks about 10% better with diabetes, on weak evidence.

# %%
display(Image(filename="sources/src_broadway_s3a_ldl_subgroups.png", width=560))  # the source figure

# %% [markdown]
# *Source.* BROADWAY. N Engl J Med 2025;393:51-62, supplementary appendix, Figure S3A (LDL-C percent change in subgroups), page 18. Peer-reviewed; exploratory subgroups.

# %% [markdown]
# ## Section 4. What it would do to PREVAIL
#
# **The question.** If the benefit really is 10% better with diabetes, how much does PREVAIL's high diabetes share
# move the forecast?
#
# **Why it matters.** This turns Section 3 into points of stop chance, so that it can be compared with the other
# inputs.
#
# **What we do.** Let ρ be the ratio of hazard ratios (1.00 for statins; 0.90 for the four later trials). A trial's
# hazard ratio is the event-weighted average of its two subgroups, on the log scale. If patients with diabetes supply
# a share w of the events, the trial's ln(HR) is the "without" value plus w × ln(ρ). The evidence behind the base case comes
# from trials in which patients with diabetes supplied a share w₀ of the events. So moving from those trials to
# PREVAIL multiplies the hazard ratio by
#
# ρ ^ (w − w₀).
#
# For w₀ we use the statin trials: 23% of their control-arm events were in patients with diabetes (CTT Figure 3:
# 192 + 2,920 of 13,275). For w we use Section 2.
#
# Then we rerun the base case's 200,000 worlds with every working world's hazard ratio multiplied by that factor. We keep
# each world's luck (its noise) exactly as it was, so only the truth changes.
#
# **Toy example.** ρ = 0.90, w = 0.53, w₀ = 0.23: the factor is 0.90^0.30 = 0.969. A hazard ratio of 0.800 becomes
# 0.775.

# %%
W0 = (192 + 2920) / (192 + 2920 + 10163)  # share of control-arm events in patients with diabetes in the statin trials (CTT Figure 3)
toy_factor = 0.90 ** (0.53 - 0.23)  # the toy factor
print(f"Toy: 0.90^0.30 = {toy_factor:.3f}; 0.800 x {toy_factor:.3f} = {0.800 * toy_factor:.3f}; w0 = {W0:.2f}")  # the toy line
works = W["works"]  # True where the drug works (step 11)
noise4 = W["z4i"] + W["l4_int"] * np.sqrt(D4I) / 2  # each world's interim MACE-4 luck: its Z minus its expected Z
noise3 = W["z3i"] + W["l3_int"] * np.sqrt(D3I) / 2  # each world's interim MACE-3 luck
z4_added = (W["z4f"] * np.sqrt(D4F) - W["z4i"] * np.sqrt(D4I)) / np.sqrt(D4F - D4I)  # Z of the events added by the final, recovered from the final Z
l4_added = np.where(np.abs(W["l4_int"]) > 0, W["l4_add"], 0.0)  # true ln(HR) of the added events (0 where the drug does nothing)
noise_added = z4_added + l4_added * np.sqrt(D4F - D4I) / 2  # luck of the added events


def rerun(factor):  # the base case's forecast with every working world's hazard ratio multiplied by `factor`; same luck
    shift = np.where(works, np.log(factor), 0.0)  # the change in ln(HR): only where the drug works
    z4 = -(W["l4_int"] + shift) * np.sqrt(D4I) / 2 + noise4  # new interim MACE-4 Z
    z3 = -(W["l3_int"] + shift) * np.sqrt(D3I) / 2 + noise3  # new interim MACE-3 Z (the same change in ln(HR))
    stop = (z4 > C4) & (z3 > C3)  # worlds that stop
    z4_add = -(l4_added + shift) * np.sqrt(D4F - D4I) / 2 + noise_added  # new Z of the added events
    z4_final = (np.sqrt(D4I) * z4 + np.sqrt(D4F - D4I) * z4_add) / np.sqrt(D4F)  # new final Z
    win = stop | (z4_final > CF)  # worlds that win by the full analysis
    return 100 * stop.mean(), 100 * win.mean()  # stop chance and win chance, in percent


BASE = rerun(1.0)  # no change: must reproduce step 11
rows = []  # one row per combination
for rho in (1.00, 0.97, 0.90, 0.84):  # no difference; the upper end, the centre and the lower end of the pooled interval
    for share in (0.40, 0.45, 0.50):  # PREVAIL's diabetes share
        w = share * 1.4 / (share * 1.4 + 1 - share)  # share of events from patients with diabetes (rate ratio 1.4)
        factor = rho ** (w - W0)  # multiplier on the hazard ratio
        stop_pct, win_pct = rerun(factor)  # the forecast with that multiplier
        rows.append({"ratio of HRs": rho, "diabetes share": share, "event share w": w, "factor on HR": factor, "median true HR": 0.800 * factor, "stop (%)": stop_pct, "win (%)": win_pct})  # keep the row
SENS = pd.DataFrame(rows)  # the table behind Figure 2
display(SENS.round(3))  # show it
central = SENS[(SENS["ratio of HRs"] == 0.90) & (SENS["diabetes share"] == 0.45)].iloc[0]  # the central what-if: ratio 0.90 and 45% diabetes
print(f"No difference: stop {BASE[0]:.1f}%, win {BASE[1]:.1f}%. Ratio 0.90 and 45% diabetes: factor {central['factor on HR']:.3f}, stop {central['stop (%)']:.1f}%, win {central['win (%)']:.1f}%")  # the answer
if CHECK:  # stop if a quoted number moves
    assert abs(BASE[0] - 100 * VALUE["p_stop_interim"]) < 0.01 and abs(BASE[1] - 100 * VALUE["p_win_by_full_analysis"]) < 0.01, "a factor of 1 must reproduce step 11"  # same worlds, same luck
    assert abs(W0 - 0.23) < 0.005 and abs(toy_factor - 0.969) < 0.0005, "w0 = 0.23; toy factor 0.969"  # quoted in the text
    assert abs(central["factor on HR"] - 0.969) < 0.002 and abs(central["stop (%)"] - 77.5) < 0.1, central  # quoted below
    assert abs(SENS["stop (%)"].max() - 82.9) < 0.1 and abs(SENS["stop (%)"][8] - SENS["stop (%)"][6] - 2.4) < 0.1, SENS["stop (%)"]  # quoted below

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))  # one chart
STYLE = {0.40: dict(ls=":", marker="o", mfc="white"), 0.45: dict(ls="-", marker="o", mfc=GOLD), 0.50: dict(ls="--", marker="o", mfc="white")}  # one line style per diabetes share
for share, style in STYLE.items():  # one line per diabetes share
    part = SENS[SENS["diabetes share"] == share]  # that share's rows
    ax.plot(part["ratio of HRs"], part["stop (%)"], color=GOLD, lw=1.8, ms=6, mec=GOLD, mew=1.4, **style)  # stop chance against the ratio of hazard ratios
    ax.text(0.834, part["stop (%)"].iloc[-1], f"{share:.0%} diabetes", fontsize=8, color=INK, va="center", ha="left")  # label at the line's end
ax.axhline(BASE[0], color=INK, lw=0.8, ls="--")  # the base case as frozen
ax.text(0.905, BASE[0] - 0.7, f"Base case as frozen: {BASE[0]:.1f}%", fontsize=8, color=INK, va="top")  # label
ax.axvspan(POOL[1], POOL[2], color=GREY, alpha=0.3, lw=0)  # 95% interval of the pooled ratio of the four later trials
ax.text(POOL[0], 85.6, "Four later trials:\n0.90 (0.84 to 0.97)", fontsize=8, color=NOTE, ha="center", va="top")  # label
ax.text(0.998, 85.6, "Statin trials:\nno difference", fontsize=8, color=NOTE, ha="left", va="top")  # label
ax.set_xlim(1.005, 0.795)  # x axis runs from "no difference" (left) to "much better with diabetes" (right)
ax.set_ylim(66, 86)  # y range
ax.set_xticks([1.00, 0.95, 0.90, 0.85, 0.80])  # round values of the ratio
ax.set_xticklabels(["1.00", "0.95", "0.90", "0.85", "0.80"])  # with two decimals
ax.set_xlabel("Hazard ratio with diabetes ÷ hazard ratio without (lower = drug works better with diabetes)")  # x axis
ax.set_ylabel("Chance of a stop at the interim (%)")  # y axis
ax.set_title("If the benefit is 10% better with diabetes, the base case's stop chance rises by about 9 points")  # takeaway
fig.savefig(FIG_DIR / "fig02_stop_chance_by_diabetes_effect.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_stop_chance_by_diabetes_effect.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** The base case's chance of a stop at the interim if the drug's relative benefit differs with diabetes. Gold
# lines: PREVAIL diabetes shares of 40% (dotted), 45% (solid) and 50% (dashed), with a rate ratio of 1.4 for diabetes.
# Dashed black line: the base case as frozen (no difference). Grey band: the 95% interval of the pooled ratio of four later
# trials. Modelled; the same 200,000 worlds and the same luck as step 11. Source: Sections 2-4.
#
# **What it shows.**
#
# - **On the statin evidence, diabetes changes nothing.** With a ratio of 1.00 the stop chance stays at 68.9%
#   whatever the diabetes share.
# - **On the later trials' evidence, it helps a little.** With a ratio of 0.90 and 45% diabetes, PREVAIL's hazard
#   ratio would be about 3% better than the statin relation predicts (0.800 becomes 0.775), and the stop chance would
#   rise from 68.9% to 77.5%. At the favourable end (ratio 0.84, 50% diabetes) it reaches about 83%.
# - **The diabetes share itself matters little.** Between 40% and 50% diabetes the stop chance moves by about 2
#   points. What matters is whether the effect differs at all.
#
# **For the measured-inputs scenario** the adjustment is smaller. Its k came from the later trials themselves, whose
# diabetes shares (27% to 46%) are close to PREVAIL's, so most of any diabetes effect is already inside its k.
#
# **In the scale of the other inputs.** Nine points is real, but small next to k (38 points) or the LDL-C path (30
# points) in step 14. It works in the base case's favour, and it rests on weak subgroup evidence. The base case stays as frozen.
#
# **What Section 4 showed.** Diabetes cannot hurt the forecast on the evidence in this project. If the benefit is 10%
# better with diabetes, the base case's stop chance rises by about 9 points; on the statin evidence it does not move.

# %% [markdown]
# ## Section 5. CETP inhibitors and diabetes itself
#
# **The question.** Does a CETP inhibitor change diabetes, apart from changing MACE?
#
# **What the papers in this project report.** In REVEAL, among patients without diabetes at the start, new-onset
# diabetes was less frequent on anacetrapib (5.3% against 6.0%; rate ratio 0.89, 95% CI 0.79 to 1.00). In BROADWAY,
# new-onset diabetes or worsening of glycaemic control was reported in 35.1% of patients on obicetrapib and 40.0% on
# placebo (safety table). Sources: REVEAL, N Engl J Med 2017;377:1217-27, page 1224; BROADWAY, N Engl J Med
# 2025;393:51-62, Table 3.
#
# **What it means here.** These are effects on blood sugar, not on heart attacks and strokes within the trial. The
# forecast does not use them. They are a reason why the class might do a little better in patients with diabetes over
# many years, which fits the direction of Section 3 without proving it.
#
# **What Section 5 showed.** CETP inhibitors slightly lowered the rate of new or worsening diabetes in two trials.
# The forecast does not depend on it.

# %% [markdown]
# ## Section 6. What is still missing
#
# 1. **PREVAIL's own baseline table.** The diabetes share used here (40-50%) is not from a primary source.
# 2. **The diabetes analyses of FOURIER and ODYSSEY OUTCOMES**, and CTT's separate 2008 analysis of statins in
#    diabetes. They are not in this project. A literature search on this question was started on 9 December 2026; its
#    report is separate from this step and should be used to check Section 3.
# 3. **PREVAIL's result by diabetes**, when the trial reports. It will be one subgroup among many.
#
# **What Section 6 showed.** The conclusion of this step rests on five trials' subgroup figures. Two large trials and
# one meta-analysis are still to be added.

# %% [markdown]
# ### Check yourself
#
# 1. A trial has 45% of patients with diabetes, and they have 1.4 times the event rate. What share of the events do
#    they supply?
#
# <details><summary>Answer</summary>
#
# 0.45 × 1.4 / (0.45 × 1.4 + 0.55) = 0.63 / 1.18 = 53%.
#
# </details>
#
# 2. Why does a higher event rate in patients with diabetes not change the chance of a stop?
#
# <details><summary>Answer</summary>
#
# Because the interim happens at a fixed number of events, not on a fixed date. A higher rate brings that number
# forward. The test at 1,200 events is the same test.
#
# </details>
#
# 3. The hazard ratio is 0.80 with diabetes and 0.80 without. Do patients with diabetes benefit equally?
#
# <details><summary>Answer</summary>
#
# Equally in relative terms. In absolute terms they benefit more, because 20% of a higher event rate is more events
# prevented.
#
# </details>
#
# ### Try one change
#
# **Predict:** if the drug worked 10% *worse* with diabetes (a ratio of 1.10), by about how much would the base case's stop
# chance fall with 45% diabetes? The next cell runs it.

# %%
w_45 = 0.45 * 1.4 / (0.45 * 1.4 + 0.55)  # share of events from patients with diabetes: 45% of patients, rate ratio 1.4
worse = rerun(1.10 ** (w_45 - W0))  # the base case's forecast if the hazard ratio were 10% higher with diabetes
print(f"Ratio 1.10 and 45% diabetes: factor {1.10 ** (w_45 - W0):.3f}; stop {worse[0]:.1f}% (the base case {BASE[0]:.1f}%); win {worse[1]:.1f}%")  # the answer
if CHECK:  # stop if a number quoted in the answer moves
    assert abs(worse[0] - 58.6) < 0.1, "58.6% if the drug worked 10% worse with diabetes"  # quoted in the answer

# %% [markdown]
# **Answer.** By about 10 points, to 58.6%: a little more than the favourable case raises it. None of the five trials
# in Section 3 points in this direction.

# %% [markdown]
# ### What step 17 passes on

# %%
rows = pd.DataFrame([
    ("prevail_diabetes_share", [0.40, 0.50], "share of patients with diabetes at baseline: low, high", "user's figure (9 Dec 2026); about 45% in a project memo (secondary)", "not in a primary source in this project", "same"),
    ("diabetes_rate_ratio", [round(float(R_LOW), 3), round(float(R_HIGH), 3)], "control-arm event rate with diabetes / without: low, high", "observed (four trials)", "CTT 2010; IMPROVE-IT; ACCELERATE; CLEAR Outcomes", "same"),
    ("diabetes_ratio_of_hrs_statins", [round(float(RATIO.ratio[0]), 3), round(float(RATIO["low 95%"][0]), 3), round(float(RATIO["high 95%"][0]), 3)], "HR with diabetes / HR without, per mmol/L, and 95% interval", "observed (CTT 2010 Figure 3)", "Lancet 2010;376:1670-81", "same"),
    ("diabetes_ratio_of_hrs_later_trials", [round(float(POOL[0]), 3), round(float(POOL[1]), 3), round(float(POOL[2]), 3)], "pooled HR with diabetes / HR without and 95% interval", "modelled from four trials' subgroup figures", "IMPROVE-IT; CLEAR Outcomes; REVEAL; ACCELERATE", "same"),
    ("diabetes_sensitivity_central", {"factor_on_hr": round(float(central["factor on HR"]), 4), "stop_pct": round(float(central["stop (%)"]), 2), "win_pct": round(float(central["win (%)"]), 2)}, "the base case with ratio 0.90 and 45% diabetes", "modelled (sensitivity; not in the forecast)", "Step 17", "smaller: already inside its k"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # this step's ledger rows
rows.insert(0, "step", THIS_STEP)  # which step wrote them
rows["value"] = rows["value"].map(json.dumps)  # values as text
rows["alternative"] = rows["alternative"].map(json.dumps)  # alternatives as text
SENS.round(4).to_csv("outputs/table_diabetes_sensitivity.csv", index=False)  # the sensitivity table, for the reader
ledger_file = Path("outputs/inputs_ledger.csv")  # the ledger file
old = pd.read_csv(ledger_file, dtype=str)  # the ledger so far
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's old rows
ledger.to_csv(ledger_file, index=False)  # write the ledger back
display(rows)  # show the new rows

# %% [markdown]
# **A source for the diabetes share (added in v07).** The company's Investor Day slide 95 (5 August 2026) gives 49%
# with diabetes in PREVAIL, inside the 40-50% used here. Step 18 shows the slide.
#
# **What Step 17 showed.** Diabetes raises the event rate (1.2 to 1.65 times), which moves the date of the interim and
# not its result. It does not weaken the relative benefit of LDL-C lowering: no difference in 26 statin trials, and
# about 10% better with diabetes in four later trials, on weak subgroup evidence. For PREVAIL with 40-50% diabetes this
# is worth between 0 and about 9 points of stop chance in the base case's favour. The forecast stays as frozen.
