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
# # PREVAIL step 08: The chance of no benefit, and BROADWAY's MACE result
#
# **Version v07, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case numbers 15 and 16: a 10% chance that obicetrapib does nothing for MACE, and no use
# of BROADWAY's MACE result as evidence.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** A drug can lower LDL-C and still not prevent events. One CETP inhibitor did exactly that. So the forecast keeps a share of worlds in which obicetrapib does nothing for MACE. This step also asks whether obicetrapib's own small outcome result should count as evidence.
#
# **Words used here** (see also step 00, Section 4): weight (how much a simulated world counts; a world that fits an observation better gets more weight), exploratory endpoint (measured, but not what the trial was designed to test).
#
# **Python used here** (step 00, Section 3 has the basics): `np.where(condition, a, b)` takes `a` where the condition is true and `b` elsewhere; `np.clip(x, 0, None)` replaces values below 0 by 0.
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

THIS_STEP = "08"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
SEED = VALUE["seed"]  # the model's seed (step 00)
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 08. The chance of no benefit, and BROADWAY's MACE result
#
# **The question.** How likely is it that obicetrapib lowers LDL-C but not MACE, and should BROADWAY's small MACE
# result change the forecast?

# %% [markdown]
# ## Section 1. Base case: a 10% chance of no benefit
#
# **Why it matters.** Steps 04-07 assume that lower LDL-C means fewer events. One CETP inhibitor lowered LDL-C and did
# not cut events. The base case keeps a share of worlds in which obicetrapib does nothing for MACE.
#
# **Where it comes from.** A modelling choice, based on ACCELERATE (assumed). The measured-inputs scenario uses the same
# 10%.
#
# **The case for it.** Four CETP inhibitors have had outcome trials (table below). Torcetrapib (ILLUMINATE) raised
# blood pressure and aldosterone, an off-target harm that obicetrapib does not share. Dalcetrapib (dal-OUTCOMES) hardly
# lowered LDL-C. Of the two that lowered LDL-C without off-target harm, anacetrapib (REVEAL) cut events after 4 years
# and evacetrapib (ACCELERATE) did not after 26 months. So the class has one clean failure, which a short follow-up
# may explain. A 10% chance that obicetrapib shares it is a judgment between those two readings.
#
# **Toy example: what 10% does.** If the drug works, a stop is 75% likely; if it does nothing, about 0.1%. The overall
# chance is 0.9 × 75% + 0.1 × 0.1% = 67.5%.

# %%
print(f"Toy: 0.9 x 75% + 0.1 x 0.1% = {0.9 * 75 + 0.1 * 0.1:.1f}%")  # toy result
CETP = pd.read_csv(io.StringIO("""trial|drug|patients|ldl_fall|follow_up|hr|note
ILLUMINATE|torcetrapib|15,067|25% (20 mg/dL)|18 months|1.25|off-target harm: blood pressure and aldosterone up
dal-OUTCOMES|dalcetrapib|15,871|about 0%|31 months|1.04|no LDL-C fall
ACCELERATE|evacetrapib|12,092|37 points (30 mg/dL)|26 months|1.01|LDL-C fell; no benefit
REVEAL|anacetrapib|30,449|17% (11 mg/dL; non-HDL-C 17 mg/dL)|49 months|0.91|benefit, in line with non-HDL-C
"""), sep="|")  # CETP inhibitor outcome trials: investor presentation 4 Nov 2026, slide 15, and the trial papers (observed)
display(CETP)  # show the table

# %%
display(Image(filename="sources/src_deck_cetp_trials.png", width=620))  # CETP trials slide

# %% [markdown]
# *Source.* NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 15 (prior CETP inhibitor outcome
# trials). Company statement; values checked against the trial papers in v03 step 07.

# %%
display(Image(filename="sources/src_accelerate_tab2.png", width=598))  # ACCELERATE Table 2

# %% [markdown]
# *Source.* Lincoff AM et al. Evacetrapib and cardiovascular outcomes in high-risk vascular disease (ACCELERATE). N
# Engl J Med 2017;376:1933-42, Table 2, page 1939. Peer-reviewed.
#
# **Counter-evidence.** The 10% could be too low: ACCELERATE is one of only two clean tests of the class, and it
# failed. It could be too high: ACCELERATE stopped early at 26 months, when CTT expects little benefit, and REVEAL and
# BROADWAY both point to a benefit. Both forecasts use 10%, so this number does not separate them.
#
# **What Section 1 showed.** One of the two CETP inhibitors that lowered LDL-C without off-target harm showed no
# benefit. The base case keeps 10% of worlds with no benefit; the measured-inputs scenario does the same.

# %% [markdown]
# ## Section 2. Base case: BROADWAY's MACE result is not used as evidence
#
# **The question.** Should the forecast give more weight to the worlds that fit BROADWAY's HR of 0.79?
#
# **Why it matters.** BROADWAY is the only outcome evidence for obicetrapib itself. **Weighting** means: give each
# simulated world a weight equal to how likely BROADWAY's observed result is in that world. Worlds that predict a
# BROADWAY HR near 0.79 get more weight.
#
# **Where it comes from.** The 3 Dec model did not use BROADWAY's MACE result (assumed). The measured-inputs scenario
# uses it as a weight.
#
# **The case for not using it.** MACE was an exploratory endpoint of a lipid trial, with 114 events, and the landmark
# split is post hoc. The company itself warns that BROADWAY's MACE data "may not be predictive" of PREVAIL (slide 20).
#
# **Toy example: a weight.** BROADWAY observed a log HR of −0.236 with a standard error of 0.193. A world that predicts
# −0.236 gets weight 1. A world that predicts 0 (no benefit) gets exp(−½ × (0.236 / 0.193)²) = 0.47.

# %%
BW_LOG_HR, BW_SE = VALUE["broadway_log_hr"]  # BROADWAY's log HR and its standard error (step 07)
toy_w0 = np.exp(-0.5 * ((BW_LOG_HR - 0.0) / BW_SE) ** 2)  # toy: weight of a no-benefit world
print(f"Toy: weight of a world that predicts no benefit = {toy_w0:.2f}")  # 0.47
if CHECK:  # stop if a quoted number moves
    assert abs(toy_w0 - 0.47) < 0.005  # quoted above

# %% [markdown]
# **What we do.** We repeat the base case's draws of k (step 07) and of the 10% no-benefit worlds, predict BROADWAY's 1-year
# log HR in each world (k × −0.0624, from step 07; 0 in no-benefit worlds), and compute each world's weight. Then we
# compare the weighted and unweighted chances. This uses its own random stream, so it is a check, not the forecast;
# step 14 runs the full forecast with the weight.

# %%
rng = np.random.default_rng(SEED + 8)  # random stream for this check
n = VALUE["n_worlds"]  # 200,000 worlds (step 00)
k_mean, k_sd = VALUE["k"]  # the base case's k (step 07)
k = np.clip(k_mean + k_sd * rng.standard_normal(n), 0, None)  # k of each world, cut at 0
works = rng.random(n) >= 0.10  # 90% of worlds: the drug works
k_bw = VALUE["k_broadway_implied"][0]  # the k that BROADWAY implies (step 07)
bw_pred_k1 = BW_LOG_HR / k_bw  # the base case's predicted BROADWAY log HR at k = 1 (step 07)
bw_pred = np.where(works, k * bw_pred_k1, 0.0)  # predicted BROADWAY log HR in each world
w = np.exp(-0.5 * ((BW_LOG_HR - bw_pred) / BW_SE) ** 2)  # weight of each world
P_WORKS_W = np.sum(w * works) / np.sum(w)  # chance the drug works, after weighting
K_MEAN_W = np.sum(w * k * works) / np.sum(w * works)  # mean k in working worlds, after weighting
print(f"Predicted BROADWAY HR at k = 1: {np.exp(bw_pred_k1):.3f}")  # 0.939
print(f"With BROADWAY as a weight: drug works {P_WORKS_W:.1%} (before 90.0%); mean k {K_MEAN_W:.3f} (before {np.mean(k[works]):.3f})")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(np.exp(bw_pred_k1) - 0.939) < 0.001  # quoted below
    assert abs(P_WORKS_W - 0.927) < 0.001 and abs(K_MEAN_W - 1.02) < 0.005, (P_WORKS_W, K_MEAN_W)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
bins = np.linspace(0, 2, 41)  # k bins
ax.hist(k[works], bins=bins, density=True, histtype="step", color=GOLD, lw=2.2)  # the base case's k (outline)
ax.hist(k[works], bins=bins, weights=w[works], density=True, histtype="step", color=TEAL, lw=1.4, ls="--")  # weighted by BROADWAY (dashed outline)
ax.plot([1.42, 1.52], [1.45, 1.45], color=GOLD, lw=2.2)  # key: the base case
ax.plot([1.42, 1.52], [1.30, 1.30], color=TEAL, lw=1.4, ls="--")  # key: weighted
ax.text(1.55, 1.45, f"Base case: mean k {np.mean(k[works]):.2f}", fontsize=8, va="center", color=INK)  # key text
ax.text(1.55, 1.30, f"Weighted by BROADWAY: mean k {K_MEAN_W:.2f}", fontsize=8, va="center", color=INK)  # key text
ax.set_xlim(0, 2)  # x range
ax.set_ylim(0, 1.75)  # y range
ax.set_xlabel("Delivered share of the CTT benefit (k), worlds where the drug works")  # x axis
ax.set_ylabel("Density")  # y axis
ax.set_title("Weighting the base case by BROADWAY's MACE result moves k slightly up, not down")  # takeaway
fig.savefig(FIG_DIR / "fig01_broadway_weight.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_broadway_weight.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Weighting the base case's worlds by BROADWAY's MACE result moves k slightly up, not down. Gold outline: case
# A's distribution of k in the worlds where the drug works (Normal, mean 1.0, SD 0.25, cut at 0); dashed teal outline:
# the same worlds weighted by how likely BROADWAY's HR of 0.79 is in each. n = about 180,000 simulated worlds. Modelled. Source: step 07; BROADWAY NEJM
# 2025.
#
# **What it shows.** At k = 1, the base case predicts a BROADWAY HR of only 0.939, so BROADWAY's 0.79 favours worlds with
# larger k and worlds where the drug works. Weighting raises the chance that the drug works from 90.0% to 92.7% and
# the mean k from 1.00 to 1.02.
#
# **Counter-evidence: leaving it out makes the base case more cautious.** Using BROADWAY's result would raise the base case's
# forecast, not lower it: step 14 runs the full forecast with the weight and gets a 72.3% stop chance instead of
# 68.9%. Leaving it out is therefore a cautious choice inside the base case.
#
# **What Section 2 showed.** The base case ignores BROADWAY's exploratory MACE result. With the base case's other numbers, using it
# would raise the chance that the drug works (to 92.7%) and the mean k (to 1.02).

# %% [markdown]
# ### Check yourself
#
# 1. If a stop is 75% likely when the drug works and 0.1% when it does nothing, and the drug does nothing in 10% of worlds, what is the overall chance?
#
# <details><summary>Answer</summary>
#
# 0.9 × 75% + 0.1 × 0.1% = 67.5%.
#
# </details>
#
# 2. Why does using BROADWAY's result push the base case's k up, not down?
#
# <details><summary>Answer</summary>
#
# At k = 1 the base case predicts a BROADWAY HR of 0.939. BROADWAY observed 0.79, a larger benefit, so worlds with a higher k fit it better.
#
# </details>
#
# ### Try one change
#
# **Predict:** in the toy example, what does doubling the no-benefit share from 10% to 20% do to the overall chance? The next cell computes it.

# %%
for p_none in (0.10, 0.20):  # share of worlds in which the drug does nothing
    print(f"No-benefit share {p_none:.0%}: overall chance = {(1 - p_none) * 75 + p_none * 0.1:.1f}%")  # weighted average of the two kinds of world

# %% [markdown]
# **Answer.** It takes away about 7.5 points: each point of no-benefit share costs about three quarters of a point of stop chance.

# %% [markdown]
# ### What step 08 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("p_no_benefit", 0.10, "share of worlds where obicetrapib does nothing for MACE", "assumed", "ACCELERATE NEJM 2017; CETP class record", 0.10),
    ("use_broadway_weight", False, "true or false", "assumed", "3 Dec model did not use it", True),
    ("broadway_weight_check", {"p_works": round(float(P_WORKS_W), 4), "k_mean": round(float(K_MEAN_W), 4)}, "after weighting the base case's worlds", "modelled (check)", "Step 08", "p_works 0.922, k_mean 0.61"),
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
# **What Step 08 showed.** The base case keeps a 10% chance that obicetrapib does nothing for MACE, as the measured
# alternative does. It leaves out BROADWAY's exploratory MACE result; using it would raise the base case's chances, not
# lower them.
