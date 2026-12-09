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
# # PREVAIL step 13: What "the trial continues" means, and futility
#
# **Version v07, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** How far an announced interim HR can stray from the truth, what a "continue" tells us under
# the base case, and what a futility rule would add.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** The DSMB will announce either "stop" or "continue". Each announcement carries information. A stop comes with a reported hazard ratio that is a little too good, because trials stop on lucky days. A continue tells us the interim result was not strong, which changes what we should expect from the final.
#
# **Words used here** (see also step 00, Section 4): selection (looking only at trials that passed a test), futility (stopping because success has become unlikely), conditional power (the chance of a final win given the interim result and an assumed true effect).
#
# **Python used here** (step 00, Section 3 has the basics): `x[mask]` keeps the values of x where the True/False array `mask` is True.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # Normal distribution
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display, Image  # show tables and source screenshots

THIS_STEP = "13"  # this step's number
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
ALT = json.loads(Path("inputs/v03_results_main.json").read_text())  # results of the measured-inputs scenario (v03)
D4I, D4F, D3I = VALUE["d4_interim"], VALUE["d4_final"], VALUE["d3_interim"]  # event counts (step 01)
C4, C3, RHO, ZF = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"], VALUE["corr_mace4_mace3"], VALUE["z_final_bar"]  # bars (step 10)
print(f"Ledger: {len(LEDGER)} rows; worlds: {len(W['stop']):,}")  # confirm

# %% [markdown]
# ## Step 13. What "the trial continues" means, and futility
#
# **The question.** What will the interim announcement tell us under the base case?

# %% [markdown]
# ## Section 1. Trials that stop early overstate the effect
#
# **Why it matters.** A stop happens when the estimate is good, and good estimates are partly luck. So an HR announced
# after a stop tends to look better than the truth.
#
# **What we do.** We simulate 100,000 interim analyses at the base case's central truth (MACE-4 HR 0.80, MACE-3 HR 0.76) with
# 1,200 and 640 events and the base case's bars, and compare the observed HR in trials that stop with the true HR.
#
# **Toy example.** A coin lands heads 50% of the time. Toss it 10 times and stop only at 8 or more heads. Every stopped
# run shows at least 80% heads, though the truth is 50%.

# %%
toy_rng = np.random.default_rng(VALUE["toy_seed"])  # toy random stream
toy_heads = toy_rng.binomial(10, 0.5, 100_000)  # toy: heads in 10 tosses, 100,000 runs
print(f"Toy: runs that stop ({np.mean(toy_heads >= 8):.1%}) show on average {toy_heads[toy_heads >= 8].mean() / 10:.0%} heads")  # toy
rng = np.random.default_rng(VALUE["seed"] + 2)  # random stream for this section
TRUE4, TRUE3 = 0.80, 0.76  # the base case's central true HRs
e4 = rng.standard_normal(100_000)  # MACE-4 noise
e3 = RHO * e4 + np.sqrt(1 - RHO ** 2) * rng.standard_normal(100_000)  # correlated MACE-3 noise
z4 = -np.log(TRUE4) * np.sqrt(D4I) / 2 + e4  # interim MACE-4 Z
z3 = -np.log(TRUE3) * np.sqrt(D3I) / 2 + e3  # interim MACE-3 Z
hr_obs = np.exp(-2 * z4 / np.sqrt(D4I))  # observed MACE-4 HR
stopped = (z4 > C4) & (z3 > C3)  # trials that stop
MEAN_OBS_STOP = float(np.exp(np.mean(np.log(hr_obs[stopped]))))  # average observed HR among stops (on the log scale)
print(f"True HR {TRUE4}: {stopped.mean():.1%} stop; their average observed HR is {MEAN_OBS_STOP:.3f}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(stopped.mean() - 0.84) < 0.005 and abs(MEAN_OBS_STOP - 0.788) < 0.0005, (stopped.mean(), MEAN_OBS_STOP)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
bins = np.arange(np.floor(hr_obs.min() / 0.005) * 0.005, hr_obs.max() + 0.01, 0.005)  # 0.005-wide bins covering every world
print(f"Worlds outside the bins: {((hr_obs < bins[0]) | (hr_obs >= bins[-1])).sum()}")  # should be 0
if CHECK:  # every world must be drawn
    assert ((hr_obs < bins[0]) | (hr_obs >= bins[-1])).sum() == 0  # no world left out
ax.hist([hr_obs[stopped], hr_obs[~stopped]], bins=bins, stacked=True, color=[GOLD, GREY], ec="white", lw=0.4,
        weights=[np.full(stopped.sum(), 100 / 100_000), np.full((~stopped).sum(), 100 / 100_000)], label=["Stop (both tests cross)", "Continue"])  # stop and continue, stacked
ax.axvline(TRUE4, color=INK, lw=1.0)  # true HR
ax.axvline(MEAN_OBS_STOP, color=INK, ls="--", lw=1.0)  # average among stops
ax.text(TRUE4 + 0.003, 4.75, f"True HR {TRUE4:.2f}", fontsize=8, color=INK)  # label
ax.text(MEAN_OBS_STOP - 0.003, 4.75, f"Average if stopped: {MEAN_OBS_STOP:.3f}", fontsize=8, color=INK, ha="right")  # label
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.85))  # which colour is which
ax.set_xlim(hr_obs.min() - 0.01, hr_obs.max() + 0.01)  # x range: every world shown
ax.set_ylim(0, 5.0)  # y range, room for the labels
ax.set_xlabel("Observed MACE-4 hazard ratio at the interim (lower = more benefit)")  # x axis
ax.set_ylabel("Share of simulated interims\nper 0.005 bin (%)")  # y axis
ax.set_title("At a true HR of 0.80, 84% of interims stop, and the stopped ones overstate the effect only slightly")  # takeaway
fig.savefig(FIG_DIR / "fig01_early_stop_bias.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_early_stop_bias.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** At the base case's central truth (HR 0.80), 84% of interim analyses stop, and the stopped ones report on
# average 0.788. Bars: observed interim MACE-4 HR in 100,000 simulated interim analyses with 1,200 MACE-4 and 640
# MACE-3 events (true HRs 0.80 and 0.76), stacked: gold = trials that stop (both tests cross), grey = trials that
# continue. Solid line: the true HR; dashed line: the average observed HR among stops (on the log scale).
# Simulation. Source: steps 01, 09, 10.
#
# **What it shows.** When the true effect is large, most trials stop, so the selection is mild: the stopped trials
# overstate the effect by about 0.01. Across all base-case worlds, the median observed HR after a stop is 0.782 (step 11).
#
# **What Section 1 showed.** Under the base case, an HR announced after a stop would likely be near 0.78-0.79, slightly
# better than the truth.

# %% [markdown]
# ## Section 2. What a "continue" means under the base case
#
# **The question.** If the DSMB says "continue", what does that tell us?
#
# **What we do.** We keep only the base case worlds that do not stop, and compare them with all worlds.

# %%
stop, works, win = W["stop"], W["works"], W["win"]  # per-world results (step 11)
cont = ~stop  # worlds that continue
true_hr4 = np.exp(W["l4_int"])  # true interim MACE-4 HR
P_NULL_ALL, P_NULL_CONT = (~works).mean(), (~works[cont]).mean()  # no-benefit share: all worlds, worlds that continue
HR_ALL = np.median(true_hr4[works])  # median true HR, drug works, all worlds
HR_CONT = np.median(true_hr4[works & cont])  # median true HR, drug works, worlds that continue
P_WIN_CONT = win[cont].mean()  # final win after a continue
print(f"No-benefit share: {P_NULL_ALL:.1%} before the interim, {P_NULL_CONT:.1%} after a continue")  # print
print(f"Median true HR (drug works): {HR_ALL:.3f} before, {HR_CONT:.3f} after a continue; final win after a continue {P_WIN_CONT:.1%}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(P_NULL_CONT - 0.321) < 0.0005 and abs(HR_CONT - 0.839) < 0.0005 and abs(P_WIN_CONT - 0.588) < 0.0005, (P_NULL_CONT, HR_CONT, P_WIN_CONT)  # quoted below

# %% [markdown]
# **What it shows.** Under the base case, a "continue" is bad news. Before the interim, 10% of worlds have no benefit; among
# the worlds that continue, 32.1% do. Where the drug works, the median true HR of the worlds that continue is 0.839,
# against 0.800 overall. The chance of a final win after a continue is 58.8%, against 87.2% before the interim.
# In the measured-inputs scenario a continue is the expected outcome (88% of worlds) and changes less (final win 31.1%).
#
# **What Section 2 showed.** Under the base case, a "continue" would cut the chance of a final win from 87% to 59% and would
# make a no-benefit world about three times as likely.

# %% [markdown]
# ## Section 3. If the DSMB also has a futility rule
#
# **The question.** What if the DSMB can also stop the trial because it is unlikely to succeed?
#
# **Why it matters.** PREVAIL's DSMB has pre-specified criteria for futility as well as efficacy (10-Q for Q3 2026,
# page 17), but they are not public, so the base case leaves futility out.
#
# **What we do.** A typical rule comes from another CETP-inhibitor trial: dal-OUTCOMES' DSMB could stop for futility if
# the **conditional power** (the chance that the final test wins, given the interim result and the trial's target
# effect) fell below 20%. We apply it to MACE-4 with PREVAIL's target, a 15% reduction (HR 0.85; Investor Day slide
# 88): CP = 1 − Φ((z_f − z_i √t − θ (1 − t)) / √(1 − t)), with θ = −ln(0.85) √1,530 / 2 the expected final Z under
# HR 0.85 and t = 1,200 / 1,530.
#
# **Toy example.** An interim Z of 1.0 gives CP = 1 − Φ((1.97 − 1.0 × 0.886 − 3.18 × 0.216) / 0.464) = 0.19, just below
# the limit, so the rule would stop the trial.

# %%
display(Image(filename="sources/src_dal_dsmb_charter.png", width=572))  # dal-OUTCOMES futility rule

# %% [markdown]
# *Source.* Schwartz GG et al. dal-OUTCOMES. N Engl J Med 2012;367:2089-99, supplementary appendix, page 3 (DSMB
# futility rule). Peer-reviewed.

# %%
t = D4I / D4F  # information fraction
theta = -np.log(0.85) * np.sqrt(D4F) / 2  # expected final Z under HR 0.85
toy_cp = 1 - stats.norm.cdf((ZF - 1.0 * np.sqrt(t) - theta * (1 - t)) / np.sqrt(1 - t))  # toy: CP at an interim Z of 1.0
print(f"Toy: theta = {theta:.2f}; CP at interim Z 1.0 = {toy_cp:.2f}")  # 3.18 and 0.19
cp = 1 - stats.norm.cdf((ZF - W["z4i"] * np.sqrt(t) - theta * (1 - t)) / np.sqrt(1 - t))  # conditional power of each world
fut = cont & (cp < 0.20)  # futility stop: no efficacy stop and conditional power below 20%
cont_f = cont & ~fut  # the trial continues under the rule
win_f = stop | (cont_f & (W["z4f"] > ZF))  # win at either look under the rule
P_FUT, P_FUT_NULL, P_FUT_WORKS = fut.mean(), fut[~works].mean(), fut[works].mean()  # futility stop: all, no benefit, drug works
P_CONT_F, P_WIN_F, P_WIN_CONT_F = cont_f.mean(), win_f.mean(), (W["z4f"][cont_f] > ZF).mean()  # continue, win, win after a continue
print(f"Futility stop {P_FUT:.1%} (no-benefit worlds {P_FUT_NULL:.1%}; drug works {P_FUT_WORKS:.1%}); continue {P_CONT_F:.1%}")  # print
print(f"Win by the full analysis {P_WIN_F:.1%}; final win after a continue {P_WIN_CONT_F:.1%}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(theta - 3.18) < 0.005 and abs(toy_cp - 0.19) < 0.005  # quoted above
    assert abs(P_FUT - 0.103) < 0.0005 and abs(P_FUT_NULL - 0.844) < 0.0005 and abs(P_FUT_WORKS - 0.020) < 0.0005  # quoted below
    assert abs(P_CONT_F - 0.209) < 0.0005 and abs(P_WIN_F - 0.869) < 0.0005 and abs(P_WIN_CONT_F - 0.863) < 0.0005  # quoted below

# %% [markdown]
# **What it shows.** Under this rule, the base case's interim ends three ways: 68.9% efficacy stop, 10.3% futility stop and
# 20.9% continue. The rule stops 84.4% of the no-benefit worlds and only 2.0% of the worlds where the drug works. A
# "continue" would then mean that neither bar was crossed, and the chance of a final win after it would be 86.3%: good
# news rather than bad. The win chance by the full analysis hardly moves (87.2% to 86.9%), because worlds that fail
# the futility test almost never win later. In the measured-inputs scenario the same rule gives a 37.7% futility stop.
#

# %%
OUTCOMES = pd.DataFrame({  # interim outcomes: efficacy stop, futility stop, continue
    "Base case, no futility rule": [stop.mean(), 0.0, cont.mean()],
    "Base case, dal-OUTCOMES-type rule": [stop.mean(), P_FUT, P_CONT_F],
    "Alternative, no futility rule": [ALT["p_stop_interim"], 0.0, 1 - ALT["p_stop_interim"]],
    "Alternative, dal-OUTCOMES-type rule": [ALT["p_stop_interim"], ALT["if_dal_outcomes_type_futility_rule"]["p_futility_stop"], ALT["if_dal_outcomes_type_futility_rule"]["p_continue"]],
}, index=["Stop for efficacy", "Stop for futility", "Continue"]).T  # one row per forecast and rule
if CHECK:  # stop if a quoted number moves
    assert np.allclose(OUTCOMES.sum(axis=1), 1, atol=0.002)  # each row adds to 100%
fig, ax = plt.subplots(figsize=(6.5, 3.0))  # one chart
STYLE = {"Stop for efficacy": dict(color=TEAL), "Stop for futility": dict(color=GREY, hatch="////", edgecolor=NOTE), "Continue": dict(color="#EEEEEE")}  # one style per outcome
for row, (name, shares) in enumerate(OUTCOMES.iterrows()):  # one bar per forecast and rule
    left = 0  # running start of each segment
    for outcome, share in shares.items():  # three outcomes
        if share > 0:  # skip empty segments
            ax.barh(row, 100 * share, left=left, height=0.6, lw=0, label=outcome if row == 1 else None, **STYLE[outcome])  # one segment
            ax.barh(row, 100 * share, left=left, height=0.6, fill=False, ec="white", lw=2)  # 2 px white gap around it
            colour = "white" if outcome == "Stop for efficacy" else INK  # readable text
            ax.text(left + 100 * share / 2, row, f"{100 * share:.0f}%", ha="center", va="center", fontsize=8, color=colour,
                    bbox=None if outcome != "Stop for futility" else dict(fc="white", ec="none", pad=0.6))  # value inside the segment
        left += 100 * share  # next segment
ax.set_yticks(range(len(OUTCOMES)))  # one tick per row
ax.set_yticklabels(OUTCOMES.index)  # row names
ax.invert_yaxis()  # the base case first
ax.set_xlim(0, 100.5)  # whole range, bars end inside the axis
ax.grid(False)  # no gridlines
ax.spines["left"].set_visible(False)  # no y axis line
ax.tick_params(axis="y", length=0)  # no y ticks
ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.22), ncol=3, handlelength=1.2)  # outcome key below the axis
ax.set_xlabel("Share of worlds (%)")  # x axis
ax.set_title("A futility rule would stop 38% of the scenario's worlds early but only 10% of the base case's")  # takeaway
fig.savefig(FIG_DIR / "fig02_interim_outcomes.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_interim_outcomes.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** What the interim announcement could be, under each forecast, without and with a dal-OUTCOMES-type
# futility rule (conditional power below 20% at HR 0.85). Segments: share of worlds that stop for efficacy (teal),
# stop for futility (hatched grey) and continue (light grey). Modelled; the base case from this step, the measured
# alternative from v03. Source: step 11; dal-OUTCOMES supplementary appendix, page 3; v03 results.
#
# **What Section 3 showed.** With a dal-OUTCOMES-type futility rule, the base case's interim would end in an efficacy stop
# (68.9%), a futility stop (10.3%) or a continue that keeps a high chance of a final win (86.3%).

# %% [markdown]
# ### Check yourself
#
# 1. At a true hazard ratio of 0.80, the trials that stop report 0.788 on average. Why not 0.80?
#
# <details><summary>Answer</summary>
#
# A trial stops only when its observed result is good enough. Good results are partly luck, so the stopped trials are a lucky selection.
#
# </details>
#
# 2. Under the base case, 10% of worlds have no benefit. Why is the share 32% among the worlds that continue?
#
# <details><summary>Answer</summary>
#
# Worlds with a real benefit mostly stop; worlds without one almost never do. So the no-benefit worlds pile up among those that continue.
#
# </details>
#
# ### Try one change
#
# **Predict:** is the overstatement larger or smaller when the true effect is weaker? The next cell repeats Section 1 with a true MACE-4 hazard ratio of 0.90 and the same noise.

# %%
z4_weak = -np.log(0.90) * np.sqrt(D4I) / 2 + e4  # interim MACE-4 Z at a true HR of 0.90, with the same noise as before
z3_weak = -np.log(0.86) * np.sqrt(D3I) / 2 + e3  # interim MACE-3 Z at a true HR of 0.86 (gap 0.04)
stopped_weak = (z4_weak > C4) & (z3_weak > C3)  # trials in which both tests cross
obs_weak = np.exp(np.mean(-2 * z4_weak[stopped_weak] / np.sqrt(D4I)))  # average observed MACE-4 HR of the stopped trials
print(f"True HR 0.90: {stopped_weak.mean():.1%} stop; their average observed HR is {obs_weak:.3f}")  # few stop, and those overstate the effect a lot
if CHECK:  # stop if a number quoted in the answer moves
    assert abs(stopped_weak.mean() - 0.177) < 0.0005 and abs(obs_weak - 0.831) < 0.0005, "17.7% and 0.831"  # quoted in the answer

# %% [markdown]
# **Answer.** Larger. At a true HR of 0.90 only 17.7% of trials stop, and they report 0.831 on average: 0.07 too good,
# against 0.012 too good at a true HR of 0.80. When the truth is weak, only very lucky trials stop. This is why an early stop should be read with the true effect in mind (step 16 does that).

# %% [markdown]
# ### What step 13 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("p_no_benefit_after_continue", round(float(P_NULL_CONT), 6), "share of worlds that continue", "modelled", "Step 13", "0.089"),
    ("median_true_hr4_after_continue", round(float(HR_CONT), 6), "hazard ratio (drug works)", "modelled", "Step 13", "not computed"),
    ("p_futility_stop_dal_rule", round(float(P_FUT), 6), "probability (if a dal-OUTCOMES-type rule applies)", "modelled", "dal-OUTCOMES appendix p.3; Step 13", ALT["if_dal_outcomes_type_futility_rule"]["p_futility_stop"] if "p_futility_stop" in ALT["if_dal_outcomes_type_futility_rule"] else 0.3774),
    ("p_continue_dal_rule", round(float(P_CONT_F), 6), "probability", "modelled", "Step 13", 0.5041),
    ("p_win_after_continue_dal_rule", round(float(P_WIN_CONT_F), 6), "probability", "modelled", "Step 13", 0.5348),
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
# **What Step 13 showed.** Under the base case, an HR announced after a stop would be near 0.78, a little better than the
# truth. Without a futility rule, a "continue" would cut the chance of a final win from 87% to 59%; with a
# dal-OUTCOMES-type rule, a continue would leave 86%.
