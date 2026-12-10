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
# # Session 5: Two looks, two endpoints and the false-positive budget
#
# **PREVAIL teaching course, session 5 of 8 (2 hours).** Course version 1.1, 10 December 2026. The numbers come from the
# forecast of version v08 (frozen on 8 December 2026).
#
# **What you will be able to do after this session**
#
# 1. Say what the **false-positive budget** (alpha) is, and why looking at the data twice uses more of it.
# 2. Show that the interim and final Z values are correlated, and why the correlation is √(1,200 / 1,530).
# 3. Derive PREVAIL's bars: 2.576 at the interim and 1.971 at the final.
# 4. Explain the stop rule, "MACE-4 **and** MACE-3 both cross", and why the MACE-3 condition costs no extra alpha.
# 5. Compute the chance of a stop for a given true HR, and the false-stop and false-win chances if the drug does
#    nothing.
#
# **Timetable**
#
# | Time | Part |
# |---|---|
# | 0:00-0:05 | Recap of Session 4 |
# | 0:05-0:20 | Part 1. The false-positive budget |
# | 0:20-0:45 | Part 2. Two looks at the same events |
# | 0:45-1:05 | Part 3. Choosing the two bars |
# | 1:05-1:15 | Break |
# | 1:15-1:40 | Part 4. Two endpoints: MACE-4 and MACE-3 |
# | 1:40-2:00 | Part 5. The whole rule, with sliders, and wrap-up |
#
# **Recap of Session 4.** Z = expected Z + standard Normal noise; expected Z = −ln(true HR) × √D / 2. Power is the
# chance that Z is above the bar. If the drug does nothing, expected Z = 0.
#
# **Where PREVAIL's rules come from.** None of these rules is in a public document. The interim bar (two-sided p below
# 0.01 for MACE-4) and the MACE-3 condition are company statements heard second-hand; the 2.5% one-sided total budget
# is the usual standard and an assumption of the forecast. See the assumptions report, Section 2.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read the values that the forecast saved
import numpy as np  # arithmetic on whole lists of numbers at once
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the course font
from scipy import stats, optimize  # Normal curves; solving an equation
from IPython.display import display, Image, Markdown  # show tables, pictures and formatted text
for font_file in Path("fonts").glob("*.ttf"):  # every font file in the fonts folder
    font_manager.fontManager.addfont(str(font_file))  # make the font available to the charts
plt.style.use("prevail.mplstyle")  # the course chart style
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib; the base case; light grey; text; notes
LEDGER = pd.read_csv("data/inputs_ledger_v08.csv", dtype=str)  # the values that the forecast (version v08) saved
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # a look-up: name of a value -> the value
CHECK = True  # True: stop if a number quoted in the text changes (for the course author)
SHOWN = set()  # source screenshots shown so far in this session
try:  # the sliders need the ipywidgets package
    import ipywidgets as widgets  # sliders and boxes
    HAVE_WIDGETS = True  # sliders can be shown
except ImportError:  # the package is not installed
    HAVE_WIDGETS = False  # no sliders: change the numbers in the code and run the cell again


def check(label, answer, correct, tol=0.0):  # say whether an exercise answer is right, without stopping the notebook
    if answer is None:  # nothing written yet
        print(f"{label}: no answer yet. Write it in the cell above, then run that cell and this one.")  # a reminder
        return  # stop here
    if isinstance(correct, (int, float)) and not isinstance(correct, bool):  # a number
        ok = abs(answer - correct) <= tol  # close enough
    else:  # text, True/False or a list
        ok = answer == correct  # exactly equal
    print(f"{label}: {'correct.' if ok else 'not yet. Read the hint, change your answer and run again.'}")  # the verdict


D4I, D4F, D3I = VALUE["d4_interim"], VALUE["d4_final"], VALUE["d3_interim"]  # 1,200 and 1,530 MACE-4 events; 640 MACE-3 events at the interim
print(f"Setup done. Sliders available: {HAVE_WIDGETS}.")  # confirm

# %% [markdown]
# ## Part 1. The false-positive budget (15 minutes)
#
# **The question.** If obicetrapib does nothing, how often should PREVAIL be allowed to "win" by chance?
#
# **The rule.** Regulators usually accept a 2.5% chance of a false win in the drug's favour (one-sided). This chance is
# called **alpha**, the false-positive budget. With one look, alpha = 2.5% means a bar of Z above 1.96, because a
# standard Normal Z is above 1.96 in 2.5% of trials.
#
# **Predict first.** If a trial looks at the data twice, and declares a win if **either** look is above 1.96, is the
# chance of a false win 2.5%, more, or less?

# %%
print(f"P(Z > 1.96) = {stats.norm.sf(1.96):.4f}; bar for 2.5%: {stats.norm.isf(0.025):.3f}; bar for 0.5%: {stats.norm.isf(0.005):.3f}")  # bars and their areas
if CHECK:  # course author's check
    assert abs(stats.norm.isf(0.005) - VALUE["z4_interim_bar"]) < 1e-5  # 2.576 is the bar for 0.5% one-sided (1% two-sided)

# %% [markdown]
# **What Part 1 showed.** Alpha is the chance of a false win. One look at 2.5% means a bar of 1.96. The interim bar,
# 2.576, is the bar for 0.5% one-sided, which is a two-sided p below 0.01.

# %% [markdown]
# ## Part 2. Two looks at the same events (25 minutes)
#
# **The question.** At the final analysis, 1,200 of the 1,530 events are the same events seen at the interim. How
# related are the two Z values?
#
# **By hand.** The score is a sum over events, so the final score = interim score + score of the 330 new events. Each
# event adds about 1/4 to the variance, so V_interim ≈ 1,200/4 and V_new ≈ 330/4. Then
#
# Z_final = (√1,200 × Z_interim + √330 × Z_new) / √1,530.
#
# The two parts are independent, so the **correlation** of Z_interim and Z_final is √(1,200 / 1,530) = **0.886**. In
# words: the final result is mostly the interim result again.
#
# **Correlation** runs from −1 to 1: 1 means the two always move together, 0 means they are unrelated.

# %%
null_rng = np.random.default_rng(VALUE["toy_seed"])  # a generator for no-effect trials
n_trials = 1_000_000  # one million no-effect trials (each is just two Normal numbers, so this is fast)
z_int = null_rng.standard_normal(n_trials)  # interim Z if the drug does nothing
z_new = null_rng.standard_normal(n_trials)  # Z of the 330 new events, independent of the interim
z_fin = (np.sqrt(D4I) * z_int + np.sqrt(D4F - D4I) * z_new) / np.sqrt(D4F)  # final Z: the formula above
print("Six single no-effect trials (interim Z, final Z):", np.round(np.c_[z_int[:6], z_fin[:6]], 2).tolist())  # look at single trials first
rho_looks = np.sqrt(D4I / D4F)  # theory: 0.886
print(f"Correlation of the two looks: simulated {np.corrcoef(z_int, z_fin)[0, 1]:.4f}; theory √(1200/1530) = {rho_looks:.4f}")  # the two agree
both_196 = ((z_int > 1.96) | (z_fin > 1.96)).mean()  # false win if either look uses 1.96
print(f"False-win chance if both looks use 1.96: {100 * both_196:.2f}% (more than 2.5%)")  # the cost of looking twice
if CHECK:  # course author's check
    assert abs(rho_looks - 0.886) < 0.0005 and abs(np.corrcoef(z_int, z_fin)[0, 1] - rho_looks) < 0.002 and abs(both_196 - 0.036) < 0.001  # quoted below

# %%
fig, ax = plt.subplots(figsize=(5.2, 4.2))  # one square-ish chart
ax.scatter(z_int[:3000], z_fin[:3000], s=4, color=GREY, alpha=0.7)  # 3,000 of the no-effect trials
ax.axvline(1.96, color=GOLD, lw=1.2)  # interim bar 1.96
ax.axhline(1.96, color=GOLD, lw=1.2)  # final bar 1.96
ax.set_xlabel("Interim Z (no effect)")  # x axis
ax.set_ylabel("Final Z (same trial)")  # y axis
ax.set_title("The two looks move together (correlation 0.886);\na false win can come from either", loc="left")  # takeaway
plt.show()  # draw it

# %% [markdown]
# **What it shows.** Points above the horizontal line **or** right of the vertical line are false wins. Because the two
# looks are strongly correlated, most trials that cross at one look also cross at the other, so the total is only a
# little above 2.5%: about 3.6%, not 5%.
#
# **What Part 2 showed.** The final Z reuses the interim events, so the two looks are correlated at √(1,200 / 1,530) =
# 0.886. Two looks at the same bar spend more than the budget.

# %% [markdown]
# ## Part 3. Choosing the two bars (20 minutes)
#
# **The question.** PREVAIL's interim bar is 2.576. What final bar keeps the total false-win chance at 2.5%?
#
# **The idea.** The interim spends P(Z_interim > 2.576) = 0.5%. The final bar c must make
# P(Z_interim > 2.576 **or** Z_final > c) = 2.5%. We find c by trying values until the chance is exactly 2.5%. Python's
# `optimize.brentq` does the trying. The chance of "neither crosses" is the area of the two-dimensional Normal curve
# below both bars, which `stats.multivariate_normal(...).cdf` gives.
#
# **Predict first.** Is c above or below 1.96?

# %%
LOOKS = stats.multivariate_normal([0, 0], [[1, rho_looks], [rho_looks, 1]])  # the two looks' Z values, if the drug does nothing


def false_win(final_bar, interim_bar=VALUE["z4_interim_bar"]):  # chance of a false win at either look
    return 1 - LOOKS.cdf([interim_bar, final_bar])  # 1 minus the chance that neither crosses


final_bar = optimize.brentq(lambda c: false_win(c) - 0.025, 1.5, 3.0)  # the c that makes the total exactly 2.5%
print(f"Final bar: {final_bar:.3f} (the forecast's value: {VALUE['z_final_bar']:.3f})")  # 1.971
print(f"Check by simulation: {100 * ((z_int > VALUE['z4_interim_bar']) | (z_fin > final_bar)).mean():.2f}% false wins")  # about 2.5%
print(f"Nominal one-sided p at the final: {stats.norm.sf(final_bar):.4f}; observed HR needed with 1,530 events: {np.exp(-2 * final_bar / np.sqrt(D4F)):.3f}")  # 0.0244 and 0.904
if CHECK:  # course author's check
    assert abs(optimize.brentq(lambda c: false_win(c, interim_bar=2.326) - 0.025, 1.5, 3.0) - 2.006) < 0.0005  # Your turn 1's answer
    assert abs(final_bar - VALUE["z_final_bar"]) < 0.001 and abs(stats.norm.sf(final_bar) - 0.0244) < 0.0001  # the forecast's bar
    assert abs(np.exp(-2 * final_bar / np.sqrt(D4F)) - VALUE["hr_needed"]["mace4_final"]) < 0.0005  # 0.904

# %% [markdown]
# **What it shows.** The final bar is 1.971, only a little above 1.96, because the interim spends just 0.5% and the
# two looks overlap so much. At the final, the trial needs an observed HR below 0.904.
#
# **Other ways to share the budget.** Many trials use a **spending function**, which sets the interim bar from the
# share of events seen. An O'Brien-Fleming-type function at 78% of the events would set the interim bar near 2.28 and
# make an early stop easier. PREVAIL's stated rule (p below 0.01) is stricter than that.
#
# ### Your turn 1
#
# Suppose the interim bar were 2.326 (one-sided 1%) instead of 2.576. Use `false_win` with `optimize.brentq` to find the
# new final bar, to three decimal places. **Predict first:** higher or lower than 1.971?

# %%
my_answer_1 = None  # for example optimize.brentq(lambda c: false_win(c, interim_bar=2.326) - 0.025, 1.5, 3.0)

# %%
check("Your turn 1", my_answer_1, optimize.brentq(lambda c: false_win(c, interim_bar=2.326) - 0.025, 1.5, 3.0), tol=0.0006)  # about 2.006

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# About 2.006: higher. The interim spends more of the budget (1% instead of 0.5%), so less is left for the final.
#
# </details>
#
# **What Part 3 showed.** The interim spends 0.5% of the 2.5% budget. Solving for the rest gives a final bar of 1.971.
#
# **Break: 10 minutes.**

# %% [markdown]
# ## Part 4. Two endpoints: MACE-4 and MACE-3 (25 minutes)
#
# **The question.** PREVAIL is said to stop early only if **both** MACE-4 (Z above 2.576) **and** MACE-3 (Z above 2.241,
# two-sided p below 0.025) cross. How likely is that, and what does it do to the false-positive budget?
#
# **Why the two tests are related.** MACE-3 (coronary death, MI, stroke) is part of MACE-4 (MACE-3 plus coronary
# revascularization). At the interim, about 640 of the 1,200 MACE-4 events are also MACE-3 events. If every MACE-3 event
# were also a first MACE-4 event, the correlation would be √(640 / 1,200) = 0.730, by the same rule as Part 2. Some
# MACE-3 events come after a patient's first MACE-4 event (a revascularization first, an MI later), so the forecast uses
# 0.71.
#
# **Expected Z of each test** (Session 4): MACE-4: −ln(HR4) × √1,200 / 2. MACE-3: −ln(HR3) × √640 / 2. The forecast takes
# the MACE-3 HR as 0.01 to 0.07 below the MACE-4 HR (average 0.04; Session 6 and the assumptions report).
#
# **By hand, the false stop.** If the drug does nothing, both expected Zs are 0. The chance that both cross is less than
# the chance that MACE-4 alone crosses (0.5%), because MACE-3 must cross too: about **0.20%**.
#
# **Why no extra alpha.** Adding "and MACE-3 too" can only remove stops, never add them. So it uses none of the budget;
# in fact it leaves some unspent.

# %%
RHO = VALUE["corr_mace4_mace3"]  # 0.71, the forecast's correlation of the two interim tests
C4, C3 = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"]  # the two bars: 2.576 and 2.241
GAP = float(np.mean(VALUE["mace3_gap"]))  # average difference between the MACE-4 and MACE-3 HRs: 0.04
TWO = stats.multivariate_normal([0, 0], [[1, RHO], [RHO, 1]])  # the two interim tests' noise


def p_stop(hr4, d4=D4I, d3=D3I, c4=C4, c3=C3, rho=RHO, gap=GAP):  # chance that both interim tests cross, for a true MACE-4 HR
    m4 = -np.log(hr4) * np.sqrt(d4) / 2  # expected MACE-4 Z
    m3 = -np.log(hr4 - gap) * np.sqrt(d3) / 2  # expected MACE-3 Z
    joint = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]])  # the two tests' noise
    return joint.cdf([m4 - c4, m3 - c3])  # P(noise4 > c4 - m4 and noise3 > c3 - m3), by symmetry of the Normal curve


print(f"√(640/1200) = {np.sqrt(D3I / D4I):.3f}; the forecast uses {RHO}")  # 0.730 and 0.71
false_stop = p_stop(1.0, gap=0.0)  # no effect on either endpoint
print(f"False stop if the drug does nothing: {100 * false_stop:.2f}% (MACE-4 alone: {100 * stats.norm.sf(C4):.2f}%)")  # 0.20% against 0.50%
stop_080 = p_stop(0.80)  # true MACE-4 HR 0.80, MACE-3 HR 0.76
print(f"Chance of a stop if the true MACE-4 HR is 0.80 (MACE-3 0.76): {100 * stop_080:.1f}% (MACE-4 alone: {100 * stats.norm.cdf(-np.log(0.8) * np.sqrt(D4I) / 2 - C4):.1f}%)")  # 84.2% against 90.1%
if CHECK:  # course author's check
    assert abs(np.sqrt(D3I / D4I) - 0.730) < 0.0005 and abs(false_stop - VALUE["false_win_if_no_effect"]["stop"]) < 0.0002 and abs(stop_080 - 0.842) < 0.0005  # quoted in the text

# %%
pair_rng = np.random.default_rng(VALUE["toy_seed"] + 3)  # a generator for this chart
e4 = pair_rng.standard_normal(4000)  # MACE-4 noise
e3 = RHO * e4 + np.sqrt(1 - RHO ** 2) * pair_rng.standard_normal(4000)  # MACE-3 noise: shares a part with MACE-4's, correlation 0.71
z4 = -np.log(0.80) * np.sqrt(D4I) / 2 + e4  # MACE-4 Z with a true HR of 0.80
z3 = -np.log(0.76) * np.sqrt(D3I) / 2 + e3  # MACE-3 Z with a true HR of 0.76
stop = (z4 > C4) & (z3 > C3)  # both cross
fig, ax = plt.subplots(figsize=(5.2, 4.2))  # one chart
ax.scatter(z4[~stop], z3[~stop], s=4, color=GREY, label="no stop")  # trials that continue
ax.scatter(z4[stop], z3[stop], s=4, color=TEAL, label="stop: both cross")  # trials that stop
ax.axvline(C4, color=GOLD, lw=1.2)  # MACE-4 bar
ax.axhline(C3, color=GOLD, lw=1.2)  # MACE-3 bar
ax.set_xlabel("Interim MACE-4 Z")  # x axis
ax.set_ylabel("Interim MACE-3 Z")  # y axis
ax.legend(loc="upper left", markerscale=3)  # which colour is which
ax.set_title(f"True HR 0.80: {100 * stop.mean():.0f}% of 4,000 simulated trials\nland top-right and stop", loc="left")  # takeaway
plt.show()  # draw it

# %% [markdown]
# **What it shows.** A stop needs a point in the top-right corner. Because the two tests move together, a trial that
# crosses on MACE-4 usually crosses on MACE-3 too, but not always: the MACE-3 condition takes the chance from 90.1%
# (MACE-4 alone) to 84.2%.
#
# **What Part 4 showed.** MACE-3 and MACE-4 share most of their events, so their Zs are correlated (0.71). Requiring both
# lowers the false-stop chance to 0.20% and the stop chance at a true HR of 0.80 from 90% to 84%.

# %% [markdown]
# ## Part 5. The whole rule, with sliders, and wrap-up (20 minutes)
#
# **The whole rule.** Stop at the interim if both tests cross; otherwise continue to 1,530 events and win if the final
# MACE-4 Z is above 1.971. If the drug does nothing, what is the total chance of a false win? The final Z shares the
# interim MACE-4 events, so we simulate the three Zs together.

# %%
z3_null = RHO * z_int + np.sqrt(1 - RHO ** 2) * null_rng.standard_normal(n_trials)  # interim MACE-3 Z with no effect, correlated with the interim MACE-4 Z
stop_null = (z_int > C4) & (z3_null > C3)  # false stop
win_null = stop_null | (z_fin > VALUE["z_final_bar"])  # false win: a stop, or a final result above its bar
print(f"No effect, simulated: false stop {100 * stop_null.mean():.2f}%; false win by the end {100 * win_null.mean():.2f}% (budget 2.5%)")  # 0.20% and about 2.45%
CF = VALUE["z_final_bar"]  # the final bar, 1.971 (Part 3)
r_f = np.sqrt(D4I / D4F)  # correlation of interim and final MACE-4 Z (Part 2)
COV3 = np.array([[1, RHO, r_f], [RHO, 1, RHO * r_f], [r_f, RHO * r_f, 1]])  # correlations of interim MACE-4, interim MACE-3 and final MACE-4 Z
below = lambda idx, lims: stats.multivariate_normal(np.zeros(len(idx)), COV3[np.ix_(idx, idx)]).cdf(lims)  # chance that the chosen Zs are all below their limits
stop_and_final_low = stats.norm.cdf(CF) - below([0, 2], [C4, CF]) - below([1, 2], [C3, CF]) + below([0, 1, 2], [C4, C3, CF])  # P(stop and final Z below its bar), by counting areas
exact_false_win = 1 - (stats.norm.cdf(CF) - stop_and_final_low)  # 1 - P(no stop and final Z below its bar)
print(f"Exact false win by the end: {100 * exact_false_win:.2f}%")  # 2.46%
if CHECK:  # course author's check
    assert abs(exact_false_win - 0.0246) < 0.0001 and abs(win_null.mean() - exact_false_win) < 0.0006 and stop_null.mean() < 0.0025  # quoted below

# %% [markdown]
# **What it shows.** If the drug does nothing, PREVAIL stops for efficacy 0.20% of the time and wins by the end 2.46%
# of the time (exact value; the simulation agrees within its noise). The total stays inside the 2.5% budget because the
# MACE-3 condition removes a few interim wins.

# %%
def show_rule(true_hr4=0.80, c4=2.576, c3=2.241, rho=0.71):  # the stop chance against the true HR, for any bars and correlation
    hr = np.linspace(0.65, 1.0, 71)  # true MACE-4 HRs
    stop_curve = [p_stop(h, c4=c4, c3=c3, rho=rho, gap=GAP if h < 1 else 0.0) for h in hr]  # stop chance at each
    m4_curve = stats.norm.cdf(-np.log(hr) * np.sqrt(D4I) / 2 - c4)  # MACE-4 alone
    fig, ax = plt.subplots(figsize=(6.5, 3.0))  # one chart
    ax.plot(hr, 100 * np.array(stop_curve), color=TEAL, lw=1.8, label="stop: both tests cross")  # the stop rule
    ax.plot(hr, 100 * m4_curve, color=NOTE, ls="--", lw=1.1, label="MACE-4 alone")  # for comparison
    here = p_stop(true_hr4, c4=c4, c3=c3, rho=rho)  # the chosen true HR
    ax.plot(true_hr4, 100 * here, "o", color=GOLD, ms=8, mec="white")  # mark it
    ax.set_xlabel("True MACE-4 HR (MACE-3 HR 0.04 lower)")  # x axis
    ax.set_ylabel("Chance of a stop at the interim (%)")  # y axis
    ax.legend(loc="upper right")  # which line is which
    ax.set_title(f"True HR {true_hr4:.2f}: stop {100 * here:.1f}%; no effect: false stop {100 * p_stop(1.0, c4=c4, c3=c3, rho=rho, gap=0.0):.2f}%")  # takeaway
    plt.show()  # draw it
    return round(here, 4)  # the stop chance


show_rule()  # the plain-Python way: try show_rule(true_hr4=0.85) or show_rule(c3=1.96)
if CHECK:  # course author's check
    assert abs(p_stop(0.85) - 0.509) < 0.0005  # Your turn 2's answer and the 51% quoted below
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_rule, true_hr4=widgets.FloatSlider(value=0.80, min=0.65, max=0.99, step=0.01), c4=widgets.FloatSlider(value=2.576, min=1.96, max=3.3, step=0.01), c3=widgets.FloatSlider(value=2.241, min=1.5, max=3.0, step=0.01), rho=widgets.FloatSlider(value=0.71, min=0.0, max=0.99, step=0.01));  # move any control

# %% [markdown]
# **What it shows.** The stop chance rises steeply between true HRs of 0.90 and 0.75. At 0.85 it is about 51%; at 0.80,
# 84%. Lower the correlation and the MACE-3 condition bites harder; raise the MACE-3 bar and fewer trials stop.
#
# ### Your turn 2
#
# What is the chance of a stop if the true MACE-4 HR is 0.85 (MACE-3 0.81)? Use `p_stop`. Three decimal places.

# %%
my_answer_2 = None  # for example p_stop(0.85)

# %%
check("Your turn 2", my_answer_2, float(p_stop(0.85)), tol=0.0006)  # about 0.509

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# `p_stop(0.85)` = 0.509. This matches the forecast's power table: 50.9% at an HR of 0.85.
#
# </details>
#
# ### Check yourself
#
# 1. Why does looking at the data twice need a higher bar than looking once?
# 2. Why is the correlation of the two looks √(1,200 / 1,530) and not 1,200 / 1,530?
# 3. Why does the MACE-3 condition use no extra alpha?
# 4. If the drug does nothing, what is the chance that PREVAIL stops for efficacy at the interim? That it wins by the
#    end?
# 5. Which of these rules is in a public document?
#
# <details><summary>Show the answers</summary>
#
# 1. Each look is a chance for noise to cross a bar. Two chances give more false wins unless the bars are higher.
# 2. Z is a sum divided by the square root of its variance; the shared part's weight is √(V_interim / V_final), and the
#    variances are in proportion to the events.
# 3. It can only stop fewer trials. It never adds a stop that MACE-4 alone would not make.
# 4. 0.20% at the interim, and 2.46% by the end (the forecast's simulation of 200,000 worlds gave 2.41%; the gap is
#    simulation error).
# 5. None. The interim bars are company statements heard second-hand; the 2.5% budget is an assumption.
#
# </details>
#
# **Words from this session.** *Alpha*: the false-positive budget. *Interim analysis*: a look before the planned end.
# *Correlation*: how strongly two results move together. *Spending function*: a rule that shares alpha between looks.
#
# **What Session 5 showed.** Looking twice at overlapping data spends more of the false-positive budget, so the bars
# are set together: 2.576 at the interim and 1.971 at the final keep the total at 2.5%. The stop also needs MACE-3 to
# cross, which costs no alpha and lowers the stop chance at a true HR of 0.80 from 90% to 84%.

# %% [markdown]
# ## Sources of the PREVAIL numbers in this session
#
# **What this is.** Every PREVAIL input this session uses, in order: its value, the kind of statement it is, its source,
# and the screenshot of that source. A screenshot already shown earlier in the session is not repeated. Where there is
# no screenshot, the reason is given: the number is a calculation, a setting or a model choice, or its source is a call
# transcript, meeting notes or a press release that is not held as a document in this project. Broker notes are cited by
# date and never shown. The full list for the whole forecast is in the forecast's assumptions report (version v08).

# %%
SOURCES = pd.read_csv("data/sources_v08.csv").fillna("").set_index("input")  # every PREVAIL input: what, value, kind, source, screenshots
CITE = pd.read_csv("data/screenshot_citations.csv").set_index("file").citation  # the full citation of each screenshot
SOURCES_USED = [  # the PREVAIL inputs this session uses, in order of first use
    "d4_interim",
    "d4_final",
    "d3_interim",
    "z4_interim_bar",
    "z3_interim_bar",
    "z_final_bar",
    "hr_needed",
    "corr_mace4_mace3",
    "mace3_gap",
    "false_win_if_no_effect",
    "toy_seed",
]  # end of the list
listed = []  # screenshots shown in this list
for name in SOURCES_USED:  # one input at a time
    row = SOURCES.loc[name]  # its row
    display(Markdown(f"**{row.what}** (`{name}`): {row.value}  \n*Kind:* {row.kind}. *Source:* {row.source}."))  # what it is, its value and its source
    for shot in [s for s in row.screenshots.split(";") if s]:  # each screenshot of this source
        if shot in SHOWN:  # shown earlier in the session
            display(Markdown(f"*Screenshot shown above:* {CITE[shot]}"))  # point back to it
            continue  # next screenshot
        display(Markdown(f"*Screenshot.* {CITE[shot]}"))  # its citation
        display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
        SHOWN.add(shot)  # remember it
        listed.append(shot)  # count it
    if row.no_screenshot:  # no screenshot for this input, or for part of it
        display(Markdown(f"*No screenshot{' for this part' if row.screenshots else ''}:* {row.no_screenshot}."))  # say why
wanted = {s for n in SOURCES_USED for s in SOURCES.loc[n].screenshots.split(";") if s}  # every screenshot these inputs have
print(f"{len(SOURCES_USED)} PREVAIL inputs listed; {len(wanted)} source screenshots, all shown in this session ({len(listed)} here, {len(wanted) - len(listed)} earlier)")  # the count
if CHECK:  # course author's check
    assert wanted <= SHOWN and all(Path("data/sources", s).exists() for s in wanted)  # every screenshot exists and was shown
