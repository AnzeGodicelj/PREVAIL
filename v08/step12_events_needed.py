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
# # PREVAIL step 12: Events needed for a stop, and the chance of a stop
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** The same forecast seen from the other side: for each true hazard ratio, how many events a
# stop needs, and which true hazard ratio PREVAIL's 1,200 interim events need.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** Step 11 fixed the number of events and asked how often the trial stops. This step turns the question round: for a given true hazard ratio, how many events does a stop need? It shows why the answer of step 11 depends so strongly on the true effect.
#
# **Words used here** (see also step 00, Section 4): power (the chance of crossing the bar for one given true hazard ratio; step 00, Section 4.6), expected Z (the Z a trial would show without noise).
#
# **Python used here** (step 00, Section 3 has the basics): `lambda h: ...` is a one-line function without a name, used when a search needs a function only once; `brentq` (step 10) does the search.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # Normal distributions
from scipy.optimize import brentq  # find where a function crosses zero
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display  # show tables

THIS_STEP = "12"  # this step's number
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
D4I, D3I = VALUE["d4_interim"], VALUE["d3_interim"]  # interim events (step 01)
C4, C3, RHO = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"], VALUE["corr_mace4_mace3"]  # bars and correlation (step 10)
SHARE3 = D3I / D4I  # MACE-3 events per MACE-4 event (0.53)
GAP = float(np.mean(VALUE["mace3_gap"]))  # mean MACE-3 gap (0.04; step 09)
print(f"Ledger: {len(LEDGER)} rows; worlds: {len(W['stop']):,}; stop chance {W['stop'].mean():.1%}")  # confirm

# %% [markdown]
# ## Step 12. Events needed for a stop, and the chance of a stop
#
# **The question.** How many events does a stop need, and what is the chance of a stop?

# %% [markdown]
# ## Section 1. Two ways to ask the same question
#
# **Why it matters.** Step 11 fixed the event count (1,200) and averaged the chance of a stop over the possible true
# hazard ratios. One can also fix the true hazard ratio and ask how many events a stop needs. Both views use the same
# three things: the true effect, the number of events and the bars. They are the same calculation seen from two
# sides.
#
# **What we do.** For a true MACE-4 HR and D MACE-4 events, the expected Z values are m4 = −ln(HR4) × √D / 2 and
# m3 = −ln(HR4 − 0.04) × √(0.53 D) / 2 (step 09's mean gap; step 01's MACE-3 share). The chance that both cross is a
# **bivariate Normal** probability: two Normal noises with correlation 0.71 (step 10) must both land above their bars.
#
# **Toy example: MACE-4 alone.** With a true HR of 0.85 and 1,000 events, m4 = −ln(0.85) × √1,000 / 2 = 2.57, just
# below the bar 2.576. So MACE-4 alone crosses about half the time.

# %%
toy_m4 = -np.log(0.85) * np.sqrt(1000) / 2  # toy: expected Z
print(f"Toy: m4 = {toy_m4:.2f}; chance MACE-4 crosses = {stats.norm.sf(C4 - toy_m4):.0%}")  # 2.57 and about 50%
BVN = stats.multivariate_normal([0, 0], [[1, RHO], [RHO, 1]])  # two Normal noises with correlation 0.71


def p_stop(hr4, d4):  # chance that both interim tests cross, for a true MACE-4 HR and d4 MACE-4 events
    m4 = -np.log(hr4) * np.sqrt(d4) / 2  # expected MACE-4 Z
    m3 = -np.log(hr4 - GAP) * np.sqrt(SHARE3 * d4) / 2  # expected MACE-3 Z
    return BVN.cdf([m4 - C4, m3 - C3])  # P(noise4 > C4 - m4 and noise3 > C3 - m3), by symmetry of the Normal


def p_mace4(hr4, d4):  # chance that MACE-4 alone crosses
    return stats.norm.sf(C4 + np.log(hr4) * np.sqrt(d4) / 2)  # P(noise4 > C4 - m4)


P_1200_085 = p_stop(0.85, D4I)  # chance of a stop at HR 0.85 with 1,200 events
print(f"Stop chance at true HR 0.85 with {D4I} events: {P_1200_085:.1%}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(toy_m4 - 2.57) < 0.005  # quoted above

# %% [markdown]
# **What Section 1 showed.** The chance of a stop depends on the true HR, the event count and the bars. Fix any two
# and the third follows.

# %% [markdown]
# ## Section 2. Events needed for each true hazard ratio
#
# **What we do.** For each true MACE-4 HR we search for the event count at which the chance of a stop reaches 50% and
# 80%, for MACE-4 alone and for both tests. The search halves an interval until it is narrow (bisection on the log of
# the count). We compare with the base case's 1,200 interim and 1,530 final events.

# %%
def events_needed(hr4, target, both=True):  # smallest MACE-4 event count with a stop chance of at least `target`
    def miss(log_events):  # chance at this event count minus the target; zero at the answer
        events = np.exp(log_events)  # the search runs on the logarithm of the count, so it covers 20 to 1,000,000 events evenly
        chance = p_stop(hr4, events) if both else p_mace4(hr4, events)  # both tests must cross, or MACE-4 alone
        return chance - target  # negative below the answer, positive above it
    return float(np.exp(brentq(miss, np.log(20), np.log(1e6))))  # brentq finds the count at which `miss` is zero


HRS = [0.75, 0.78, 0.79, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92, 0.95]  # true MACE-4 HRs to tabulate
NEEDED = pd.DataFrame({"true MACE-4 HR": HRS,
                       "MACE-4 alone, 50%": [events_needed(h, 0.5, False) for h in HRS],
                       "MACE-4 alone, 80%": [events_needed(h, 0.8, False) for h in HRS],
                       "both tests, 50%": [events_needed(h, 0.5) for h in HRS],
                       "both tests, 80%": [events_needed(h, 0.8) for h in HRS],
                       "stop chance with 1,200 events (%)": [100 * p_stop(h, D4I) for h in HRS]})  # the table
NEEDED = NEEDED.round({"true MACE-4 HR": 2, "MACE-4 alone, 50%": 0, "MACE-4 alone, 80%": 0, "both tests, 50%": 0, "both tests, 80%": 0, "stop chance with 1,200 events (%)": 1})  # round for display
display(NEEDED)  # show it
NEEDED.to_csv("outputs/table_events_needed.csv", index=False)  # save it for the reader
nb = NEEDED.set_index("true MACE-4 HR")  # index by HR
print(f"At HR 0.80: {nb.loc[0.80, 'both tests, 50%']:.0f} events for 50%; at 0.85: {nb.loc[0.85, 'both tests, 50%']:.0f}; at 0.92: {nb.loc[0.92, 'both tests, 50%']:.0f}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(nb.loc[0.80, "both tests, 50%"] - 655) < 1 and abs(nb.loc[0.80, "both tests, 80%"] - 1101) < 1, nb.loc[0.80]  # quoted below
    assert abs(nb.loc[0.85, "both tests, 50%"] - 1182) < 1 and abs(nb.loc[0.92, "both tests, 50%"] - 4056) < 1, nb.loc[[0.85, 0.92]]  # quoted below

# %% [markdown]
# **What it shows.** At the base case's central HR of 0.80, both tests cross with a 50% chance after 655 MACE-4 events and
# with an 80% chance after 1,101. PREVAIL's 1,200 interim events are more than enough: the stop chance at HR 0.80 with
# 1,200 events is 84%. At the company's design target of a 15% reduction (HR 0.85), an even chance needs 1,182 events,
# about what the interim has. At the measured-inputs scenario's median HR (about 0.92), an even chance needs 4,056 events,
# more than the whole trial will ever have.

# %% [markdown]
# ## Section 3. The true hazard ratio needed with 1,200 events
#
# **The question.** PREVAIL's interim has about 1,200 events. Which true HR gives a 50% or an 80% chance of a stop?
#
# **What we do.** We solve p_stop(HR, 1,200) = 50% and 80% for the HR. Then we count the share of the base case's worlds
# whose true HR is at least that good.

# %%
HR_50 = brentq(lambda h: p_stop(h, D4I) - 0.5, 0.6, 0.99)  # true HR with a 50% stop chance at 1,200 events
HR_80 = brentq(lambda h: p_stop(h, D4I) - 0.8, 0.6, 0.99)  # true HR with an 80% stop chance
true_hr4 = np.exp(W["l4_int"])  # true interim MACE-4 HR of each world (step 11)
SHARE_50, SHARE_80 = (true_hr4 <= HR_50).mean(), (true_hr4 <= HR_80).mean()  # share of worlds at least that good
print(f"True HR for a 50% stop chance: {HR_50:.3f}; for 80%: {HR_80:.3f}")  # print
print(f"Share of base-case worlds with a true HR at or below {HR_50:.3f}: {SHARE_50:.1%}; at or below {HR_80:.3f}: {SHARE_80:.1%}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(HR_50 - 0.851) < 0.0005 and abs(HR_80 - 0.808) < 0.0005, (HR_50, HR_80)  # quoted below
    assert abs(SHARE_50 - 0.780) < 0.0005 and abs(SHARE_80 - 0.514) < 0.0005, (SHARE_50, SHARE_80)  # quoted below

# %%
ALT_HR = [float(x) for x in json.loads(LEDGER.set_index("name").alternative["true_hr4_interim_works_pct"]).split(",")]  # alternative: 10th, 50th, 90th percentile (drug works)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.12})  # two panels, one x axis
grid = np.linspace(0.70, 1.0, 121)  # true HRs
ax1.plot(grid, [100 * p_stop(h, D4I) for h in grid], color=GOLD, lw=2.2)  # stop chance with 1,200 events (both tests)
ax1.plot(grid, [100 * p_mace4(h, D4I) for h in grid], color=GOLD, ls=":", lw=1.6)  # MACE-4 alone
ax1.text(0.875, 50, "MACE-4 alone (dotted)", fontsize=8, color=INK)  # label right of the dotted curve
ax1.text(0.800, 25, "Stop: both tests (solid)", fontsize=8, color=INK, ha="right")  # label left of the solid curve
for h, pct in [(HR_80, 80), (HR_50, 50)]:  # the two thresholds
    ax1.plot([h, h], [0, pct], color=INK, ls="--", lw=0.8)  # vertical guide
    ax1.plot([0.70, h], [pct, pct], color=INK, ls="--", lw=0.8)  # horizontal guide
    ax1.text(h + 0.003, 3, f"{h:.3f}", color=INK, fontsize=8)  # value
ax1.set_ylim(0, 102)  # y range
ax1.set_ylabel(f"Chance of a stop\nwith {D4I:,} events (%)")  # y axis
ax1.set_title("With 1,200 events a stop needs a true HR of about 0.85 or better; most base-case worlds have one")  # takeaway
bins = np.arange(0.70, 1.0025, 0.005)  # HR bins
ax2.hist(true_hr4[W["works"]], bins=bins, color=GOLD, ec="white", lw=0.4, weights=np.full(W["works"].sum(), 100 / len(true_hr4)))  # base-case worlds where the drug works
ax2.hlines(4.5, ALT_HR[0], ALT_HR[2], color=NOTE, lw=1.6, ls="--")  # alternative: 80% range
ax2.plot(ALT_HR[1], 4.5, "o", color=NOTE, mfc="white", mew=1.5, ms=7)  # alternative: median
ax2.text(ALT_HR[2] + 0.004, 4.5, f"Measured-inputs scenario:\nmedian {ALT_HR[1]:.3f}, 80% range", fontsize=8, color=INK, va="center")  # label
ax2.text(0.705, 4.5, "Base case worlds\n(drug works)", fontsize=8, color=INK, va="center")  # label
ax2.axvline(HR_50, color=INK, ls="--", lw=0.8)  # the 50% threshold, carried down
ax2.set_ylim(0, 5.3)  # y range
ax2.set_xlim(0.70, 1.0)  # x range
ax2.set_xlabel("True MACE-4 hazard ratio at the interim (lower = more benefit)")  # x axis
ax2.set_ylabel("Share of worlds\nper 0.005 bin (%)")  # y axis
fig.savefig(FIG_DIR / "fig01_stop_vs_true_hr.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_stop_vs_true_hr.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** With 1,200 interim events, a stop is an even chance at a true MACE-4 HR of about 0.85 and an 80%
# chance at about 0.81; most of the base case's worlds lie below both. Top: chance of a stop (both tests cross; solid gold)
# and of MACE-4 crossing alone (dotted gold) for a given true HR, with the base case's bars, MACE-3 gap and correlation;
# dashed guides mark the 50% and 80% thresholds. Bottom: the base case's true interim MACE-4 HR in the 90% of worlds where the
# drug works (gold bars), with the 50% threshold carried down; dark grey row: the measured-inputs scenario's median and
# 80% range (drug works). Modelled. Source: steps 01, 09-11; v03 results.
#
# **What it shows.** With 1,200 events, a stop needs a true MACE-4 HR of 0.851 or better for an even chance, and 0.808
# or better for an 80% chance. In the base case, 78.0% of worlds have a true HR of 0.851 or better, and 51.4% of 0.808 or
# better. In the measured-inputs scenario, the median true HR is about 0.92, well to the right.
#

# %% [markdown]
# **The same answer as a chart of events.** The next chart draws the events needed for a stop at every true HR, with
# the event counts that PREVAIL will have.

# %%
hr_line = np.linspace(0.74, 0.95, 43)  # true HRs for the curves
need50 = np.array([events_needed(h, 0.5) for h in hr_line])  # events for a 50% stop chance
need80 = np.array([events_needed(h, 0.8) for h in hr_line])  # events for an 80% stop chance
fig, ax = plt.subplots()  # one chart
ax.plot(hr_line, need50, color=GOLD, lw=2.2)  # 50% curve
ax.plot(hr_line, need80, color=GOLD, lw=1.6, ls="--")  # 80% curve
ax.text(0.905, events_needed(0.905, 0.8) * 1.12, "80% chance", fontsize=8, color=INK, ha="right")  # label above the dashed curve
ax.text(0.915, events_needed(0.915, 0.5) / 1.35, "50% chance", fontsize=8, color=INK)  # label below the solid curve
for count, label in [(D4I, "Interim: 1,200 events"), (VALUE["d4_final"], "Final: 1,530 events")]:  # PREVAIL's event counts
    ax.axhline(count, color=INK, lw=0.8)  # the count
    ax.text(0.742, count * (1.06 if count > D4I else 0.86), label, fontsize=8, color=INK)  # label
for hr, colour, mfc, label in [(0.800, GOLD, GOLD, "Base case median 0.800"), (ALT_HR[1], NOTE, "white", f"Scenario median {ALT_HR[1]:.3f}")]:  # the two medians
    ax.plot(hr, 120, "^", color=colour, mfc=mfc, mew=1.5, ms=8, clip_on=False)  # marker on the x axis
    ax.text(hr, 150, label, fontsize=8, color=INK, ha="center")  # label
ax.set_yscale("log")  # events grow fast as the effect shrinks
ax.set_yticks([200, 500, 1000, 2000, 5000, 10000])  # readable ticks
ax.set_yticklabels(["200", "500", "1,000", "2,000", "5,000", "10,000"])  # in full
ax.minorticks_off()  # no minor ticks on the log axis
ax.set_xlim(0.74, 0.95)  # x range
ax.set_ylim(120, 15000)  # y range
ax.set_xlabel("True MACE-4 hazard ratio (lower = more benefit)")  # x axis
ax.set_ylabel("MACE-4 events needed for a stop (log scale)")  # y axis
ax.set_title("At HR 0.80 a stop needs about 650 events; at 0.92 about 4,000, more than the trial will ever have")  # takeaway
fig.savefig(FIG_DIR / "fig02_events_needed.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_events_needed.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** The events a stop needs grow fast as the true effect shrinks. Gold curves: MACE-4 events needed for a
# 50% (solid) and an 80% (dashed) chance that both interim tests cross, for each true MACE-4 HR, with the base case's bars,
# MACE-3 gap (0.04) and correlation (0.71). Black lines: PREVAIL's interim (1,200) and final (1,530) event counts in case
# A. Triangles: the median true HR of the base case (gold) and of the measured-inputs scenario (open dark grey). Modelled. Source:
# steps 01, 09, 10; v03 results.
#
# **What Section 3 showed.** The event count is not the bottleneck: the calendar fixes it near 1,200. The question is
# whether the true effect is near 0.80 (the base case) or near 0.92 (the measured-inputs scenario).

# %% [markdown]
# ## Section 4. Both views give the same answer
#
# **The question.** If we average the stop chance at each world's own true HR, do we get step 11's 68.9%?
#
# **What we do.** For each world we compute the exact chance of a stop given its true MACE-4 and MACE-3 HRs (a
# bivariate Normal probability, by numerical integration over the MACE-4 noise), then average over the worlds. Step 11
# instead drew one noise per world and counted stops. The two must agree within the simulation noise (the count has a
# standard error of 0.1 point).

# %%
e = np.linspace(-8, 8, 801)  # grid of MACE-4 noise values
de = e[1] - e[0]  # grid step
m4 = -W["l4_int"] * np.sqrt(D4I) / 2  # expected MACE-4 Z of each world
m3 = -W["l3_int"] * np.sqrt(D3I) / 2  # expected MACE-3 Z of each world
p_world = np.empty(len(m4))  # exact stop chance of each world
for start in range(0, len(m4), 20_000):  # 20,000 worlds at a time, to save memory
    s = slice(start, start + 20_000)  # this block
    above4 = e[None, :] > (C4 - m4[s])[:, None]  # MACE-4 noise above its bar, at each grid value
    p3 = stats.norm.sf((C3 - m3[s][:, None] - RHO * e[None, :]) / np.sqrt(1 - RHO ** 2))  # MACE-3 crosses, given the MACE-4 noise
    p_world[s] = np.sum(stats.norm.pdf(e)[None, :] * above4 * p3, axis=1) * de  # integrate over the MACE-4 noise
P_EXACT = p_world.mean()  # average exact stop chance
print(f"Average exact stop chance over the worlds: {P_EXACT:.2%}; step 11's count: {W['stop'].mean():.2%}")  # the two views
if CHECK:  # stop if a quoted number moves
    assert abs(P_EXACT - W["stop"].mean()) < 0.003  # the two views agree within the simulation noise (3 SE)
    assert abs(100 * P_EXACT - 68.71) < 0.005 and abs(100 * (W['stop'].mean() - P_EXACT) - 0.14) < 0.005  # quoted below

# %% [markdown]
# **What it shows.** Averaging the exact stop chance over the base case's worlds gives 68.7%; counting stops in step 11 gave
# 68.9%. The 0.14-point gap is the noise of step 11's single draw per world. The 68.9% has two sources: 78% of the base case's worlds have a true HR good
# enough for at least an even chance, and the noise turns some of those into continues and a few weaker worlds into
# stops.
#
# **What Section 4 showed.** "Chance of a stop at a fixed event count" and "events needed at a fixed true HR" are two
# readings of one calculation; both give the base case's 68.9%.

# %% [markdown]
# ## Section 5. Events needed for 80% power, at the interim and at the final
#
# **The question.** For each true hazard ratio, how many MACE-4 events does PREVAIL need for an 80% chance of
# success at the interim, and at the final analysis?
#
# **Why it matters.** Trials are usually sized for 80% or 90% power. Comparing the events needed with the events
# planned (1,200 and 1,530) shows for which true effects PREVAIL is well powered, at each look.
#
# **What we do.** Three curves of "events needed for 80% power" against the true MACE-4 hazard ratio.
#
# 1. **Interim, the stop rule:** MACE-4 above 2.576 and MACE-3 above 2.241 (the function of Section 2).
# 2. **Interim, MACE-4 alone:** the same without the MACE-3 condition.
# 3. **Final, the MACE-4 test alone:** Z above the final bar of 1.971. Here a formula gives the answer. The power is the
#    chance that the noise lifts Z over the bar: P(noise > 1.971 − expected Z). For 80% the expected Z must be
#    1.971 + 0.842, because standard Normal noise is above −0.842 in 80% of trials. With expected Z =
#    −ln(HR) × √D / 2, this gives D = 4 × (1.971 + 0.842)² / ln(HR)².
#
# We also compute the power PREVAIL has with its planned events, including the chance of a win by the full analysis
# at either look (by simulation, with the same true hazard ratio before and after the interim).
#
# **The hazard ratio on the axis** is the average over the events in that analysis. In the base case the effect grows
# with time (step 06), so the final analysis sees a slightly better average than the interim.
#
# **Toy example.** At a true hazard ratio of 0.80 the final test needs 4 × 2.813² / 0.223² = 636 events for 80%
# power. PREVAIL plans 1,530.

# %%
CF, D4F = VALUE["z_final_bar"], VALUE["d4_final"]  # final MACE-4 bar (step 10) and final event count (step 01)
Z80 = stats.norm.isf(0.20)  # standard Normal noise is above -0.842 in 80% of trials


def events_final(hr4, target=0.80):  # MACE-4 events at which the final test alone reaches the target power
    return 4 * (CF + stats.norm.isf(1 - target)) ** 2 / np.log(hr4) ** 2  # from expected Z = bar + 0.842


print(f"Toy: 4 x ({CF:.3f} + {Z80:.3f})^2 / ln(0.80)^2 = {events_final(0.80):.0f} events")  # the toy line
sim_rng = np.random.default_rng(VALUE["seed"] + 12)  # generator for the win-by-either-look simulation
n_sim = 200_000  # simulated trials per hazard ratio
e4 = sim_rng.standard_normal(n_sim)  # interim MACE-4 noise
e3 = RHO * e4 + np.sqrt(1 - RHO ** 2) * sim_rng.standard_normal(n_sim)  # interim MACE-3 noise, correlated 0.71
e_added = sim_rng.standard_normal(n_sim)  # noise of the MACE-4 events added between the interim and the final
rows80 = []  # one row per true hazard ratio
for hr in (0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95):  # true MACE-4 hazard ratios
    z4_int = -np.log(hr) * np.sqrt(D4I) / 2 + e4  # interim MACE-4 Z
    z3_int = -np.log(hr - GAP) * np.sqrt(D3I) / 2 + e3  # interim MACE-3 Z
    z4_add = -np.log(hr) * np.sqrt(D4F - D4I) / 2 + e_added  # Z of the added events
    z4_fin = (np.sqrt(D4I) * z4_int + np.sqrt(D4F - D4I) * z4_add) / np.sqrt(D4F)  # final MACE-4 Z
    win_either = ((z4_int > C4) & (z3_int > C3)) | (z4_fin > CF)  # a stop at the interim, or a final result above its bar
    rows80.append({"true MACE-4 HR": hr,
                   "events for 80%: interim stop": events_needed(hr, 0.80),
                   "events for 80%: interim, MACE-4 alone": events_needed(hr, 0.80, both=False),
                   "events for 80%: final test": events_final(hr),
                   "power with 1,200: interim stop (%)": 100 * p_stop(hr, D4I),
                   "power with 1,530: final test (%)": 100 * stats.norm.sf(CF + np.log(hr) * np.sqrt(D4F) / 2),
                   "win at either look (%)": 100 * win_either.mean()})  # one row
POWER80 = pd.DataFrame(rows80)  # the table behind Figure 3
POWER80.round({c: (2 if c == "true MACE-4 HR" else 1) for c in POWER80.columns}).to_csv("outputs/table_events_for_80pct_power.csv", index=False)  # save it for the reader (hazard ratio to 2 decimals)
display(POWER80.round({c: (2 if c == "true MACE-4 HR" else 0 if c.startswith("events") else 1) for c in POWER80.columns}))  # show it
HR80_INTERIM = HR_80  # true HR with 80% power for a stop at 1,200 events (Section 3)
HR80_INTERIM_M4 = np.exp(-2 * (C4 + Z80) / np.sqrt(D4I))  # the same for MACE-4 alone
HR80_FINAL = np.exp(-2 * (CF + Z80) / np.sqrt(D4F))  # true HR with 80% power for the final test at 1,530 events
print(f"80% power with the planned events: interim stop at a true HR of {HR80_INTERIM:.3f}; interim MACE-4 alone {HR80_INTERIM_M4:.3f}; final test {HR80_FINAL:.3f}")  # the three hazard ratios
p80 = POWER80.set_index("true MACE-4 HR")  # look-up by hazard ratio
if CHECK:  # stop if a quoted number moves
    assert abs(events_final(0.80) - 636) < 1 and abs(events_final(0.85) - 1198) < 1 and abs(events_final(0.92) - 4552) < 2, "final test: 636, 1,198 and 4,552 events"  # quoted below
    assert abs(p80.loc[0.80, "events for 80%: interim stop"] - 1101) < 2 and abs(p80.loc[0.85, "events for 80%: interim stop"] - 1980) < 3, "interim stop: 1,101 and 1,980 events"  # as in Section 2
    assert abs(HR80_INTERIM - 0.808) < 0.001 and abs(HR80_FINAL - 0.866) < 0.001 and abs(HR80_INTERIM_M4 - 0.821) < 0.001, "0.808, 0.821 and 0.866"  # quoted below

# %%
hr_line = np.linspace(0.70, 0.95, 51)  # true hazard ratios for the curves
need_stop = [events_needed(h, 0.80) for h in hr_line]  # interim, both tests
need_m4 = [events_needed(h, 0.80, both=False) for h in hr_line]  # interim, MACE-4 alone
need_final = events_final(hr_line)  # final test
fig, ax = plt.subplots(figsize=(6.5, 3.9))  # one chart
ax.plot(hr_line, need_stop, color=INK, lw=1.8, label="Interim: stop rule (MACE-4 and MACE-3)")  # solid black
ax.plot(hr_line, need_m4, color=INK, lw=1.0, ls=":", label="Interim: MACE-4 alone")  # dotted black
ax.plot(hr_line, need_final, color=INK, lw=1.8, ls="--", label="Final: MACE-4 test")  # dashed black
for planned, hr_at, text, spot in [(D4I, HR80_INTERIM, f"Interim, {D4I:,} events:\n80% power at HR {HR80_INTERIM:.3f}", (0.838, 330)), (D4F, HR80_FINAL, f"Final, {D4F:,} events:\n80% power at HR {HR80_FINAL:.3f}", (0.892, 620))]:  # the two planned counts and where their labels go
    ax.plot([0.70, hr_at], [planned, planned], color=GOLD, lw=2.0)  # the planned count, up to where its curve is met
    ax.plot(hr_at, planned, "o", color=GOLD, ms=8, mec="white", mew=1.0, zorder=5)  # where planned events give exactly 80%
    ax.annotate(text, xy=(hr_at, planned), xytext=spot, fontsize=8, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=NOTE, lw=0.6))  # label with a leader
ax.set_yscale("log")  # event counts span two orders of magnitude
ax.set_yticks([200, 500, 1000, 2000, 5000, 10000])  # readable ticks
ax.set_yticklabels(["200", "500", "1,000", "2,000", "5,000", "10,000"])  # as plain numbers
ax.minorticks_off()  # no minor ticks
ax.set_ylim(200, 12000)  # y range
ax.set_xlim(0.70, 0.95)  # x range
ax.legend(loc="upper left", title="Events needed for 80% power")  # which curve is which
ax.set_xlabel("True MACE-4 hazard ratio (lower = more benefit)")  # x axis
ax.set_ylabel("MACE-4 events")  # y axis
ax.set_title("The planned events give 80% power for a true HR of 0.81 at the interim and 0.87 at the final")  # takeaway
fig.savefig(FIG_DIR / "fig03_events_for_80pct_power.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig03_events_for_80pct_power.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 3.** MACE-4 events needed for 80% power, against the true MACE-4 hazard ratio. Solid: the interim stop
# rule (MACE-4 at p < 0.01 and MACE-3 at p < 0.025, two-sided). Dotted: the interim with MACE-4 alone. Dashed: the
# MACE-4 test at the final (Z > 1.971). Gold lines and dots: the planned 1,200 and 1,530 events, and the hazard ratio
# at which each gives exactly 80% power. Modelled. Source: Sections 2 and 5; bars from step 10; counts from step 01.
#
# **What it shows.**
#
# - **At the interim** the planned 1,200 events give 80% power for a stop if the true hazard ratio is 0.808 or
#   better (0.821 for MACE-4 alone). At 0.80 a stop needs 1,101 events; at 0.85 it needs 1,980, more than the trial
#   will ever have.
# - **At the final** the planned 1,530 events give 80% power if the true hazard ratio is 0.866 or better. At 0.80 the
#   final test needs only 636 events; at 0.85, 1,198; at 0.92, 4,552.
# - **So the interim is a test of a large effect and the final of a moderate one.** A true hazard ratio between about
#   0.81 and 0.87 would most likely not stop the trial early and would most likely win at the end. The base case's
#   central value (0.80) sits just on the favourable side of the interim's 80% line; the measured-inputs scenario's
#   (0.92) is beyond the reach of both looks.
#
# **What Section 5 showed.** With its planned events PREVAIL has 80% power for a true hazard ratio of 0.81 at the
# interim and 0.87 at the final. The interim asks for about twice as many events as the final for the same true
# effect, because its bars are higher and it needs two endpoints.

# %% [markdown]
# ### Check yourself
#
# 1. What is the difference between the 68.9% of step 11 and the stop chance at a true hazard ratio of 0.80?
#
# <details><summary>Answer</summary>
#
# The second is power: the chance for one assumed truth (about 84%). The first averages the power over all the truths that the base case considers possible, including the 10% of worlds with no benefit.
#
# </details>
#
# 2. At a true hazard ratio of 0.92, why can PREVAIL's interim hardly stop?
#
# <details><summary>Answer</summary>
#
# An even chance of a stop would need about 4,056 MACE-4 events. The interim has about 1,200 and the whole trial about 1,530.
#
# </details>
#
# ### Try one change
#
# **Predict:** at the base case's central truth (HR 0.80), would an interim with 950 events in place of 1,200 still stop more often than not? The next cell asks the function of Section 1.

# %%
for events in (950, D4I):  # the original target and the base case's count
    print(f"True HR 0.80, {events} events: stop chance {p_stop(0.80, events):.1%}")  # exact chance that both tests cross
if CHECK:  # stop if a number quoted in the answer moves
    assert abs(p_stop(0.80, 950) - 0.719) < 0.0005, "71.9% with 950 events"  # quoted in the answer

# %% [markdown]
# **Answer.** Yes: an even chance needs only 655 events at this truth, so 950 events still give a stop in about 72% of trials (84% with 1,200).

# %% [markdown]
# ### What step 12 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("events_needed_hr080", [round(nb.loc[0.80, "both tests, 50%"]), round(nb.loc[0.80, "both tests, 80%"])], "MACE-4 events for a 50% / 80% stop chance at true HR 0.80", "modelled", "Step 12", "not computed"),
    ("events_needed_hr085", [round(nb.loc[0.85, "both tests, 50%"]), round(nb.loc[0.85, "both tests, 80%"])], "MACE-4 events for a 50% / 80% stop chance at true HR 0.85", "modelled", "Step 12", "not computed"),
    ("hr_needed_at_interim", [round(HR_50, 4), round(HR_80, 4)], "true MACE-4 HR for a 50% / 80% stop chance with 1,200 events", "modelled", "Step 12", "0.853 / 0.813 (v03 bars)"),
    ("share_worlds_hr_needed", [round(float(SHARE_50), 6), round(float(SHARE_80), 6)], "share of worlds at or below each HR", "modelled", "Step 12", "1.8% at or below 0.853"),
    ("p_stop_exact_average", round(float(P_EXACT), 6), "probability", "modelled (check of step 11)", "Step 12", "not computed"),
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
# **What Step 12 showed.** With 1,200 interim events, a stop needs a true MACE-4 HR of about 0.85 for an even chance
# and about 0.81 for an 80% chance. At the base case's central 0.80, 655 events would give an even chance; at the
# measured-inputs scenario's 0.92, more events than the trial will ever have. Both views give the same 68.9%.
