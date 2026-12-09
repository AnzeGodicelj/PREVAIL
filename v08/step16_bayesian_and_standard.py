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
# # PREVAIL step 16: Standard and Bayesian statistics on the same result
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** The same trial result can be read in two ways. This step does both, side by side, on
# four questions, and says where the two readings agree, where they differ, and which to use for what. It changes no
# forecast number.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** The **standard** (frequentist) reading asks: *if the drug did nothing, how often would
# luck alone give a result this good?* Its answers are the p-value, the bars and the confidence interval. It never
# says how likely it is that the drug works. The **Bayesian** reading asks: *given this result and what I believed
# before, how likely is it that the drug works, and how well?* It needs a starting belief, the **prior**, and gives an
# updated belief, the **posterior**. The price of the direct answer is that it depends on the prior.
#
# **Words used here.**
#
# - **Prior:** what you believe about the true hazard ratio before the data, written as a spread of possible values.
# - **Posterior:** the same after the data. Bayes' rule turns the prior into the posterior.
# - **Sceptical prior:** the belief of a reasonable doubter: "no effect" is the most likely value, and an effect as
#   large as the trial hopes for has only a 5% chance. **Enthusiastic prior:** centred on the hoped-for effect, with
#   only a 5% chance of no benefit.
# - **Flat prior:** no opinion at all: every value is equally likely before the data.
# - **Credible interval:** a range that holds the true value with a stated chance (for example 95%), given the data
#   and the prior.
# - **Shrinkage:** a Bayesian estimate lies between the observed value and the prior's centre; it is "shrunk" toward
#   the prior.
# - **Assurance** (or probability of success): the chance that the trial succeeds, averaged over the prior. The
#   forecast's 68.9% is an assurance.
#
# **Python used here** (step 00, Section 3): arrays, functions, tables. `np.interp(x, xs, ys)` reads a value off a
# curve given as points. `np.trapezoid(y, x)` gives the area under a curve.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # lets pandas read a table typed in as text
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # Normal distributions
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display  # show tables

THIS_STEP = "16"  # this step's number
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
SEED, TOY_SEED, N = VALUE["seed"], VALUE["toy_seed"], VALUE["n_worlds"]  # seeds and number of worlds (step 00)
D4I, D3I, D4F = VALUE["d4_interim"], VALUE["d3_interim"], VALUE["d4_final"]  # event counts (step 01)
C4, C3, CF, RHO = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"], VALUE["z_final_bar"], VALUE["corr_mace4_mace3"]  # the three bars and the correlation (step 10)
SE = 2 / np.sqrt(D4I)  # standard error of the observed ln(HR) with 1,200 events (step 02)
print(f"Ledger: {len(LEDGER)} rows; worlds: {len(W['stop']):,}; SE of ln(HR) at the interim: {SE:.4f}")  # confirm

# %% [markdown]
# ## Step 16. Standard and Bayesian statistics on the same result
#
# **The question.** Do standard and Bayesian statistics give different answers for PREVAIL, and is one of them better?

# %% [markdown]
# ## Section 1. Bayes' rule by counting worlds
#
# **The question.** A trial crosses p < 0.01. How likely is it that the drug does nothing?
#
# **Why it matters.** Many readers take a p-value of 0.01 to mean "a 1% chance that the drug does nothing". It does
# not. The p-value is computed *assuming* the drug does nothing. To say how likely that assumption is, we also need to
# know how common no-effect drugs were to begin with, and how often a working drug crosses the bar.
#
# **Toy example: 1,000 worlds.** Suppose the drug does nothing in 100 of 1,000 worlds (10%, the base case's value) and works
# in 900. A two-sided p < 0.01 in the direction of benefit happens by luck in 0.5% of the no-effect worlds: 0.5
# worlds. Suppose a working drug crosses in 80% of its worlds: 720 worlds. So 720.5 worlds cross, and the drug does
# nothing in 0.5 of them: 0.07%. Now let a doubter start from 500 no-effect worlds and 500 working ones: 2.5 and 400
# worlds cross, and the no-effect share is 0.6%. Same data, different starting belief, different answer. That is
# Bayes' rule.
#
# **What we do.** We check the toy against the base case's own 200,000 worlds (step 11): among the worlds in which MACE-4
# crosses its interim bar, we count those in which the drug does nothing.

# %%
for nothing, works_n in [(100, 900), (500, 500)]:  # two starting beliefs, as worlds out of 1,000
    cross_nothing = nothing * 0.005  # no-effect worlds that cross by luck (0.5% of them)
    cross_works = works_n * 0.80  # working worlds that cross (80% of them)
    share = cross_nothing / (cross_nothing + cross_works)  # among the worlds that cross, the share with no effect
    print(f"Toy: {nothing} no-effect worlds of 1,000: {cross_nothing + cross_works:.1f} cross; no effect in {share:.2%} of those")  # Bayes' rule as a count

works = W["works"]  # True where the drug works in that world (step 11)
cross4 = W["z4i"] > C4  # True where MACE-4 crosses its interim bar in that world
P_NULL_BEFORE = (~works).mean()  # share of no-effect worlds before any data: the prior
P_NULL_AFTER = (~works[cross4]).mean()  # share of no-effect worlds among those that cross: the posterior
P_CROSS_IF_NULL = cross4[~works].mean()  # how often a no-effect world crosses: the standard false-positive rate
print(f"Base case worlds: no effect in {P_NULL_BEFORE:.1%} before the data and in {P_NULL_AFTER:.3%} of the worlds that cross")  # prior and posterior
print(f"A no-effect world crosses in {P_CROSS_IF_NULL:.2%} of cases (the bar allows 0.5%)")  # the p-value's own promise
if CHECK:  # stop if a quoted number moves
    assert abs(100 * 0.005 / (100 * 0.005 + 900 * 0.8) - 0.0007) < 0.0001 and abs(500 * 0.005 / (500 * 0.005 + 500 * 0.8) - 0.006) < 0.0005, "toy: 0.07% and 0.6%"  # toy values
    assert abs(P_CROSS_IF_NULL - 0.005) < 0.002, "a no-effect world should cross about 0.5% of the time"  # the bar keeps its promise
    assert P_NULL_AFTER < 0.002, "after a crossing, no-effect worlds are rare under the base case"  # quoted below

# %% [markdown]
# **What it shows.** In the base case's worlds a no-effect drug crosses the MACE-4 bar about 0.5% of the time. That is what
# the standard approach promises, and it holds. But among the worlds that do cross, far fewer than 0.5% are no-effect
# worlds, because the base case started with only 10% of them and because working drugs cross often. The p-value (0.5% in one
# direction) and the chance of no effect after the result are different numbers that answer different questions.
#
# **What Section 1 showed.** A p-value says how often luck alone gives such a result. The chance that the drug works,
# given the result, also needs a prior. Counting worlds gives it.

# %% [markdown]
# ## Section 2. The update rule: the data's weight is the log-rank variance
#
# **The question.** How does a prior about the hazard ratio combine with a trial result?
#
# **Why it matters.** This is the whole of Bayesian analysis for a trial like PREVAIL, and it reuses the two numbers
# of step 02: the score U and its variance V.
#
# **The rule.** Work with ln(HR). Let the prior be a Normal curve with centre m₀ and standard deviation s₀. Let the
# trial observe y = ln(observed HR) with standard error s. Define each one's **weight** (its precision) as 1 divided
# by its variance: the prior's weight is 1 / s₀² and the data's weight is 1 / s². Then
#
# - posterior centre = (prior weight × m₀ + data weight × y) / (prior weight + data weight);
# - posterior weight = prior weight + data weight.
#
# The posterior is a weighted average of what you believed and what you saw. Now recall step 02: s = 1 / √V, so the
# data's weight is **V itself**, the log-rank variance, about D / 4. This is why V is called the information. A prior
# can be put on the same scale: a prior with standard deviation s₀ weighs as much as a trial with n₀ = 4 / s₀² events.
#
# **The sceptical prior** (Spiegelhalter, Freedman and Parmar, 1994): centre 0 (no effect), and a standard deviation
# chosen so that an effect as good as the hoped-for hazard ratio has only a 5% chance: s₀ = |ln(hoped-for HR)| / 1.645.
# We use 0.80, the base case's central value, as the hoped-for hazard ratio (PREVAIL's own design value is not public; assumed).
# The **enthusiastic prior** has the same spread and is centred on ln(0.80).
#
# **Toy example: the four patients of step 02.** Their score was U = 1.0 and their variance V = 0.5. So the data say
# ln(HR) = −U / V = −2.0 with a weight of 0.5, as much as 2 events. The sceptical prior weighs as much as 217 events.
# The posterior centre is −2.0 × 0.5 / (0.5 + 54.3) = −0.018: an HR of 0.98. Four patients cannot move a sceptic.

# %%
HOPED_HR = 0.80  # the hoped-for hazard ratio that defines the sceptical and the enthusiastic prior (assumed: the base case's central value)
S0 = abs(np.log(HOPED_HR)) / 1.645  # prior standard deviation: only 5% of the sceptical prior lies beyond the hoped-for effect
PRIOR_WEIGHT = 1 / S0 ** 2  # weight (precision) of that prior
N0 = 4 / S0 ** 2  # the same weight expressed as a number of events
print(f"Sceptical prior: centre 0, SD {S0:.4f} on ln(HR); weight {PRIOR_WEIGHT:.1f}, as much as a trial with {N0:.0f} events")  # 0.1357 and 217


def update(prior_centre, prior_sd, y, se):  # Normal prior + Normal data -> Normal posterior; returns its centre and SD
    w_prior = 1 / prior_sd ** 2  # weight of the prior
    w_data = 1 / se ** 2  # weight of the data (the log-rank variance V)
    centre = (w_prior * prior_centre + w_data * y) / (w_prior + w_data)  # weighted average of belief and data
    sd = np.sqrt(1 / (w_prior + w_data))  # the weights add; the SD is 1 / sqrt(total weight)
    return centre, sd  # posterior centre and SD on the ln(HR) scale


four_centre, four_sd = update(0.0, S0, -1.0 / 0.5, 1 / np.sqrt(0.5))  # the four patients: y = -U / V = -2.0, SE = 1 / sqrt(V)
print(f"Four patients: data say HR {np.exp(-2.0):.2f}; sceptical posterior HR {np.exp(four_centre):.3f}")  # the prior wins
Y_BAR = -C4 * SE  # ln(observed HR) of a result exactly at the interim bar: Z = 2.576
bar_centre, bar_sd = update(0.0, S0, Y_BAR, SE)  # the sceptic's posterior after such a result
print(f"1,200 events at the bar: observed HR {np.exp(Y_BAR):.3f}; sceptical posterior HR {np.exp(bar_centre):.3f} (the data weigh {D4I / (D4I + N0):.0%} of the total)")  # the data win
if CHECK:  # stop if a quoted number moves
    assert abs(S0 - 0.1357) < 0.0001 and abs(N0 - 217) < 0.5, "sceptical prior: SD 0.1357, 217 events"  # quoted in the text
    assert abs(np.exp(four_centre) - 0.98) < 0.005, "four patients: posterior HR 0.98"  # quoted in the text
    assert abs(np.exp(Y_BAR) - 0.862) < 0.0005 and abs(np.exp(bar_centre) - 0.882) < 0.0005, "at the bar: 0.862 observed, 0.882 for the sceptic"  # quoted below

# %%
grid = np.linspace(np.log(0.66), np.log(1.25), 500)  # values of ln(HR) for the three curves, over the range of the chart
prior_curve = stats.norm.pdf(grid, 0.0, S0)  # the sceptical prior
data_curve = stats.norm.pdf(grid, Y_BAR, SE)  # what the data alone say (the flat-prior posterior)
post_curve = stats.norm.pdf(grid, bar_centre, bar_sd)  # the sceptic's posterior
fig, ax = plt.subplots(figsize=(6.5, 3.3))  # one chart
ax.plot(np.exp(grid), prior_curve, color=NOTE, lw=1.4, ls="--")  # prior: dashed grey
ax.plot(np.exp(grid), data_curve, color=TEAL, lw=1.6)  # data: teal (obicetrapib's trial result)
ax.plot(np.exp(grid), post_curve, color=INK, lw=2.0)  # posterior: black
ax.text(1.09, 3.75, f"Sceptical prior\ncentre 1.00\nworth {N0:.0f} events", fontsize=8, color=INK, va="center")  # label
ax.text(np.exp(Y_BAR) - 0.065, 5.9, f"The data alone\nobserved HR {np.exp(Y_BAR):.3f}\n{D4I:,} events", fontsize=8, color=INK, ha="right", va="center")  # label
ax.text(np.exp(bar_centre) + 0.06, 6.6, f"Sceptic's posterior\nHR {np.exp(bar_centre):.3f}", fontsize=8, color=INK, ha="left", va="center")  # label
ax.axvline(1.0, color=INK, lw=0.8)  # no effect
ax.set_xlim(0.66, 1.25)  # x range
ax.set_ylim(0, 8.2)  # y range
ax.set_yticks([])  # the height itself is not read
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.set_xlabel("True MACE-4 hazard ratio (lower = more benefit)")  # x axis
ax.set_ylabel("Plausibility")  # y axis
ax.set_title("With 1,200 events the data outweigh a sceptic: the posterior sits close to the observed result")  # takeaway
fig.savefig(FIG_DIR / "fig01_prior_data_posterior.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_prior_data_posterior.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** A result exactly at PREVAIL's interim bar (observed MACE-4 HR 0.862 with 1,200 events), read by a
# sceptic. Dashed grey: the sceptical prior, centred on no effect and worth 217 events. Teal: what the data alone say.
# Black: the sceptic's posterior. Modelled; an illustration, not a PREVAIL result. Source: Section 2; bar from step 10;
# prior after Spiegelhalter, Freedman and Parmar (1994).
#
# **What it shows.** With four patients the prior decides everything. With 1,200 events the data carry 85% of the
# total weight, so even a sceptic ends close to the observed result: 0.882 against 0.862. The sceptic's doubt shrinks
# the *size* of the effect a little; it hardly touches its *direction*.
#
# **What Section 2 showed.** A Bayesian update is a weighted average of prior and data. The data's weight is the
# log-rank variance V ≈ D / 4 of step 02, so a prior can be measured in events: the sceptical prior is worth 217.

# %% [markdown]
# ## Section 3. Before the readout: power against assurance
#
# **The question.** What is the chance that the interim stops the trial?
#
# **Why it matters.** This is the forecast's own question. The two approaches answer it differently, and a number
# quoted without saying which one it is can mislead by tens of points.
#
# **What we do.** The **standard** answer is **power**: the chance of a stop for one assumed true hazard ratio. The
# **Bayesian** answer is **assurance**: the power averaged over a prior for the true hazard ratio. We compute the
# power curve once (the function of step 12), and average it over five priors:
#
# 1. the sceptical prior and 2. the enthusiastic prior of Section 2;
# 3. the base case's worlds (step 11: 10% no effect; otherwise a hazard ratio centred on 0.80);
# 4. the measured-inputs scenario, approximated from its published numbers (10% no effect; otherwise a Normal curve on
#    ln(HR) with median HR 0.920 and 10th to 90th percentile 0.879 to 0.955; v03 scenario report);
# 5. for reference, the scenario's own frozen result (11.9%), which used its full model.
#
# For the MACE-3 test we let ln(MACE-3 HR) = 1.23 × ln(MACE-4 HR). This equals the base case's central rule at 0.80 (0.76)
# and gives no MACE-3 effect when there is no MACE-4 effect.
#
# **Toy example.** If the power is 84% when the drug works as hoped and 0.2% when it does nothing, and you give
# "nothing" a 10% chance, the assurance is 0.9 × 84% + 0.1 × 0.2% = 75.6%, lower than the power.

# %%
print(f"Toy: 0.9 x 84% + 0.1 x 0.2% = {0.9 * 84 + 0.1 * 0.2:.1f}%")  # the toy line
BVN = stats.multivariate_normal([0, 0], [[1, RHO], [RHO, 1]])  # two Normal noises with correlation 0.71 (step 10)
RATIO3 = np.log(0.76) / np.log(0.80)  # ln(MACE-3 HR) / ln(MACE-4 HR) at the base case's centre: 1.23


def power_stop(hr4):  # chance that both interim tests cross for one true MACE-4 hazard ratio (the function of step 12)
    m4 = -np.log(hr4) * np.sqrt(D4I) / 2  # expected MACE-4 Z
    m3 = -RATIO3 * np.log(hr4) * np.sqrt(D3I) / 2  # expected MACE-3 Z
    return float(BVN.cdf([m4 - C4, m3 - C3]))  # chance that both noises clear their bars


HR_GRID = np.exp(np.linspace(np.log(0.55), np.log(1.45), 181))  # 181 true hazard ratios, evenly spaced on the log scale
POWER = np.array([power_stop(h) for h in HR_GRID])  # the power curve: one chance per hazard ratio
LOG_GRID = np.log(HR_GRID)  # the same grid as ln(HR)


def assurance_normal(centre, sd, p_nothing=0.0):  # power averaged over a prior: a share with no effect, the rest Normal on ln(HR)
    density = stats.norm.pdf(LOG_GRID, centre, sd)  # the prior's curve on the grid
    averaged = np.trapezoid(POWER * density, LOG_GRID)  # area under power x prior
    return p_nothing * power_stop(1.0) + (1 - p_nothing) * averaged  # mix in the no-effect worlds


ALT_SD = (np.log(0.955) - np.log(0.879)) / (2 * 1.2816)  # SD of ln(HR) that puts the 10th and 90th percentiles at 0.879 and 0.955
POWER_080 = power_stop(0.80)  # power at the hoped-for effect
base_case_power = np.interp(W["l4_int"], LOG_GRID, POWER)  # each base-case world's power, read off the curve at its own true HR
ASSURANCE = pd.DataFrame([  # one row per way of answering "what is the chance of a stop?"
    ("Standard: power at a true HR of 0.80", POWER_080),
    ("Standard: power at a true HR of 0.92", power_stop(0.92)),
    ("Bayesian: enthusiastic prior", assurance_normal(np.log(HOPED_HR), S0)),
    ("Bayesian: the base case's worlds (step 11: 68.9%)", float(base_case_power.mean())),
    ("Bayesian: sceptical prior", assurance_normal(0.0, S0)),
    ("Bayesian: measured-inputs scenario, approximated", assurance_normal(np.log(0.920), ALT_SD, 0.10)),
    ("Bayesian: measured-inputs scenario, its own model (v03)", ALT["p_stop_interim"]),
], columns=["answer", "chance of a stop"])  # the table behind Figure 2
display((100 * ASSURANCE.set_index("answer")).round(1))  # show it in percent
if CHECK:  # stop if a quoted number moves
    a = dict(zip(ASSURANCE.answer, ASSURANCE["chance of a stop"]))  # look-up by name
    assert abs(POWER_080 - 0.842) < 0.001, "power at 0.80 is 84.2%"  # as in steps 10 and 12
    assert abs(a["Bayesian: the base case's worlds (step 11: 68.9%)"] - VALUE["p_stop_interim"]) < 0.01, "averaging the power over the base case's worlds must give step 11's answer within 1 point"  # same forecast
    assert abs(a["Bayesian: measured-inputs scenario, approximated"] - ALT["p_stop_interim"]) < 0.03, "the approximation of the scenario should be within 3 points of its own model"  # the approximation is fair
    assert abs(a["Bayesian: sceptical prior"] - 0.131) < 0.002 and abs(a["Bayesian: enthusiastic prior"] - 0.650) < 0.002, "sceptic 13%, enthusiast 65%"  # quoted below
    assert abs(a["Standard: power at a true HR of 0.92"] - 0.078) < 0.002 and abs(a["Bayesian: measured-inputs scenario, approximated"] - 0.098) < 0.004, "8% power at 0.92; alternative approximated at 10%"  # quoted below

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))  # one chart
y = np.arange(len(ASSURANCE))  # one row per answer
colours = [INK, INK, NOTE, GOLD, NOTE, NOTE, NOTE]  # standard answers black; the base case gold; other priors grey
fills = [INK, INK, NOTE, GOLD, NOTE, "white", "white"]  # the scenario's two rows are open bars
for yy, row, colour, fill in zip(y, ASSURANCE.itertuples(), colours, fills):  # one bar per row
    value = 100 * row[2]  # chance in percent
    ax.barh(yy, value, height=0.62, color=fill, ec=colour, lw=1.2, ls="--" if fill == "white" else "-")  # the bar
    ax.text(value + 1.2, yy, f"{value:.1f}%", va="center", fontsize=8, color=INK)  # its value
ax.axhline(1.5, color=NOTE, lw=0.8)  # rule between the standard and the Bayesian answers
ax.set_yticks(y)  # one tick per row
ax.set_yticklabels(ASSURANCE.answer)  # row names
ax.invert_yaxis()  # first row on top
ax.set_xlim(0, 100)  # chances from 0 to 100%
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.set_xlabel("Chance that the interim stops the trial for efficacy (%)")  # x axis
ax.set_title("One trial, one rule: 84% power at HR 0.80, but a chance of success from 10% to 69% by prior")  # takeaway
fig.savefig(FIG_DIR / "fig02_power_and_assurance.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_power_and_assurance.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** The chance that PREVAIL's interim stops for efficacy, answered seven ways. Black bars: standard power
# at two assumed true hazard ratios. Gold bar: the assurance under the base case. Grey bars: the
# assurance under an enthusiastic and a sceptical prior. Open dashed bars: the measured-inputs scenario, approximated here
# and from its own model. Modelled. Source: Section 3; power function from step 12; priors from Section 2 and step 11.
#
# **What it shows.** Power is a statement about one assumed truth: 84% if the true hazard ratio is 0.80, about 8% if
# it is 0.92. Assurance averages over what might be true, and it is always pulled away from the power at the hoped-for
# value: even an enthusiast, centred on 0.80, gets 65%, not 84%, because some of the enthusiast's worlds have a small
# effect, and the worlds with a large effect cannot make up for them. A sceptic gets 13%. The forecast's 68.9% and 11.9% are both assurances. They
# differ because their priors differ, not because their statistics do.
#
# **What Section 3 showed.** Before the readout, the standard approach can only say "if the truth is X, the chance is
# Y". A single chance of success needs a prior, so the forecast is Bayesian at heart, and its answer is only as good
# as its prior: steps 01-10 and 14 are an argument about that prior.

# %% [markdown]
# ## Section 4. At the readout: the p-value against the posterior
#
# **The question.** Suppose the interim reports a hazard ratio. What does each approach say?
#
# **Why it matters.** The announcement will give a hazard ratio and a p-value. Investors will want "how likely is it
# that the drug really works, and how well?" Only the Bayesian reading answers that, and its answer depends on the
# prior.
#
# **What we do.** We take two possible results with 1,200 events: an observed MACE-4 hazard ratio exactly at the bar
# (0.862), and the base case's median result if the trial stops (0.782, step 11). For each we compute:
#
# - the **standard** reading: Z, the two-sided p-value and the 95% confidence interval;
# - the **Bayesian** reading under five priors: flat, sceptical, enthusiastic, the base case's worlds and the approximated
#   measured-inputs scenario. For each: the chance that the drug has any benefit (HR < 1), the chance of a benefit worth
#   having (HR < 0.90), and the posterior median hazard ratio with its 95% credible interval.
#
# For the three Normal priors the update rule of Section 2 gives the posterior directly. The base case's prior is not a
# Normal curve (10% of its worlds have no effect at all), so we use its 200,000 worlds: each world gets a **weight**
# equal to how well its true hazard ratio fits the observed one, and the posterior is the weighted set of worlds. Step
# 08 used the same method for BROADWAY.
#
# **Toy example: a weight.** A world whose true ln(HR) equals the observed value gets weight 1. A world that is two
# standard errors away gets weight exp(−0.5 × 2²) = 0.14.

# %%
print(f"Toy: weight two standard errors away = {np.exp(-0.5 * 2 ** 2):.2f}")  # the toy line
alt_rng = np.random.default_rng(SEED + 16)  # generator for the approximated alternative's worlds
alt_works = alt_rng.random(N) >= 0.10  # 90% of its worlds have a benefit
alt_log_hr = np.where(alt_works, np.log(0.920) + ALT_SD * alt_rng.standard_normal(N), 0.0)  # true ln(HR): Normal where the drug works, 0 where not
WORLD_PRIORS = {"The base case's worlds": W["l4_int"], "Measured-inputs scenario (approximated)": alt_log_hr}  # true ln(HR) of every world, for the two world-based priors
NORMAL_PRIORS = {"Flat (the data alone)": (0.0, 1e6), "Sceptical": (0.0, S0), "Enthusiastic": (np.log(HOPED_HR), S0)}  # centre and SD of the three Normal priors


def weighted_quantile(values, weights, q):  # the value below which a share q of the total weight lies
    order = np.argsort(values)  # positions from the smallest value to the largest
    cumulative = np.cumsum(weights[order]) / weights.sum()  # running share of the weight
    return values[order][np.searchsorted(cumulative, q)]  # first value at which the running share reaches q


def read_result(observed_hr):  # every reading of one observed MACE-4 hazard ratio with 1,200 events
    y = np.log(observed_hr)  # the observed ln(HR)
    z = -y / SE  # the standard Z
    rows = [("Standard", f"Z = {z:.2f}; two-sided p = {2 * stats.norm.sf(abs(z)):.4f}", np.nan, np.nan, observed_hr, np.exp(y - 1.96 * SE), np.exp(y + 1.96 * SE))]  # the standard reading: estimate and 95% confidence interval
    for name, (centre, sd) in NORMAL_PRIORS.items():  # the three Normal priors
        post_centre, post_sd = update(centre, sd, y, SE)  # posterior by the update rule of Section 2
        p_benefit = stats.norm.cdf((0.0 - post_centre) / post_sd)  # chance that ln(HR) is below 0: any benefit
        p_090 = stats.norm.cdf((np.log(0.90) - post_centre) / post_sd)  # chance that the HR is below 0.90
        rows.append(("Bayesian", name, p_benefit, p_090, np.exp(post_centre), np.exp(post_centre - 1.96 * post_sd), np.exp(post_centre + 1.96 * post_sd)))  # median and 95% credible interval
    for name, true_log_hr in WORLD_PRIORS.items():  # the two world-based priors
        weight = np.exp(-0.5 * ((y - true_log_hr) / SE) ** 2)  # how well each world's truth fits the observed value
        p_benefit = weight[true_log_hr < 0].sum() / weight.sum()  # weighted share of worlds with a benefit
        p_090 = weight[true_log_hr < np.log(0.90)].sum() / weight.sum()  # weighted share with an HR below 0.90
        q = [np.exp(weighted_quantile(true_log_hr, weight, s)) for s in (0.5, 0.025, 0.975)]  # weighted median and 95% interval
        rows.append(("Bayesian", name, p_benefit, p_090, q[0], q[1], q[2]))  # the row
    return pd.DataFrame(rows, columns=["approach", "reading", "P(HR < 1)", "P(HR < 0.90)", "HR", "low 95%", "high 95%"])  # one table per result


AT_BAR = read_result(np.exp(Y_BAR))  # a result exactly at the interim bar
AT_MEDIAN = read_result(VALUE["observed_hr4_if_stopped_pct"][1])  # the base case's median observed HR if the trial stops (step 11)
for title, table in [("Observed HR 0.862 (exactly at the bar)", AT_BAR), (f"Observed HR {VALUE['observed_hr4_if_stopped_pct'][1]:.3f} (the base case's median if stopped)", AT_MEDIAN)]:  # show both
    print(title)  # which result
    display(table.round(3))  # its readings
bar = AT_BAR.set_index("reading")  # look-up by reading
if CHECK:  # stop if a quoted number moves
    assert abs(bar.loc["Flat (the data alone)", "P(HR < 1)"] - 0.995) < 0.0005, "flat prior at the bar: 99.5%"  # equals 1 minus the one-sided p
    assert abs(bar.loc["Sceptical", "P(HR < 1)"] - 0.991) < 0.001 and abs(bar.loc["Sceptical", "HR"] - 0.882) < 0.001, "sceptic at the bar: 99.1% and 0.882"  # quoted below
    assert abs(bar.loc["The base case's worlds", "P(HR < 1)"] - 0.991) < 0.001 and abs(bar.loc["The base case's worlds", "HR"] - 0.830) < 0.002, "the base case at the bar: 99.1% and 0.830"  # quoted below
    assert abs(bar.loc["Measured-inputs scenario (approximated)", "HR"] - 0.906) < 0.002 and abs(bar.loc["Enthusiastic", "P(HR < 1)"] - 0.999) < 0.001, "alternative at the bar: 0.906; enthusiast 99.9%"  # quoted below
    assert abs(bar.loc["Measured-inputs scenario (approximated)", "P(HR < 0.90)"] - 0.41) < 0.01 and abs(bar.loc["The base case's worlds", "P(HR < 0.90)"] - 0.97) < 0.005, "HR below 0.90: 41% and 97%"  # quoted below

# %%
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True, sharex=True, gridspec_kw={"wspace": 0.06})  # two charts, one per result
ROW_STYLE = {"Z": (INK, INK, "s"), "Flat (the data alone)": (TEAL, TEAL, "o"), "Sceptical": (NOTE, NOTE, "o"), "Enthusiastic": (NOTE, NOTE, "o"),
             "The base case's worlds": (GOLD, GOLD, "o"), "Measured-inputs scenario (approximated)": (NOTE, "white", "o")}  # colour, fill and marker of each row
for ax, (title, table) in zip(axes, [("Observed HR 0.862\n(exactly at the bar)", AT_BAR), ("Observed HR 0.782\n(the base case's median if stopped)", AT_MEDIAN)]):  # one result per chart
    for yy, row in enumerate(table.itertuples()):  # one reading per row
        colour, fill, marker = ROW_STYLE["Z" if row.approach == "Standard" else row.reading]  # this row's style
        ax.hlines(yy, row[6], row[7], color=colour, lw=1.6, ls="--" if fill == "white" else "-")  # the 95% interval
        ax.plot(row.HR, yy, marker, color=colour, mfc=fill, mew=1.4, ms=6.5)  # the estimate or posterior median
    ax.axvline(1.0, color=INK, lw=0.8)  # no effect
    ax.set_xlim(0.68, 1.04)  # x range
    ax.grid(axis="y", visible=False)  # no horizontal gridlines
    ax.text(0.69, -0.95, title, fontsize=8, color=INK, va="center")  # which result
    ax.set_xlabel("MACE-4 hazard ratio\n(lower = more benefit)")  # x axis
labels = ["Standard: estimate, 95% CI"] + [f"Bayesian: {r}" for r in AT_BAR.reading[1:]]  # row names
axes[0].set_yticks(range(len(labels)))  # one tick per row
axes[0].set_yticklabels(labels)  # row names
axes[0].set_ylim(len(labels) - 0.5, -1.6)  # first row on top, with room for the result's name
axes[0].set_title("Every reading agrees that such a result shows a benefit; they disagree on its size", loc="left")  # takeaway
fig.savefig(FIG_DIR / "fig03_readings_of_a_result.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig03_readings_of_a_result.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 3.** Two possible interim results with 1,200 MACE-4 events, each read six ways. Black square: the standard
# estimate with its 95% confidence interval. Circles: Bayesian posterior medians with 95% credible intervals under a
# flat prior (teal), a sceptical and an enthusiastic prior (grey), the base case's worlds (gold) and the approximated measured
# alternative (open, dashed). Modelled; illustrations, not PREVAIL results. Source: Section 4; worlds from step 11.
#
# **What it shows.**
#
# - **Direction: they agree.** A result exactly at the bar has a two-sided p-value of 0.01. With a flat prior the
#   chance of any benefit is 99.5%; this is always 1 minus the one-sided p-value, so here the two approaches say the
#   same thing in different words. The other four priors give 99.1% to 99.9%. With more than a thousand events, no
#   reasonable prior disputes the direction of a result that crosses the bar.
# - **Size: they differ.** The standard estimate is the observed 0.862. The sceptic says 0.882. The base case's prior, which
#   expects about 0.80, pulls the estimate *down* to 0.83. The measured-inputs scenario's prior, which expects about
#   0.92, pulls it *up* to 0.906. For the price of a drug, or for the size of its market, a hazard ratio of 0.83
#   and one of 0.906 are different outcomes, and the data alone cannot choose between them.
# - **A benefit worth having.** The chance that the true hazard ratio is below 0.90 is the column to read for that. It
#   runs from 41% (measured-inputs scenario) to 97% (the base case) for the same observed result.
#
# **What Section 4 showed.** For a result that crosses PREVAIL's bar, standard and Bayesian readings agree that the
# drug works. They disagree on how well, by up to 0.08 on the hazard ratio, and the disagreement is the prior.

# %% [markdown]
# ## Section 5. After an early stop: how much is the reported effect too good?
#
# **The question.** If the trial stops at the interim, how far is the reported hazard ratio from the truth, and what
# corrects it?
#
# **Why it matters.** Step 13 showed that trials stop on lucky days. The announced hazard ratio is therefore too good
# on average. A review of 91 trials stopped early for benefit found that they overstated the effect, by a ratio of
# relative risks of 0.71 overall and 0.88 for trials with more than 500 events (Bassler et al., JAMA 2010).
#
# **What we do.** We take every world that stops, under the base case and under the approximated measured-inputs scenario. For
# each we compare three numbers with the world's true hazard ratio: the reported (observed) hazard ratio, the
# sceptic's shrunken estimate (Section 2), and the posterior median under the world's own prior.
#
# **The standard corrections.** Standard statistics has its own fixes (bias-adjusted and median-unbiased estimates;
# Whitehead 1986; Emerson and Fleming 1990). They correct for the stopping rule and need no prior. For a trial that
# stops at its first look, the common "stage-wise" version leaves the estimate unchanged, so we do not compute them
# here.
#
# **Toy example.** Shrinking an observed 0.78 with the sceptical prior: ln(0.78) × 1,200 / (1,200 + 217) = −0.210, an
# HR of 0.81.

# %%
print(f"Toy: exp(ln(0.78) x {D4I} / ({D4I} + {N0:.0f})) = {np.exp(np.log(0.78) * D4I / (D4I + N0)):.2f}")  # the toy line
SHRINK = D4I / (D4I + N0)  # share of the total weight that the data carry against the sceptical prior
obs_grid = np.linspace(np.log(0.60), np.log(0.87), 28)  # observed ln(HR) values at which we compute the world-based posterior median


def own_prior_median(true_log_hr, observed_log_hr):  # posterior median under a world-based prior, for many observed values
    medians = []  # one posterior median per grid value
    for y in obs_grid:  # each observed value on the grid
        weight = np.exp(-0.5 * ((y - true_log_hr) / SE) ** 2)  # fit of every world to this observed value
        medians.append(weighted_quantile(true_log_hr, weight, 0.5))  # weighted median of the worlds' true ln(HR)
    return np.interp(observed_log_hr, obs_grid, medians)  # read each trial's own value off that curve


base_case_stop = W["stop"]  # base-case worlds that stop (both tests cross; step 11)
base_case_obs = -W["z4i"] * SE  # observed ln(HR) in every base-case world
alt_noise4 = alt_rng.standard_normal(N)  # the approximated alternative's MACE-4 noise
alt_noise3 = RHO * alt_noise4 + np.sqrt(1 - RHO ** 2) * alt_rng.standard_normal(N)  # its MACE-3 noise, correlated 0.71
alt_z4 = -alt_log_hr * np.sqrt(D4I) / 2 + alt_noise4  # its interim MACE-4 Z
alt_z3 = -RATIO3 * alt_log_hr * np.sqrt(D3I) / 2 + alt_noise3  # its interim MACE-3 Z
alt_stop = (alt_z4 > C4) & (alt_z3 > C3)  # its worlds that stop
alt_obs = -alt_z4 * SE  # observed ln(HR) in every one of its worlds
rows = []  # one row per forecast
for name, stop_mask, obs, truth in [("Base case", base_case_stop, base_case_obs, W["l4_int"]), ("Measured-inputs scenario (approximated)", alt_stop, alt_obs, alt_log_hr)]:  # the two sets of worlds
    reported = obs[stop_mask]  # reported ln(HR) of the stopped trials
    true_value = truth[stop_mask]  # their true ln(HR)
    sceptic = SHRINK * reported  # the sceptic's shrunken estimate
    own = own_prior_median(truth, reported)  # posterior median under the forecast's own prior
    rows.append({"forecast": name, "share that stop (%)": 100 * stop_mask.mean(), "true HR": np.exp(np.median(true_value)), "reported HR": np.exp(np.median(reported)),
                 "sceptic's estimate": np.exp(np.median(sceptic)), "own-prior estimate": np.exp(np.median(own)),
                 "reported / true": np.exp(np.mean(reported - true_value)), "own-prior / true": np.exp(np.mean(own - true_value))})  # medians, and average ratios to the truth
EARLY = pd.DataFrame(rows).set_index("forecast")  # the table behind Figure 4
display(EARLY.round(3))  # show it
if CHECK:  # stop if a quoted number moves
    assert abs(EARLY.loc["Base case", "reported / true"] - 0.984) < 0.002 and abs(EARLY.loc["Measured-inputs scenario (approximated)", "reported / true"] - 0.923) < 0.004, EARLY["reported / true"]  # quoted below
    assert abs(EARLY["own-prior / true"] - 1).max() < 0.01, "a posterior under the right prior is right on average"  # quoted below
    assert abs(EARLY.loc["Measured-inputs scenario (approximated)", "reported HR"] - 0.832) < 0.003 and abs(EARLY.loc["Measured-inputs scenario (approximated)", "true HR"] - 0.896) < 0.003, EARLY  # quoted below
    assert abs(EARLY.loc["Base case", "true HR"] - 0.789) < 0.002 and abs(EARLY.loc["Base case", "sceptic's estimate"] - 0.812) < 0.002, EARLY  # quoted below

# %%
fig, ax = plt.subplots(figsize=(6.5, 2.6))  # one chart
MARKS = [("true HR", "D", INK, INK, "True HR (median of the stopped worlds)"), ("reported HR", "o", TEAL, TEAL, "Reported HR"),
         ("sceptic's estimate", "o", NOTE, NOTE, "Sceptic's estimate"), ("own-prior estimate", "o", GOLD, GOLD, "Estimate under the forecast's own prior")]  # column, marker, colour, fill, key text
for yy, name in enumerate(EARLY.index):  # one row per forecast
    ax.hlines(yy, EARLY.loc[name, "reported HR"], EARLY.loc[name, "true HR"], color=GREY, lw=3)  # the gap between reported and true
    for column, marker, colour, fill, label in MARKS:  # the four marks
        ax.plot(EARLY.loc[name, column], yy, marker, color=colour, mfc=fill, ms=8, mec="white", mew=1.0, zorder=4 if marker == "D" else 3, label=label if yy == 0 else None)  # one mark; the true value is drawn on top
    ax.text(EARLY.loc[name, "reported HR"] - 0.006, yy, f"{EARLY.loc[name, 'reported HR']:.3f}", ha="right", va="center", fontsize=8, color=INK)  # reported value
    ax.text(EARLY.loc[name, "true HR"] + 0.006, yy, f"{EARLY.loc[name, 'true HR']:.3f}", ha="left", va="center", fontsize=8, color=INK)  # true value
ax.set_yticks(range(len(EARLY)))  # one tick per forecast
ax.set_yticklabels([f"{name}\n({EARLY.loc[name, 'share that stop (%)']:.0f}% of worlds stop)" for name in EARLY.index])  # names with the share that stop
ax.set_ylim(len(EARLY) - 0.5, -0.5)  # first row on top
ax.set_xlim(0.74, 0.95)  # x range
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.legend(loc="upper center", bbox_to_anchor=(0.32, -0.3), ncol=2)  # which mark is which, under the axis
ax.set_xlabel("MACE-4 hazard ratio in the worlds that stop (lower = more benefit)")  # x axis
ax.set_title("After a stop the reported HR is close to the truth if the base case holds, and 0.06 too good if the scenario does")  # takeaway
fig.savefig(FIG_DIR / "fig04_early_stop_estimates.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig04_early_stop_estimates.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 4.** The worlds that stop at the interim, under the base case and under the approximated measured-inputs scenario.
# Black diamond: the median true hazard ratio of those worlds. Teal dot: the median reported (observed) hazard ratio.
# Grey dot: the sceptic's shrunken estimate. Gold dot: the posterior median under the forecast's own prior. Grey bar:
# the gap between reported and true. Modelled. Source: Section 5; worlds from step 11.
#
# **What it shows.** If the base case is right, most worlds stop, so stopping selects little: the reported hazard ratio is
# too good by about 1.6% on average (median 0.782 reported against 0.789 true). If the measured-inputs scenario is right,
# few worlds stop and those that do were lucky: the stopped trials report a median of 0.832 when their true median is
# 0.896, about 8% too good. Bassler and colleagues measured 12% (a ratio of 0.88) in large trials stopped early.
#
# A Bayesian estimate under the world's own prior is right on average in both cases; that is what a correct prior
# buys. The sceptic's estimate (0.856) goes part of the way in the scenario's worlds and over-corrects (0.812) in
# the base case's. So the correction is
# only as good as the prior, and the base case and the measured-inputs scenario disagree on the prior.
#
# **The practical reading.** If PREVAIL stops and reports, say, 0.78, do not carry 0.78 forward. Under the base case the
# truth is probably about 0.79; under the measured-inputs scenario, nearer 0.89 (Figure 3, right). Step 15's scoring table says which
# forecast the result favours.
#
# **What Section 5 showed.** An early stop overstates the effect a little if the drug is as good as the base case says, and a
# lot if it is as weak as the measured-inputs scenario says. Bayesian shrinkage corrects this when the prior is right;
# standard corrections exist and need no prior, but the common one changes nothing for a stop at the first look.

# %% [markdown]
# ## Section 6. Few trials: the evidence for k, read both ways
#
# **The question.** Five trials of drugs added to statins gave the measured-inputs scenario its k of 0.59. How sure can
# five trials make us, and could a new drug still have k = 1?
#
# **Why it matters.** k carries most of the gap between the base case and the scenario (step 14). With only five trials, the
# method used to pool them changes how wide the uncertainty is.
#
# **What we do.** Each trial gives a k and a 95% interval (step 07). The trials may differ truly, not only by chance;
# the size of that true difference is the **heterogeneity** τ (tau), the standard deviation of the true k across
# drugs. We pool the five trials three ways:
#
# 1. **DerSimonian-Laird (standard, classic).** Estimates τ from the scatter of the trials and then treats it as
#    known. With few trials its intervals are known to be too narrow.
# 2. **Hartung-Knapp (standard, corrected).** The same centre, with an interval scaled by the trials' actual scatter
#    and a wider multiplier (from the t distribution). It is usually wider than the classic one.
# 3. **Bayesian.** A flat prior on the mean k and a "weakly informative" prior on τ: a half-Normal curve with scale
#    0.5, which rules out only absurdly large differences between drugs (Röver et al., 2021). The uncertainty about τ
#    flows into every result.
#
# Then we ask the question that matters for obicetrapib: the range for the k of **a new drug** of the same kind. This
# **prediction interval** adds the true differences between drugs (τ) to the uncertainty of the mean.
#
# **Toy example: a weighted mean.** Two trials give k = 0.5 and 1.0 with the same precision. Their mean is 0.75. If
# the first were four times as precise, the mean would be (4 × 0.5 + 1 × 1.0) / 5 = 0.6.

# %%
print(f"Toy: (4 x 0.5 + 1 x 1.0) / 5 = {(4 * 0.5 + 1 * 1.0) / 5:.2f}")  # the toy line
TRIALS = pd.DataFrame([(name, v[0], v[1], v[2]) for name, v in VALUE["k_addon_trials"].items()], columns=["trial", "k", "low", "high"])  # each trial's k and 95% interval (step 07)
TRIALS["se"] = (TRIALS.high - TRIALS.low) / (2 * 1.96)  # standard error of each k, from the width of its interval
display(TRIALS.round(3))  # show the five trials
k_i = TRIALS.k.to_numpy()  # the five k values
v_i = TRIALS.se.to_numpy() ** 2  # their variances
n_trials = len(k_i)  # five

w_fixed = 1 / v_i  # weights if the trials did not differ truly
mean_fixed = np.sum(w_fixed * k_i) / np.sum(w_fixed)  # their weighted mean
Q = np.sum(w_fixed * (k_i - mean_fixed) ** 2)  # scatter of the trials around that mean
tau2_dl = max(0.0, (Q - (n_trials - 1)) / (np.sum(w_fixed) - np.sum(w_fixed ** 2) / np.sum(w_fixed)))  # DerSimonian-Laird estimate of tau squared
w_random = 1 / (v_i + tau2_dl)  # weights that allow for true differences
MEAN_DL = np.sum(w_random * k_i) / np.sum(w_random)  # random-effects mean
SE_DL = np.sqrt(1 / np.sum(w_random))  # its standard error, treating tau as known
CI_DL = (MEAN_DL - 1.96 * SE_DL, MEAN_DL + 1.96 * SE_DL)  # classic 95% interval
se_hk = np.sqrt(np.sum(w_random * (k_i - MEAN_DL) ** 2) / ((n_trials - 1) * np.sum(w_random)))  # Hartung-Knapp standard error
t_crit = stats.t.ppf(0.975, n_trials - 1)  # the t distribution with 4 degrees of freedom is wider than the Normal
CI_HK = (MEAN_DL - t_crit * se_hk, MEAN_DL + t_crit * se_hk)  # corrected 95% interval
t_pred = stats.t.ppf(0.975, n_trials - 2)  # t with 3 degrees of freedom for a prediction
PI_STD = (MEAN_DL - t_pred * np.sqrt(tau2_dl + SE_DL ** 2), MEAN_DL + t_pred * np.sqrt(tau2_dl + SE_DL ** 2))  # standard 95% prediction interval for a new drug

mu_grid = np.linspace(-1.0, 2.5, 351)  # candidate values of the mean k
tau_grid = np.linspace(0.0, 1.5, 301)  # candidate values of tau
MU, TAU = np.meshgrid(mu_grid, tau_grid, indexing="ij")  # every pair (mean, tau)
log_like = np.zeros_like(MU)  # log of the chance of the five results for each pair
for k_value, variance in zip(k_i, v_i):  # one trial at a time
    log_like += stats.norm.logpdf(k_value, MU, np.sqrt(variance + TAU ** 2))  # this trial's k is Normal around the mean with its own noise plus tau
log_post = log_like + stats.halfnorm.logpdf(TAU, scale=0.5)  # times the half-Normal(0.5) prior on tau; the prior on the mean is flat
post = np.exp(log_post - log_post.max())  # back from logs, scaled to avoid tiny numbers
post /= post.sum()  # make the grid sum to 1: a posterior chance for every pair
post_mu = post.sum(axis=1)  # posterior of the mean k alone
post_tau = post.sum(axis=0)  # posterior of tau alone
MEAN_BAYES = float(np.sum(mu_grid * post_mu))  # posterior mean of the mean k
CRI_BAYES = (mu_grid[np.searchsorted(np.cumsum(post_mu), 0.025)], mu_grid[np.searchsorted(np.cumsum(post_mu), 0.975)])  # its 95% credible interval
TAU_BAYES = float(tau_grid[np.searchsorted(np.cumsum(post_tau), 0.5)])  # posterior median of tau
new_cdf = np.array([np.sum(post * stats.norm.cdf(x, MU, np.maximum(TAU, 1e-9))) for x in mu_grid])  # chance that a new drug's k is below each grid value
PI_BAYES = (mu_grid[np.searchsorted(new_cdf, 0.025)], mu_grid[np.searchsorted(new_cdf, 0.975)])  # Bayesian 95% prediction interval for a new drug
P_NEW_AT_LEAST_1 = 1 - float(np.interp(1.0, mu_grid, new_cdf))  # chance that a new drug's k is 1.0 or more
P_NEW_ABOVE_08 = 1 - float(np.interp(0.8, mu_grid, new_cdf))  # chance that it is above 0.8
print(f"Classic (DerSimonian-Laird): mean k {MEAN_DL:.2f}, 95% CI {CI_DL[0]:.2f} to {CI_DL[1]:.2f}; tau {np.sqrt(tau2_dl):.2f}")  # classic
print(f"Corrected (Hartung-Knapp):   mean k {MEAN_DL:.2f}, 95% CI {CI_HK[0]:.2f} to {CI_HK[1]:.2f}; prediction interval for a new drug {PI_STD[0]:.2f} to {PI_STD[1]:.2f}")  # corrected
print(f"Bayesian:                    mean k {MEAN_BAYES:.2f}, 95% CrI {CRI_BAYES[0]:.2f} to {CRI_BAYES[1]:.2f}; tau {TAU_BAYES:.2f}; prediction interval {PI_BAYES[0]:.2f} to {PI_BAYES[1]:.2f}")  # Bayesian
print(f"Bayesian chance that a new drug's k is at least 1.0: {P_NEW_AT_LEAST_1:.1%}; above 0.8: {P_NEW_ABOVE_08:.1%}")  # the question for obicetrapib
if CHECK:  # stop if a quoted number moves
    assert abs(MEAN_DL - 0.61) < 0.03, MEAN_DL  # close to v03's 0.59, which used a slightly different estimate of tau
    assert tau2_dl == 0.0 and abs(CI_DL[0] - 0.45) < 0.005 and abs(CI_DL[1] - 0.73) < 0.005 and abs(CI_HK[0] - 0.45) < 0.01 and abs(CI_HK[1] - 0.73) < 0.01, (tau2_dl, CI_DL, CI_HK)  # quoted below
    assert abs(CRI_BAYES[0] - 0.40) < 0.015 and abs(CRI_BAYES[1] - 0.85) < 0.015 and abs(TAU_BAYES - 0.09) < 0.01, (CRI_BAYES, TAU_BAYES)  # quoted below
    assert abs(PI_BAYES[0] - 0.21) < 0.02 and abs(PI_BAYES[1] - 1.06) < 0.02 and abs(PI_STD[1] - 0.82) < 0.01, (PI_BAYES, PI_STD)  # quoted below
    assert abs(P_NEW_AT_LEAST_1 - 0.034) < 0.004 and abs(P_NEW_ABOVE_08 - 0.109) < 0.006, (P_NEW_AT_LEAST_1, P_NEW_ABOVE_08)  # quoted below

# %%
ROWS = [("Mean k, classic (DerSimonian-Laird) 95% CI", MEAN_DL, CI_DL, INK, INK), ("Mean k, corrected (Hartung-Knapp) 95% CI", MEAN_DL, CI_HK, INK, INK),
        ("Mean k, Bayesian 95% credible interval", MEAN_BAYES, CRI_BAYES, INK, INK), ("A new drug's k, standard 95% prediction interval", MEAN_DL, PI_STD, INK, "white"),
        ("A new drug's k, Bayesian 95% prediction interval", MEAN_BAYES, PI_BAYES, INK, "white")]  # label, centre, interval, colour, fill
fig, ax = plt.subplots(figsize=(6.5, 2.9))  # one chart
for yy, (label, centre, interval, colour, fill) in enumerate(ROWS):  # one row per interval
    ax.hlines(yy, interval[0], interval[1], color=colour, lw=1.8, ls="--" if fill == "white" else "-")  # the interval
    ax.plot(centre, yy, "o", color=colour, mfc=fill, mew=1.4, ms=7)  # its centre
    ax.text(1.2, yy, f"{interval[0]:.2f} to {interval[1]:.2f}", va="center", fontsize=8, color=INK)  # its ends, in a column right of the base case's line
ax.axvline(VALUE["k"][0], color=GOLD, lw=2.0)  # the base case's k
ax.text(VALUE["k"][0] + 0.02, -0.75, "Base case: k = 1.0", fontsize=8, color=INK)  # label
ax.axhline(2.5, color=NOTE, lw=0.8)  # rule between "the average" and "a new drug"
ax.set_yticks(range(len(ROWS)))  # one tick per row
ax.set_yticklabels([r[0] for r in ROWS])  # row names
ax.set_ylim(len(ROWS) - 0.5, -1.1)  # first row on top, room for the label
ax.set_xlim(-0.2, 1.9)  # x range
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.set_xlabel("k: share of the statin-trial benefit delivered per mmol/L")  # x axis
ax.set_title("Five trials put the average k near 0.6; for a new drug, 1.0 lies at the edge of what they allow")  # takeaway
fig.savefig(FIG_DIR / "fig05_k_few_trials.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig05_k_few_trials.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 5.** The k of five add-on trials (IMPROVE-IT, FOURIER, ODYSSEY OUTCOMES, CLEAR Outcomes, VESALIUS-CV),
# pooled three ways. Top three rows: the average k with its 95% interval. Bottom two rows (open markers, dashed): the
# 95% prediction interval for the k of a new drug of the same kind. Gold line: case
# A's k of 1.0. Modelled from observed hazard ratios. Source: Section 6; trial k values from step 07.
#
# **What it shows.** All three methods put the *average* k near 0.6. The classic method estimates τ = 0: the five
# trials scatter no more than their own noise explains. It then treats "these drugs do not truly differ" as a fact,
# and gives 0.45 to 0.73. The Hartung-Knapp correction gives the same interval here, because its wider multiplier is
# cancelled by the small scatter. The Bayesian reading does not accept τ = 0 as known: five trials cannot rule out
# real differences between drugs (posterior median τ 0.09). So its interval for the average is wider (0.40 to 0.85).
#
# Obicetrapib is not the average drug; it is one new drug. The standard prediction interval for a new drug is 0.36 to
# 0.82 and excludes 1.0. The Bayesian one is 0.21 to 1.06 and just includes it. On the Bayesian reading the chance
# that a new add-on drug has a k of 1.0 or more is 3.4%, about 1 in 30; the chance of a k above 0.8 is 11%.
#
# **What this means for the base case.** The measured-inputs scenario uses 0.59 ± 0.20, in line with this evidence.
# The base case's k = 1.0 sits at the upper edge of what the five trials predict for a new drug. The Bayesian reading makes
# that statement a chance (about 1 in 30); the standard reading gives an interval that excludes 1.0. Neither can say
# whether a CETP inhibitor belongs with these five drugs at all, which is the argument of step 07.
#
# **What Section 6 showed.** With five trials the method matters: the classic interval is too narrow. Both corrected
# methods agree on an average k near 0.6. Only the prediction for a new drug answers the question about obicetrapib,
# and it puts the base case's k = 1.0 at about 1 chance in 30 if obicetrapib behaves like the five add-on drugs.

# %% [markdown]
# ## Section 7. What the standard approach guarantees
#
# **The question.** If obicetrapib did nothing, how often would PREVAIL's rules declare a win?
#
# **Why it matters.** This is the one promise that standard statistics makes and Bayesian statistics does not make by
# itself: a bound on false wins that holds whatever anyone believed beforehand. Regulators ask for it.
#
# **What we do.** We simulate 200,000 worlds in which the drug does nothing, with the bars and the correlation of
# step 10, and count the wins.

# %%
null_rng = np.random.default_rng(SEED + 17)  # generator for the no-effect worlds
z4_int = null_rng.standard_normal(N)  # interim MACE-4 Z: pure noise
z3_int = RHO * z4_int + np.sqrt(1 - RHO ** 2) * null_rng.standard_normal(N)  # interim MACE-3 Z: noise, correlated 0.71
z4_added = null_rng.standard_normal(N)  # Z of the MACE-4 events added between the interim and the final
z4_final = (np.sqrt(D4I) * z4_int + np.sqrt(D4F - D4I) * z4_added) / np.sqrt(D4F)  # final MACE-4 Z: the two parts combined by their events
null_stop = (z4_int > C4) & (z3_int > C3)  # a false stop: both interim tests cross by luck
null_win = null_stop | (z4_final > CF)  # a false win: a false stop, or a final result above the final bar
null_mace4_either = (z4_int > C4) | (z4_final > CF)  # MACE-4 above its bar at either look (the quantity the final bar was set for)
FALSE_STOP, FALSE_WIN, FALSE_MACE4 = null_stop.mean(), null_win.mean(), null_mace4_either.mean()  # the three shares
print(f"If the drug does nothing: false stop at the interim {FALSE_STOP:.2%}; false win by the full analysis {FALSE_WIN:.2%}; MACE-4 over its bar at either look {FALSE_MACE4:.2%}")  # the guarantee
if CHECK:  # stop if the guarantee fails
    assert FALSE_STOP < 0.005 and abs(FALSE_MACE4 - 0.025) < 0.002 and FALSE_WIN <= FALSE_MACE4 + 1e-9, (FALSE_STOP, FALSE_WIN, FALSE_MACE4)  # at most 2.5% in the direction of benefit

# %% [markdown]
# **What it shows.** If the drug did nothing, the interim would stop the trial by luck in about 0.2% of worlds, and
# the trial would end with a win in about 2.4%. That is the design working as intended: at most a 2.5% chance of a
# false win in the direction of benefit, at two looks together. No prior enters this number.
#
# **What Section 7 showed.** The bars keep the chance of a false win below 2.5% if the drug does nothing. This
# guarantee does not depend on any belief about the drug, which is why regulators rely on it.

# %% [markdown]
# ## Section 8. Is one approach better?
#
# **The question.** Which should you use?
#
# **The answer.** Neither is better in general. They answer different questions, and for PREVAIL you need both. The
# table says which to use for what, with what this step found.
#
# | Question | Standard answer | Bayesian answer | Use |
# |---|---|---|---|
# | Will the trial count as a win for regulators? | Yes if Z is above the pre-set bar; false-win chance 2.5% whatever the prior (Section 7) | Not what regulators ask for in a drug trial today | **Standard.** PREVAIL's verdict will be its pre-specified test. |
# | What is the chance that the trial succeeds? | Only "84% if the true HR is 0.80, 10% if it is 0.92" (Section 3) | One number, given a prior: 68.9% (the base case), 11.9% (measured-inputs scenario) | **Bayesian.** The forecast is one. Argue about the prior. |
# | The trial crossed its bar. Does the drug work? | p = 0.01: luck alone rarely does this | 99.1% to 99.9% chance of a benefit, across five priors (Section 4) | **Either.** With 1,200 events they agree. |
# | How large is the effect, after a stop? | The observed HR; too good on average by 1.6% to 8% (Section 5) | Shrunk toward the prior; right on average if the prior is right | **Bayesian, with two priors shown.** Report the range. |
# | What do five earlier trials say about k? | Average 0.6 (0.45 to 0.73); assumes the drugs do not truly differ | The same average, plus a chance for a new drug: about 1 in 30 that k is at least 1.0 | **Bayesian or corrected standard.** Not the classic interval. |
#
# **The main weakness of each.** The standard approach is easy to misread: a p-value is not the chance that the drug
# does nothing (Section 1), and power is not the chance of success (Section 3). The Bayesian approach is only as good
# as its prior: before the data, the base case and the measured-inputs scenario differ by 57 points because of their priors, and
# no formula can settle that. After 1,200 events the prior matters much less for "does it work?" and still matters for
# "how well?".
#
# **Where regulators stand** (from a literature search of 9 December 2026; not re-checked against the documents
# here). The FDA issued a draft guidance on Bayesian methods in drug and biologic trials in January 2026; it was still
# a draft in the autumn of 2026. The EMA plans a reflection paper for 2027-2028. Both still expect control of the
# false-win chance for a confirmatory trial. So Bayesian readings of PREVAIL are aids to interpretation, not its
# verdict.
#
# **What Section 8 showed.** Use the standard test for the verdict and the Bayesian reading for the chance of success
# and for the size of the effect. For PREVAIL the two agree on direction once the bar is crossed and differ on size;
# the difference is the prior.

# %% [markdown]
# ### Check yourself
#
# 1. A trial reports a two-sided p-value of 0.01 in favour of the drug. What is the chance of a benefit under a flat
#    prior?
#
# <details><summary>Answer</summary>
#
# 99.5%: one minus the one-sided p-value (0.005). Under a flat prior the Bayesian and the standard reading are the
# same number seen from two sides.
#
# </details>
#
# 2. The sceptical prior is "worth 217 events". What does that mean?
#
# <details><summary>Answer</summary>
#
# It weighs as much in the update as a trial with 217 events that showed no effect. Against PREVAIL's 1,200 interim
# events it carries 217 / (1,200 + 217) = 15% of the weight.
#
# </details>
#
# 3. Why is the assurance lower than the power at the hoped-for effect, even for an enthusiast?
#
# <details><summary>Answer</summary>
#
# Because the prior also holds worlds with a smaller effect, where the trial often fails. Worlds with a larger effect
# cannot make up for them: the power there is already close to 100%.
#
# </details>
#
# 4. The trial stops and reports a hazard ratio of 0.78. Which forecast's worlds make that report most misleading?
#
# <details><summary>Answer</summary>
#
# The measured-inputs scenario's. There, few worlds stop, and those that do were lucky: their reports are about 8% too
# good on average. Under the base case the report is about 1.6% too good.
#
# </details>
#
# ### Try one change
#
# The sceptical prior used a hoped-for hazard ratio of 0.80. **Predict:** if a sceptic thought that even 0.90 was a
# lot to hope for, would the prior be worth more or fewer events, and would it shrink a result at the bar more or
# less? The next cell computes it.

# %%
for hoped in (0.80, 0.90):  # two hoped-for hazard ratios
    sd_try = abs(np.log(hoped)) / 1.645  # prior SD: 5% of the prior beyond the hoped-for effect
    centre_try, sd_post_try = update(0.0, sd_try, Y_BAR, SE)  # the sceptic's posterior for a result at the bar
    p_try = stats.norm.cdf(-centre_try / sd_post_try)  # chance of any benefit
    print(f"Hoped-for HR {hoped:.2f}: prior worth {4 / sd_try ** 2:.0f} events; posterior HR {np.exp(centre_try):.3f}; chance of a benefit {p_try:.1%}")  # the stricter sceptic
if CHECK:  # stop if a number quoted in the answer moves
    assert abs(4 / (abs(np.log(0.90)) / 1.645) ** 2 - 975) < 1 and abs(p_try - 0.972) < 0.001 and abs(np.exp(centre_try) - 0.921) < 0.001, "975 events, 97.2%, 0.921"  # quoted in the answer

# %% [markdown]
# **Answer.** More events and more shrinkage: a tighter prior around "no effect" is a stronger opinion. This
# sceptic's prior is worth 975 events, almost as much as the interim itself, and shrinks a result at the bar to 0.92.
# Even so, the chance of a benefit is still 97%.

# %% [markdown]
# ### What step 16 passes on

# %%
bar_rows = AT_BAR.set_index("reading")  # the readings of a result at the bar
rows = pd.DataFrame([
    ("sceptical_prior", {"hoped_hr": HOPED_HR, "sd_log_hr": round(float(S0), 4), "worth_events": round(float(N0), 1)}, "Normal prior on ln(HR), centre 0", "assumed (convention of Spiegelhalter, Freedman and Parmar 1994)", "Step 16", "same"),
    ("chance_of_stop_by_answer", {a: round(float(v), 4) for a, v in zip(ASSURANCE.answer, ASSURANCE["chance of a stop"])}, "probability", "modelled", "Step 16", "see the rows"),
    ("p_benefit_at_bar_by_prior", {r: round(float(bar_rows.loc[r, "P(HR < 1)"]), 4) for r in bar_rows.index[1:]}, "chance of HR < 1 after an observed HR at the interim bar", "modelled", "Step 16", "see the rows"),
    ("posterior_hr_at_bar_by_prior", {r: round(float(bar_rows.loc[r, "HR"]), 4) for r in bar_rows.index[1:]}, "posterior median HR after an observed HR at the interim bar", "modelled", "Step 16", "see the rows"),
    ("early_stop_reported_over_true", {name: round(float(EARLY.loc[name, "reported / true"]), 4) for name in EARLY.index}, "average reported HR / true HR in worlds that stop", "modelled", "Step 16", "see the rows"),
    ("k_pooled_three_ways", {"classic": [round(float(MEAN_DL), 3), round(float(CI_DL[0]), 3), round(float(CI_DL[1]), 3)], "hartung_knapp": [round(float(MEAN_DL), 3), round(float(CI_HK[0]), 3), round(float(CI_HK[1]), 3)],
                             "bayesian": [round(float(MEAN_BAYES), 3), round(float(CRI_BAYES[0]), 3), round(float(CRI_BAYES[1]), 3)]}, "mean k and 95% interval of five add-on trials", "modelled from observed hazard ratios", "Step 16", "0.59 (SE 0.07)"),
    ("k_new_drug_bayes", {"prediction_interval": [round(float(PI_BAYES[0]), 3), round(float(PI_BAYES[1]), 3)], "p_at_least_1": round(P_NEW_AT_LEAST_1, 4)}, "k of a new add-on drug", "modelled", "Step 16", "not computed"),
    ("false_win_if_no_effect", {"stop": round(float(FALSE_STOP), 5), "win_by_full": round(float(FALSE_WIN), 5)}, "probability if the drug does nothing", "modelled (check of the bars)", "Step 16", "same bars"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # this step's ledger rows
rows.insert(0, "step", THIS_STEP)  # which step wrote them
rows["value"] = rows["value"].map(json.dumps)  # values as text
rows["alternative"] = rows["alternative"].map(json.dumps)  # alternatives as text
ledger_file = Path("outputs/inputs_ledger.csv")  # the ledger file
old = pd.read_csv(ledger_file, dtype=str)  # the ledger so far
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's old rows
ledger.to_csv(ledger_file, index=False)  # write the ledger back
display(rows)  # show the new rows

# %% [markdown]
# ### Sources for this step
#
# From a literature search of 9 December 2026. The citations were taken from that search and were not re-checked
# against the papers here.
#
# - Spiegelhalter DJ, Freedman LS, Parmar MKB. Bayesian approaches to randomized trials. J R Stat Soc A
#   1994;157:357-416. doi:10.2307/2983527. (Sceptical and enthusiastic priors.)
# - Spiegelhalter DJ. Incorporating Bayesian ideas into health-care evaluation. Stat Sci 2004;19:156-174.
#   doi:10.1214/088342304000000080. (The update rule in "events"; the 5% convention.)
# - O'Hagan A, Stevens JW, Campbell MJ. Assurance in clinical trial design. Pharm Stat 2005;4:187-201.
#   doi:10.1002/pst.175. (Assurance against power.)
# - Bassler D et al. Stopping randomized trials early for benefit and estimation of treatment effects. JAMA
#   2010;303:1180-1187. doi:10.1001/jama.2010.310. (Overstatement after early stops: 0.71; 0.88 above 500 events.)
# - Whitehead J. Biometrika 1986;73:573-581; Emerson SS, Fleming TR. Biometrika 1990;77:875-892. (Standard estimates
#   after a sequential test.)
# - IntHout J, Ioannidis JPA, Borm GF. BMC Med Res Methodol 2014;14:25. doi:10.1186/1471-2288-14-25. (Hartung-Knapp
#   against DerSimonian-Laird.)
# - Röver C et al. On weakly informative prior distributions for the heterogeneity parameter in Bayesian
#   random-effects meta-analysis. Res Synth Methods 2021;12:448-474. doi:10.1002/jrsm.1475. (Half-Normal(0.5).)
# - Schoenfeld D. Biometrika 1981;68:316-319; Tsiatis AA. Biometrika 1981;68:311-315. (The variance of the log-rank
#   score, about D / 4.)
# - US FDA. Use of Bayesian Methodology in Clinical Trials of Drug and Biological Products. Draft guidance, January
#   2026. EMA. Concept paper on a reflection paper on Bayesian methods in clinical development, January 2026.

# %% [markdown]
# **What Step 16 showed.** Standard and Bayesian statistics answer different questions. For PREVAIL they agree that a
# result above the bar shows a benefit (99.1% to 99.9% across five priors). They differ before the readout (84%
# power at HR 0.80 against a 69% or 12% chance of success) and on the size of the effect after it (a hazard ratio of
# 0.83 or 0.906 for the same observed 0.862). In both cases the difference is the prior, which is what
# steps 01-10 argue about. Use the standard test for the verdict and the Bayesian reading for the forecast and the
# effect size.
