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
# # Session 4: Hazard ratio, precision and power
#
# **PREVAIL teaching course, session 4 of 8 (2 hours).** Course version 1.1, 10 December 2026. The numbers come from the
# forecast of version v08 (frozen on 8 December 2026).
#
# **What you will be able to do after this session**
#
# 1. Say what a hazard ratio (HR) is, and why we work with its logarithm.
# 2. Estimate an HR from the same risk sets as the log-rank test, two ways: a quick formula (Peto) and the Cox model
#    that trial papers use.
# 3. Put a 95% interval on an HR, and see that its width depends on the number of **events**, not patients.
# 4. Turn a true HR and an event count into an expected Z, and Z into **power**.
# 5. Work out how many events give 80% power, and the observed HR a trial needs to cross a bar.
#
# **Timetable**
#
# | Time | Part |
# |---|---|
# | 0:00-0:05 | Recap of Session 3 |
# | 0:05-0:20 | Part 1. What a hazard ratio is |
# | 0:20-0:45 | Part 2. Estimating the HR from the risk sets |
# | 0:45-1:05 | Part 3. Precision and the 95% interval |
# | 1:05-1:15 | Break |
# | 1:15-1:40 | Part 4. From a true HR to power |
# | 1:40-2:00 | Part 5. Events needed for 80% power, and wrap-up |
#
# **Recap of Session 3.** At each event: p = share of obicetrapib patients at risk; E − O adds to the score U
# (events); p(1 − p) adds to the variance V (events²). Z = U / √V. If the drug does nothing, Z follows the standard
# Normal curve. With 1,200 events V ≈ 300 events².

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read the values that the forecast saved
import numpy as np  # arithmetic on whole lists of numbers at once
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the course font
from scipy import stats, optimize  # the Normal curve; finding the best value of a function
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


D4I, D4F = VALUE["d4_interim"], VALUE["d4_final"]  # 1,200 and 1,530 MACE-4 events
BAR_I, BAR_F = VALUE["z4_interim_bar"], VALUE["z_final_bar"]  # interim bar 2.576; final bar 1.971 (Session 5 explains them)
print(f"Setup done. Sliders available: {HAVE_WIDGETS}. Interim: {D4I:,} events, bar {BAR_I:.3f}; final: {D4F:,} events, bar {BAR_F:.3f}")  # confirm

# %% [markdown]
# ## Part 1. What a hazard ratio is (15 minutes)
#
# **The question.** Placebo patients have 4.5 first events per 100 patient-years. Obicetrapib patients have 3.6. How
# do we say how much better obicetrapib is, in one number?
#
# **By hand.** The **hazard ratio** is the ratio of the two event rates: 3.6 / 4.5 = **0.80**. "Obicetrapib patients
# have events at 80% of the placebo rate", or "20% fewer events per year at risk": the **relative risk reduction** is
# 1 − 0.80 = 20%. HR = 1 means no effect; below 1, benefit; above 1, harm.
#
# **Why the logarithm?** On the HR scale, "halved" (0.5) and "doubled" (2.0) are at different distances from 1. On the
# log scale they are the same distance: ln(0.5) = −0.693 and ln(2) = +0.693. Estimates of ln(HR) also have a spread
# that is the same on both sides, which makes the arithmetic simple. `np.log` is the natural logarithm and `np.exp`
# undoes it.

# %%
print(f"HR = 3.6 / 4.5 = {3.6 / 4.5:.2f}; relative risk reduction {100 * (1 - 3.6 / 4.5):.0f}%")  # 0.80 and 20%
for hr in [0.5, 0.8, 1.0, 1.25, 2.0]:  # some hazard ratios
    print(f"HR {hr:<4}: ln(HR) = {np.log(hr):+.3f}; exp(ln(HR)) gives back {np.exp(np.log(hr)):.2f}")  # log and back
if CHECK:  # course author's check
    assert abs(np.log(0.8) + 0.223) < 0.0005 and abs(np.log(1.25) - 0.223) < 0.0005  # quoted in the text

# %% [markdown]
# **What Part 1 showed.** The HR is a ratio of event rates. We work with ln(HR), where benefit and harm are symmetric
# around 0.

# %% [markdown]
# ## Part 2. Estimating the HR from the risk sets (25 minutes)
#
# **The question.** We never see the rates directly. How do we estimate the HR from patient records?
#
# **The link to Session 3.** Suppose the true HR is h. At an event with n₁ obicetrapib and n₀ placebo patients at
# risk, obicetrapib patients have events h times as often, so the chance that the event falls on obicetrapib is
#
# P(obicetrapib) = n₁h / (n₁h + n₀).
#
# With h = 1 this is Session 3's p = n₁ / n. With h = 0.8 and n₁ = n₀, it is 0.8 / 1.8 = 0.444.
#
# **Two ways to estimate h.**
#
# 1. **The Cox model** (what trial papers report): try every h, and multiply the chances of what actually happened at
#    each event. The h that makes the observed events most likely is the estimate. This is called the **maximum
#    likelihood** estimate. We add logarithms instead of multiplying, which is the same thing and easier.
# 2. **Peto's quick formula:** ln(HR) ≈ −U / V, with U and V from the log-rank test. It is very close to the Cox
#    estimate when the HR is not far from 1.
#
# **Four patients, by hand.** Both events are on placebo. Event 1: n₁ = 2, n₀ = 2, so P(placebo) = 2 / (2h + 2).
# Event 3: n₁ = 1, n₀ = 1, so P(placebo) = 1 / (h + 1). Both get larger as h gets smaller, so the "best" h is 0: no
# events at all on obicetrapib. Peto gives ln(HR) = −1 / 0.5 = −2, HR = e^(−2) = 0.135. Four patients cannot give a
# sensible HR.

# %%
def at_risk_counts(time, event, arm):  # n1 and n0 at each event, and whether the event was on obicetrapib
    order = np.lexsort((1 - event, time))  # sort by time; events before censorings at equal times
    e, a = event[order], arm[order]  # flags and arms in time order
    n1 = np.cumsum(a[::-1])[::-1]  # obicetrapib patients still at risk at each position
    n0 = np.cumsum((1 - a)[::-1])[::-1]  # placebo patients still at risk at each position
    keep = e == 1  # positions with an event
    return n1[keep], n0[keep], a[keep]  # one value per event


def cox_log_likelihood(log_hr, n1, n0, on_drug):  # log of the chance of the observed events, for one value of ln(HR)
    h = np.exp(log_hr)  # the HR being tried
    p_drug = n1 * h / (n1 * h + n0)  # chance each event falls on obicetrapib
    return np.sum(np.where(on_drug == 1, np.log(p_drug), np.log(1 - p_drug)))  # add the logs of the chances of what happened


def estimate_hr(time, event, arm):  # Cox and Peto estimates of the HR, and the log-rank pieces
    n1, n0, on_drug = at_risk_counts(time, event, arm)  # the risk sets at each event
    p = n1 / (n1 + n0)  # Session 3's p at each event
    U, V = np.sum(p - on_drug), np.sum(p * (1 - p))  # log-rank score and variance
    best = optimize.minimize_scalar(lambda b: -cox_log_likelihood(b, n1, n0, on_drug), bounds=(-5, 5), method="bounded")  # the ln(HR) that makes the events most likely
    return {"events": int(len(on_drug)), "U": U, "V": V, "Cox HR": np.exp(best.x), "Peto HR": np.exp(-U / V)}  # the results


four = estimate_hr(np.array([1., 2., 3., 4.]), np.array([1, 0, 1, 0]), np.array([0, 1, 0, 1]))  # patients A to D (arm 1 = obicetrapib)
print({k: round(float(v), 3) for k, v in four.items()})  # Cox HR goes to the lower limit; Peto gives 0.135
if CHECK:  # course author's check
    assert abs(four["Peto HR"] - np.exp(-2)) < 1e-9 and four["Cox HR"] < 0.01  # quoted above

# %% [markdown]
# **A real-sized example.** One invented trial of 6,000 patients with a true HR of 0.80. We draw the log-likelihood
# curve: its peak is the Cox estimate.

# %%
def simulate_trial(n_patients, true_hr, rng):  # an invented trial: time, event and arm for each patient
    arm = np.tile([1, 0], n_patients // 2)  # half obicetrapib (1), half placebo (0)
    hazard = 0.045 * np.where(arm == 1, true_hr, 1.0)  # 4.5 events per 100 patient-years on placebo; times the HR on obicetrapib
    t_event = rng.exponential(1 / hazard)  # time to an event
    t_cut = rng.uniform(2.5, 4.6, n_patients)  # follow-up at the analysis date
    return np.minimum(t_event, t_cut), (t_event <= t_cut).astype(int), arm  # what we observe


one = simulate_trial(6000, 0.80, np.random.default_rng(VALUE["toy_seed"]))  # one invented trial
res = estimate_hr(*one)  # its estimates
print(f"{res['events']} events; Cox HR {res['Cox HR']:.3f}; Peto HR {res['Peto HR']:.3f}; log-rank Z {res['U'] / np.sqrt(res['V']):.2f}")  # close to each other
n1, n0, on_drug = at_risk_counts(*one)  # risk sets of this trial
grid = np.linspace(np.log(0.6), np.log(1.05), 200)  # values of ln(HR) to try
ll = np.array([cox_log_likelihood(b, n1, n0, on_drug) for b in grid])  # log-likelihood at each
fig, ax = plt.subplots(figsize=(6.5, 3.0))  # one chart
ax.plot(np.exp(grid), ll - ll.max(), color=TEAL, lw=1.8)  # the curve, with its top at 0
ax.axvline(res["Cox HR"], color=TEAL, ls="--", lw=1.0)  # the Cox estimate
ax.axvline(0.80, color=INK, ls=":", lw=1.0)  # the true HR
ax.set_ylim(-12, 0.5)  # y range
ax.set_xlabel("HR tried")  # x axis
ax.set_ylabel("Log-likelihood (top = 0)")  # y axis
ax.set_title(f"The Cox estimate is the top of the curve: {res['Cox HR']:.3f} (true HR 0.80)")  # takeaway
plt.show()  # draw it
if CHECK:  # course author's check
    assert abs(res["Cox HR"] - res["Peto HR"]) < 0.01 and abs(np.log(res["Cox HR"]) - np.log(0.8)) < 3 * 2 / np.sqrt(res["events"])  # close to each other and to the truth

# %% [markdown]
# **What it shows.** The Cox and Peto estimates differ by less than 0.01. The estimate is near, but not at, the true
# 0.80: one trial is one draw. How far can it be? That is Part 3.
#
# **What Part 2 showed.** The HR is estimated from the same risk sets as the log-rank test. The Cox model finds the HR
# that makes the observed events most likely; Peto's −U/V is a quick approximation.

# %% [markdown]
# ## Part 3. Precision and the 95% interval (20 minutes)
#
# **The question.** If PREVAIL observes an HR of 0.80 with 1,200 events, how sure is that number?
#
# **The rule.** The spread (standard error, SE) of an estimated ln(HR) is 1 / √V. With equal arms, V ≈ D / 4, where D
# is the number of events. So **SE ≈ 2 / √D**. Only events count: 1,200 events give the same precision whether they
# come from 9,541 patients or 50,000.
#
# **By hand.** D = 1,200: SE = 2 / 34.64 = 0.0577. A **95% interval** is ln(HR) ± 1.96 × SE:
# ln(0.80) ± 0.113 = −0.336 to −0.110, so the HR is 0.714 to 0.896.
#
# **Predict first.** We simulate 1,000 trials with a true HR of 0.80. What share of their 95% intervals will contain
# 0.80?

# %%
sim_rng = np.random.default_rng(VALUE["toy_seed"] + 4)  # a generator for this part
rows = []  # one row per simulated trial
for _ in range(1000):  # 1,000 trials (fast teaching run)
    res_i = estimate_hr(*simulate_trial(2000, 0.80, sim_rng))  # a smaller trial, to run fast
    se = 1 / np.sqrt(res_i["V"])  # standard error of its ln(HR)
    low, high = np.exp(np.log(res_i["Cox HR"]) + np.array([-1.96, 1.96]) * se)  # its 95% interval
    rows.append({"events": res_i["events"], "Cox HR": res_i["Cox HR"], "SE": se, "low": low, "high": high, "covers 0.80": low <= 0.8 <= high})  # one row
SIM = pd.DataFrame(rows)  # all trials
display(SIM.head(6).round(3))  # look at six single trials before summarizing
print(f"Mean events per trial {SIM.events.mean():.0f}; spread of ln(Cox HR) across trials {np.log(SIM['Cox HR']).std():.4f}; 2/√D = {2 / np.sqrt(SIM.events.mean()):.4f}")  # the rule
print(f"Share of 95% intervals that contain the true 0.80: {SIM['covers 0.80'].mean():.3f}")  # about 0.95
se_1200 = 2 / np.sqrt(D4I)  # PREVAIL's interim
ci_1200 = np.exp(np.log(0.8) + np.array([-1.96, 1.96]) * se_1200)  # interval around an observed 0.80
print(f"PREVAIL interim, observed HR 0.80: SE = {se_1200:.4f}; 95% interval {ci_1200[0]:.3f} to {ci_1200[1]:.3f}")  # 0.714 to 0.896
if CHECK:  # course author's check
    assert abs(SIM["covers 0.80"].mean() - 0.95) < 0.02 and abs(np.log(SIM["Cox HR"]).std() / (2 / np.sqrt(SIM.events.mean())) - 1) < 0.08  # theory holds
    assert abs(np.exp(np.log(0.8) + 1.96 * 2 / np.sqrt(300)) - 1.003) < 0.0005 and abs(stats.norm.cdf(-np.log(0.85) * np.sqrt(D4F) / 2 - BAR_F) - 0.886) < 0.0005  # the two exercise answers
    assert abs(se_1200 - 0.0577) < 0.0001 and abs(ci_1200[0] - 0.714) < 0.0005 and abs(ci_1200[1] - 0.896) < 0.0005  # quoted above

# %%
def show_interval(observed_hr=0.80, events=1200):  # chart: the 95% interval for an observed HR and an event count
    se = 2 / np.sqrt(events)  # standard error of ln(HR)
    low, high = np.exp(np.log(observed_hr) + np.array([-1.96, 1.96]) * se)  # the interval
    fig, ax = plt.subplots(figsize=(6.5, 1.8))  # a short chart
    ax.hlines(0, low, high, color=TEAL, lw=3)  # the interval
    ax.plot(observed_hr, 0, "o", color=TEAL, ms=9, mec="white")  # the estimate
    ax.axvline(1.0, color=INK, ls="--", lw=0.9)  # no effect
    ax.set_xlim(0.55, 1.35)  # x range
    ax.set_yticks([])  # no y axis
    ax.grid(axis="y", visible=False)  # no horizontal grid
    ax.spines["left"].set_visible(False)  # no left line
    ax.set_xlabel("Hazard ratio")  # x axis
    ax.set_title(f"Observed HR {observed_hr:.2f} with {events:,} events: 95% interval {low:.3f} to {high:.3f}")  # the interval
    plt.show()  # draw it
    return round(low, 3), round(high, 3)  # the two ends


show_interval()  # the plain-Python way: try show_interval(events=300)
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_interval, observed_hr=widgets.FloatSlider(value=0.8, min=0.6, max=1.2, step=0.01), events=widgets.IntSlider(value=1200, min=50, max=5000, step=50));  # move and watch the width change

# %% [markdown]
# **What it shows.** With more events the interval is narrower, by the square root: four times the events halves the
# width.
#
# ### Your turn 1
#
# With 300 events and an observed HR of 0.80, what is the upper end of the 95% interval? Three decimal places.

# %%
my_answer_1 = None  # for example np.exp(np.log(0.8) + 1.96 * 2 / np.sqrt(300))

# %%
check("Your turn 1", my_answer_1, float(np.exp(np.log(0.8) + 1.96 * 2 / np.sqrt(300))), tol=0.0006)  # 1.003

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# SE = 2 / √300 = 0.1155; the upper end is exp(ln 0.80 + 1.96 × 0.1155) = 1.003. With 300 events, an observed 0.80
# does not quite exclude "no effect".
#
# </details>
#
# **What Part 3 showed.** The SE of ln(HR) is about 2 / √(events). A 95% interval is ln(HR) ± 1.96 SE, and in repeated
# trials it contains the true HR 95% of the time. PREVAIL's 1,200 events make the interval about ±11% wide.
#
# **Break: 10 minutes.**

# %% [markdown]
# ## Part 4. From a true HR to power (25 minutes)
#
# **The question.** If obicetrapib's true HR is 0.80, what is the chance that the interim MACE-4 test crosses its bar?
#
# **Two facts.**
#
# 1. Z = −ln(observed HR) / SE = −ln(observed HR) × √D / 2. (A minus sign, because a lower HR is a better result.)
# 2. The observed ln(HR) is the true ln(HR) plus noise with spread SE. So Z = **expected Z** + noise, where expected Z
#    = −ln(true HR) × √D / 2 and the noise is standard Normal.
#
# **The observed HR the trial needs.** Z > 2.576 with 1,200 events means −ln(HR) × 34.64 / 2 > 2.576, so
# ln(HR) < −0.1487 and **HR < 0.862**.
#
# **Power, by hand.** True HR 0.80: expected Z = 0.2231 × 34.64 / 2 = 3.865. Power = P(3.865 + noise > 2.576) =
# P(noise > −1.289) = **90.1%** (MACE-4 alone; Session 5 adds the MACE-3 condition).
#
# **Notation.** Φ ("phi") is the area of the standard Normal curve to the left of a value: `stats.norm.cdf`. Power =
# Φ(expected Z − bar).

# %%
hr_needed = np.exp(-2 * BAR_I / np.sqrt(D4I))  # observed HR needed to cross the interim bar
expected_z = -np.log(0.80) * np.sqrt(D4I) / 2  # expected Z if the true HR is 0.80
power = stats.norm.cdf(expected_z - BAR_I)  # chance the noise does not pull Z below the bar
noise_rng = np.random.default_rng(VALUE["toy_seed"] + 5)  # a generator to check by simulation
simulated_z = expected_z + noise_rng.standard_normal(100_000)  # 100,000 trial results: expected Z + noise
print(f"Observed HR needed: {hr_needed:.3f}; expected Z at a true 0.80: {expected_z:.3f}; power {power:.3f}; simulated {(simulated_z > BAR_I).mean():.3f}")  # formula and simulation agree
if CHECK:  # course author's check
    assert abs(hr_needed - 0.862) < 0.0005 and abs(expected_z - 3.865) < 0.0005 and abs(power - 0.901) < 0.0005  # quoted above
    assert abs(hr_needed - VALUE["hr_needed"]["mace4_interim"]) < 0.0001  # the same as the forecast's step 10

# %%
def show_power(true_hr=0.80, events=1200, bar=2.576):  # chart: the spread of Z for a true HR, and the share above the bar
    ez = -np.log(true_hr) * np.sqrt(events) / 2  # expected Z
    pw = stats.norm.cdf(ez - bar)  # power
    z = np.linspace(-3, 9, 400)  # values of Z
    fig, ax = plt.subplots(figsize=(6.5, 2.8))  # one chart
    ax.plot(z, stats.norm.pdf(z), color=GREY, lw=1.2, label="no effect (HR 1)")  # the null curve
    ax.plot(z, stats.norm.pdf(z - ez), color=TEAL, lw=1.8, label=f"true HR {true_hr:.2f}")  # the curve for this true HR
    ax.fill_between(z, 0, stats.norm.pdf(z - ez), where=z > bar, color=TEAL, alpha=0.3)  # area above the bar = power
    ax.axvline(bar, color=GOLD, lw=1.6)  # the bar
    ax.set_xlabel("Z at the analysis")  # x axis
    ax.set_yticks([])  # density values are not needed
    ax.legend(loc="upper right")  # which curve is which
    ax.set_title(f"{events:,} events, true HR {true_hr:.2f}: expected Z {ez:.2f}; power {100 * pw:.1f}% (shaded)")  # takeaway
    plt.show()  # draw it
    return round(pw, 4)  # the power


POWER_085 = show_power(true_hr=0.85)  # the plain-Python way: change the numbers and run again
if CHECK:  # course author's check
    assert abs(POWER_085 - 0.594) < 0.0005  # quoted below
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_power, true_hr=widgets.FloatSlider(value=0.8, min=0.6, max=1.0, step=0.01), events=widgets.IntSlider(value=1200, min=100, max=4000, step=50), bar=widgets.FloatSlider(value=2.576, min=1.5, max=3.5, step=0.01));  # move and watch the shaded area

# %% [markdown]
# **What it shows.** Power is the shaded area: the share of trial results above the bar, if the true HR is the one you
# chose. Move the true HR to 0.85: the curve slides left and power falls to about 59%.
#
# ### Your turn 2
#
# What is the power of the **final** MACE-4 test (1,530 events, bar 1.971) if the true HR is 0.85? Give a share with
# three decimal places.

# %%
my_answer_2 = None  # for example stats.norm.cdf(-np.log(0.85) * np.sqrt(1530) / 2 - 1.971)

# %%
check("Your turn 2", my_answer_2, float(stats.norm.cdf(-np.log(0.85) * np.sqrt(D4F) / 2 - BAR_F)), tol=0.0006)  # 0.886

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# Expected Z = 0.1625 × 39.12 / 2 = 3.179; power = Φ(3.179 − 1.971) = Φ(1.208) = 0.886.
#
# </details>
#
# **What Part 4 showed.** Z = expected Z + standard Normal noise. Power = Φ(expected Z − bar). At 1,200 events the
# trial needs an observed HR below 0.862, and a true HR of 0.80 gives the MACE-4 test 90% power.

# %% [markdown]
# ## Part 5. Events needed for 80% power, and wrap-up (20 minutes)
#
# **The question.** How many events does a trial need for 80% power at a given true HR?
#
# **By hand.** For 80% power the expected Z must be the bar plus 0.842 (standard Normal noise is above −0.842 in 80% of
# trials). Solve −ln(HR) × √D / 2 = bar + 0.842 for D:
#
# **D = 4 × (bar + 0.842)² / ln(HR)²**
#
# Final bar 1.971, true HR 0.80: D = 4 × 2.813² / 0.0498 = **636 events**. Interim bar 2.576: D = 4 × 3.418² / 0.0498 =
# **938 events** (MACE-4 alone).

# %%
Z80 = stats.norm.isf(0.20)  # 0.842: standard Normal noise is above -0.842 in 80% of trials


def events_for_power(true_hr, bar, target=0.80):  # events that give the target power
    return 4 * (bar + stats.norm.isf(1 - target)) ** 2 / np.log(true_hr) ** 2  # the formula above


TABLE = pd.DataFrame({"true HR": [0.75, 0.80, 0.85, 0.90, 0.92]})  # some true HRs
TABLE["final test (bar 1.971)"] = [round(events_for_power(h, BAR_F)) for h in TABLE["true HR"]]  # events for 80% at the final
TABLE["interim, MACE-4 alone (bar 2.576)"] = [round(events_for_power(h, BAR_I)) for h in TABLE["true HR"]]  # events for 80% at the interim
display(TABLE)  # the table
HR_80_FINAL = np.exp(-2 * (BAR_F + Z80) / np.sqrt(D4F))  # true HR with exactly 80% power at 1,530 events
print(f"z for 80% = {Z80:.3f}; the final test has 80% power at a true HR of {HR_80_FINAL:.3f}")  # 0.842 and 0.866
if CHECK:  # course author's check
    assert abs(HR_80_FINAL - 0.866) < 0.0005 and round(events_for_power(0.80, BAR_F)) == 636 and round(events_for_power(0.80, BAR_I)) == 938 and round(events_for_power(0.92, BAR_F)) == 4552  # quoted in the text and the forecast's step 12

# %%
def show_events_needed(target_power=0.80):  # chart: events needed against the true HR
    hr = np.linspace(0.70, 0.95, 100)  # true HRs
    fig, ax = plt.subplots(figsize=(6.5, 3.4))  # one chart
    ax.plot(hr, events_for_power(hr, BAR_I, target_power), color=INK, lw=1.6, label="interim, MACE-4 alone (bar 2.576)")  # interim curve
    ax.plot(hr, events_for_power(hr, BAR_F, target_power), color=INK, ls="--", lw=1.6, label="final test (bar 1.971)")  # final curve
    ax.axhline(D4I, color=GOLD, lw=1.4)  # planned interim events
    ax.axhline(D4F, color=GOLD, lw=1.4, ls=":")  # planned final events
    ax.text(0.952, D4I * 0.97, "1,200 planned", fontsize=8, va="top")  # label below its line
    ax.text(0.952, D4F * 1.03, "1,530 planned", fontsize=8, va="bottom")  # label above its line
    ax.set_yscale("log")  # events span a wide range
    ax.set_yticks([200, 500, 1000, 2000, 5000, 10000, 20000])  # readable ticks
    ax.set_yticklabels(["200", "500", "1,000", "2,000", "5,000", "10,000", "20,000"])  # as plain numbers
    ax.minorticks_off()  # no small ticks
    ax.set_ylim(150, 20000)  # y range
    ax.set_xlim(0.70, 0.98)  # x range
    ax.set_xlabel("True MACE-4 hazard ratio")  # x axis
    ax.set_ylabel("Events needed (log scale)")  # y axis
    ax.legend(loc="upper left")  # which curve is which
    ax.set_title(f"Events needed for {100 * target_power:.0f}% power: they grow fast as the true HR nears 1")  # takeaway
    plt.show()  # draw it


show_events_needed()  # the plain-Python way: try show_events_needed(0.9)
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_events_needed, target_power=widgets.FloatSlider(value=0.8, min=0.5, max=0.95, step=0.05));  # move to see 90% power

# %% [markdown]
# **What it shows.** With 1,530 events, the final test has 80% power for a true HR of about 0.866 or better. Near HR 1
# the events needed explode: at 0.92 the final test needs 4,552 events. The stop rule at the interim needs **both**
# MACE-4 and MACE-3 to cross, so it needs more events than MACE-4 alone (1,101 at an HR of 0.80; Session 5).
#
# **Power is not the chance of success.** Power assumes you know the true HR. We do not. Session 7 averages the power
# over everything we believe the true HR could be: that average is the forecast's 68.9%.
#
# ### Check yourself
#
# 1. Two trials have the same 1,200 events, one with 9,541 patients and one with 30,000. Which gives the narrower 95%
#    interval for the HR?
# 2. Why is the observed HR needed (0.862) less extreme than the true HR you might hope for (0.80)?
# 3. A trial has 90% power. What is the chance it fails to cross the bar, if the true HR is the one assumed?
# 4. If you halve ln(HR) (a smaller effect), how many more events do you need for the same power?
#
# <details><summary>Show the answers</summary>
#
# 1. Neither: the precision depends on the events, so both intervals are the same width.
# 2. The bar is set by the noise, not by the hoped-for effect. An observed 0.862 is already 2.576 spreads from 1. A
#    true 0.80 usually gives an observed HR near 0.80, well below 0.862.
# 3. 10%.
# 4. Four times as many: D is proportional to 1 / ln(HR)².
#
# </details>
#
# **Words from this session.** *Hazard ratio*: ratio of event rates. *Cox model*: the HR that makes the observed events
# most likely. *Standard error*: the spread of an estimate across repeated trials. *95% interval*: estimate ± 1.96 SE.
# *Power*: chance of crossing the bar for a given true effect.
#
# **What Session 4 showed.** The HR comes from the same risk sets as the log-rank test. Its precision is set by the
# number of events: SE ≈ 2 / √D. Expected Z = −ln(true HR) × √D / 2, and power = Φ(expected Z − bar). PREVAIL's 1,200
# events need an observed HR below 0.862, and give 90% power to MACE-4 alone if the true HR is 0.80.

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
    "lambda1_per_py",
    "d4_interim",
    "d4_final",
    "z4_interim_bar",
    "z_final_bar",
    "hr_needed",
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
