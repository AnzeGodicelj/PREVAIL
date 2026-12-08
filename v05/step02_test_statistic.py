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
# # PREVAIL step 02: From patient records to a test statistic
#
# **Version v05, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The main forecast is case A (step 00); the forecast of v03 is the measured alternative.
#
# **What this step solves.** How noisy an observed hazard ratio is for a given number of events, so that the
# simulation can draw test results without simulating every patient.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display  # show tables

THIS_STEP = "02"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); case A; light grey; text; notes and the measured alternative
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
SEED = VALUE["seed"]  # the model's seed (step 00)
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 02. From patient records to a test statistic
#
# **The question.** How does a trial turn each patient's record into one test of "obicetrapib works", and how noisy is
# that test?

# %% [markdown]
# ## Section 1. Hazard ratio, censoring and the log-rank test
#
# **Why it matters.** The interim rule is a p-value from this test. To forecast the rule, we must know how the test
# behaves when the drug works and when it does not.
#
# **What we do.** Three ideas. (1) The **hazard ratio (HR)**: how fast events happen on obicetrapib, compared with
# placebo. HR 0.80 means events come 20% slower. (2) **Kaplan-Meier**: a way to draw the share of patients still
# event-free over time when some patients leave early. Leaving early without an event is **censoring**. (3) The
# **log-rank test**: at each event, it compares who had the event with who could have had it. The people who could
# have had it are the **risk set**: everyone still followed and still event-free just before that moment.
#
# **Toy example: a hazard ratio.** On placebo, 10 events happen per 100 patient-years. On the drug, 8 happen.
# HR = 8 / 10 = 0.80.

# %%
toy_rate_placebo = 10 / 100  # toy: events per patient-year on placebo
toy_rate_drug = 8 / 100  # toy: events per patient-year on the drug
toy_hr = toy_rate_drug / toy_rate_placebo  # toy: the hazard ratio
print(f"Toy hazard ratio = {toy_rate_drug:.2f} / {toy_rate_placebo:.2f} = {toy_hr:.2f}")  # 0.80

# %% [markdown]
# **Toy example: Kaplan-Meier and censoring with four people.** All four start at month 0.
#
# | Person | Arm | Last month seen | What happened |
# |---|---|---|---|
# | A | Placebo | 1 | First event |
# | B | Obicetrapib | 2 | Left event-free (censored) |
# | C | Placebo | 3 | First event |
# | D | Obicetrapib | 4 | Left event-free (censored) |
#
# At month 1, 4 people are at risk and 1 has an event, so 3/4 stay event-free. B leaves at month 2 without an event;
# B leaves the risk set but does not count as an event. At month 3, 2 people (C and D) are at risk and 1 has an event,
# so the event-free share becomes 3/4 × 1/2 = 3/8 = 0.375.
#
# **Toy example: the log-rank test with the same four people.** At each event, the expected number of obicetrapib
# events, if the drug does nothing, is the obicetrapib share of the risk set.
#
# - Month 1: risk set A, B, C, D. Obicetrapib share 2/4. Expected obicetrapib events E = 0.5. Observed O = 0.
#   Variance = 0.5 × 0.5 = 0.25 (one event that lands on obicetrapib with chance p has variance p × (1 − p)).
# - Month 3: risk set C, D. Share 1/2. E = 0.5, O = 0, variance 0.25.
#
# Score E − O = 1.0 (positive means fewer events on obicetrapib than expected). Its variance is 0.50. The
# standardized score is Z = 1.0 / √0.50 = 1.41. The square root turns a variance (events squared) back into events.
#
# **Controlled edit:** censor B at month 4 instead of month 2. Prediction: month 1 does not change; at month 3 the risk
# set is B, C, D, with 2 of 3 on obicetrapib. Then E − O = 1/2 + 2/3 = 7/6 and the variance is 1/4 + 2/9 = 17/36.

# %%
toy_time = np.array([1.0, 2.0, 3.0, 4.0])  # toy: last month seen for A, B, C, D
toy_event = np.array([1, 0, 1, 0])  # toy: 1 = event, 0 = censored
toy_arm = np.array([0, 1, 0, 1])  # toy: 1 = obicetrapib, 0 = placebo
order = np.argsort(toy_time)  # sort the four people by time
at_risk = len(toy_time) - np.arange(len(toy_time))  # people at risk just before each time: 4, 3, 2, 1
obi_at_risk = np.cumsum(toy_arm[order][::-1])[::-1]  # obicetrapib people at risk just before each time
share = obi_at_risk / at_risk  # obicetrapib share of each risk set
e_minus_o = np.sum(toy_event[order] * share) - np.sum(toy_event[order] * toy_arm[order])  # expected minus observed obicetrapib events
var = np.sum(toy_event[order] * share * (1 - share))  # variance, summed over the events
table = pd.DataFrame({"time": toy_time[order], "event": toy_event[order], "obicetrapib": toy_arm[order],
                      "at risk": at_risk, "obicetrapib at risk": obi_at_risk, "share": share})  # one row per person
display(table)  # show the risk sets
print(f"Four people: E - O = {e_minus_o:.3f}, variance = {var:.3f}, Z = {e_minus_o / np.sqrt(var):.3f}")  # 1.000, 0.500, 1.414
if CHECK:  # stop if a quoted number moves
    assert abs(e_minus_o - 1.0) < 1e-9 and abs(var - 0.5) < 1e-9  # hand values 1 and 0.50

toy_time_edit = np.array([1.0, 4.0, 3.0, 4.0001])  # edit: B censored at month 4 (D a moment later, so no tie)
order = np.argsort(toy_time_edit)  # sort again
obi_at_risk = np.cumsum(toy_arm[order][::-1])[::-1]  # obicetrapib people at risk
share = obi_at_risk / at_risk  # new shares
e_minus_o_edit = np.sum(toy_event[order] * share) - np.sum(toy_event[order] * toy_arm[order])  # new score
var_edit = np.sum(toy_event[order] * share * (1 - share))  # new variance
print(f"B censored at month 4: E - O = {e_minus_o_edit:.4f} (7/6 = {7 / 6:.4f}), variance = {var_edit:.4f} (17/36 = {17 / 36:.4f})")  # edit
if CHECK:  # stop if a quoted number moves
    assert abs(e_minus_o_edit - 7 / 6) < 1e-9 and abs(var_edit - 17 / 36) < 1e-9  # hand values 7/6 and 17/36

# %% [markdown]
# **What Section 1 showed.** Each event adds "expected minus observed" obicetrapib events to a running score, and
# adds share × (1 − share) to its variance. Censoring shrinks the risk set but never counts as an event.

# %% [markdown]
# ## Section 2. Why the uncertainty of a log HR is 2/√D
#
# **The question.** How large is the noise of the test for D events?
#
# **What we do.** With 1:1 randomization and a modest effect, each event lands on obicetrapib with a chance near 1/2,
# so its variance is near 1/2 × 1/2 = 1/4. With D events, the score's variance is about D/4. The estimated log hazard
# ratio is about −score / (D/4), so its standard error is √(1 / (D/4)) = 2/√D. The test statistic is then about
# **Z ≈ −ln(HR) × √D / 2, plus noise with a standard deviation of 1.**
#
# **Toy example.** With D = 100 events, the standard error of the log HR is 0.20; with 1,200 events it is 0.058.

# %%
for toy_D in (100, 1200):  # toy: two event counts
    print(f"D = {toy_D}: standard error of log HR = 2/sqrt(D) = {2 / np.sqrt(toy_D):.3f}")  # 0.200 and 0.058

# %% [markdown]
# **The real check: one simulated PREVAIL-sized trial, patient by patient.** We apply the same test to 9,541 simulated
# patients. Each gets an enrolment month (step 01), a placebo hazard (4.5 per 100 patient-years in year 1, 3.6 later),
# a drug effect (HR 0.85, a round value for this demonstration only), other exits at 2% a year, and censoring at
# 1 December 2026. The table shows five patient records. Then we run the log-rank test and compare its Z with the
# shortcut.

# %%
N_PATIENTS = VALUE["n_patients"]  # 9,541 patients (step 01)
first, last = VALUE["enrolment_months"]  # first and last enrolment month (step 01)
ENROL = pd.date_range(first + "-01", last + "-01", freq="MS") + pd.Timedelta(days=14)  # mid-month enrolment dates
LAMBDA1 = VALUE["lambda1_per_py"]  # year-1 MACE-4 rate (step 01)
LAMBDA2 = VALUE["lambda2_per_py"][1]  # middle later rate (step 01)
MU = VALUE["other_exit_per_py"]  # other exits per year (step 01)
DEMO_HR = 0.85  # demonstration effect only (not a forecast)
demo_rng = np.random.default_rng(SEED + 1)  # random stream for this demonstration
arm = np.tile([1, 0], N_PATIENTS // 2 + 1)[:N_PATIENTS]  # alternate arms, 1:1
enrol = ENROL.values[demo_rng.integers(0, len(ENROL), N_PATIENTS)]  # each patient's enrolment month
admin = (np.datetime64("2026-12-01") - enrol) / np.timedelta64(1, "D") / 365.25  # years until the data cutoff
lam1_i = LAMBDA1 * np.where(arm == 1, DEMO_HR, 1.0)  # year-1 hazard of each patient
lam2_i = LAMBDA2 * np.where(arm == 1, DEMO_HR, 1.0)  # later hazard of each patient
h = -np.log(demo_rng.random(N_PATIENTS))  # cumulative hazard each patient reaches at the event
t_event = np.where(h < lam1_i, h / lam1_i, 1 + (h - lam1_i) / lam2_i)  # event time from a two-piece hazard
t_exit = demo_rng.exponential(1 / MU, N_PATIENTS)  # time of leaving for other reasons
t_obs = np.minimum.reduce([t_event, t_exit, admin])  # time last seen
had_event = (t_event <= np.minimum(t_exit, admin)).astype(int)  # 1 if the event came first
records = pd.DataFrame({"patient": np.arange(1, 6), "arm": np.where(arm[:5] == 1, "obicetrapib", "placebo"),
                        "enrolled": pd.to_datetime(enrol[:5]).strftime("%b %Y"), "years followed": t_obs[:5].round(2),
                        "event": had_event[:5]})  # the first five patient records
display(records)  # show them

order = np.argsort(t_obs)  # sort all patients by time last seen
e, a = had_event[order], arm[order]  # events and arms in time order
at_risk = N_PATIENTS - np.arange(N_PATIENTS)  # people at risk just before each time
share = np.cumsum(a[::-1])[::-1] / at_risk  # obicetrapib share of each risk set
score = np.sum(e * share) - np.sum(e * a)  # expected minus observed obicetrapib events
variance = np.sum(e * share * (1 - share))  # variance of the score
Z = score / np.sqrt(variance)  # log-rank Z (positive = benefit)
D = int(had_event.sum())  # number of events
Z_SHORTCUT = -np.log(DEMO_HR) * np.sqrt(D) / 2  # the shortcut's expected Z
print(f"Events: {D}; log-rank Z = {Z:.2f}; shortcut expected Z = {Z_SHORTCUT:.2f} (noise SD 1)")  # compare
print(f"Variance of the score {variance:.1f} against D/4 = {D / 4:.1f}; ratio {variance / (D / 4):.4f}")  # information check
if CHECK:  # stop if a quoted number moves
    assert abs(variance / (D / 4) - 1) < 0.01  # variance is D/4 within 1%
    assert abs(Z - Z_SHORTCUT) < 3  # the test's Z is within the noise of the shortcut

# %%
fig, ax = plt.subplots()  # one chart
for a_val, colour, label in [(0, PLUM, "Placebo"), (1, TEAL, "Obicetrapib")]:  # one curve per arm
    m = arm == a_val  # patients in this arm
    tt, ee = t_obs[m], had_event[m]  # their times and events
    o = np.argsort(tt)  # sort by time
    tt, ee = tt[o], ee[o]  # sorted
    surv = np.cumprod(1 - ee / (len(tt) - np.arange(len(tt))))  # Kaplan-Meier event-free share
    ax.step(tt, 100 * (1 - surv), where="post", color=colour, lw=1.6)  # cumulative incidence in percent
    ax.text(tt[-1] + 0.05, 100 * (1 - surv[-1]), label, color=INK, va="center", fontsize=8)  # direct label in text ink
for row, (a_val, colour, name) in enumerate([(0, PLUM, "Placebo"), (1, TEAL, "Obicetrapib")]):  # one at-risk row per arm
    ax.plot([-1.45, -1.25], [-4.2 - 1.8 * row] * 2, color=colour, lw=1.6)  # line sample: which arm this row is
    ax.text(-1.2, -4.2 - 1.8 * row, name, color=INK, fontsize=8, va="center")  # arm name
    for tk in [0, 1, 2, 3, 4]:  # numbers at risk under the axis
        n_risk = int(np.sum((t_obs >= tk) & (arm == a_val)))  # patients still followed and event-free at tk
        ax.text(tk, -4.2 - 1.8 * row, f"{n_risk:,}", color=INK, ha="center", va="center", fontsize=8)  # print the number
ax.text(-1.45, -1.8, "Number at risk", color=NOTE, fontsize=8)  # header of the at-risk rows
ax.set_xlim(-1.5, 5.4)  # x range, room for the at-risk labels
ax.set_ylim(-8.5, 18)  # room for the numbers at risk
ax.set_yticks([0, 5, 10, 15])  # y ticks
ax.set_xticks([0, 1, 2, 3, 4, 5])  # x ticks
ax.spines["left"].set_bounds(0, 18)  # y axis line only over the data
ax.axhline(0, color=INK, lw=0.8)  # base line
ax.set_xlabel("Years since randomization")  # x axis
ax.set_ylabel("Patients with a first MACE-4 event (%)")  # y axis
ax.set_title(f"One simulated PREVAIL-sized trial at a true HR of 0.85: the curves separate slowly (Z = {Z:.2f})")  # takeaway
fig.savefig(FIG_DIR / "fig01_simulated_trial_km.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_simulated_trial_km.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** In one simulated PREVAIL-sized trial with a true HR of 0.85, the curves separate slowly. Kaplan-Meier
# cumulative incidence of a first MACE-4 event, placebo (plum) and obicetrapib (teal), for 9,541 simulated patients
# censored on 1 December 2026. Numbers under the axis are patients still at risk at each year. One random draw; a
# demonstration of the test, not a forecast. Source: simulation in Section 2; hazards from step 01.
#
# **What it shows.** In this one trial, the score's variance equals D/4 within 1%, and the test's Z is within the noise
# of the shortcut's expected Z. One trial cannot show that the noise has a standard deviation of 1, so we repeat the
# trial 400 times.

# %%
rep_rng = np.random.default_rng(SEED + 3)  # random stream for the repeated trials
N_REPS = 400  # simulated trials (a check of the method, not a forecast)
z_rep, m_rep = [], []  # log-rank Z and shortcut expected Z of each trial
for _ in range(N_REPS):  # one simulated trial at a time, with the same design as above
    enrol_r = ENROL.values[rep_rng.integers(0, len(ENROL), N_PATIENTS)]  # enrolment months
    admin_r = (np.datetime64("2026-12-01") - enrol_r) / np.timedelta64(1, "D") / 365.25  # years until the cutoff
    h_r = -np.log(rep_rng.random(N_PATIENTS))  # cumulative hazard reached at the event
    t_ev = np.where(h_r < lam1_i, h_r / lam1_i, 1 + (h_r - lam1_i) / lam2_i)  # event time
    t_ex = rep_rng.exponential(1 / MU, N_PATIENTS)  # time of leaving
    t_o = np.minimum.reduce([t_ev, t_ex, admin_r])  # time last seen
    ev = (t_ev <= np.minimum(t_ex, admin_r)).astype(int)  # 1 if the event came first
    o = np.argsort(t_o)  # sort by time
    sh = np.cumsum(arm[o][::-1])[::-1] / (N_PATIENTS - np.arange(N_PATIENTS))  # obicetrapib share of each risk set
    sc = np.sum(ev[o] * sh) - np.sum(ev[o] * arm[o])  # expected minus observed
    z_rep.append(sc / np.sqrt(np.sum(ev[o] * sh * (1 - sh))))  # log-rank Z
    m_rep.append(-np.log(DEMO_HR) * np.sqrt(ev.sum()) / 2)  # the shortcut's expected Z for this trial's events
z_rep, m_rep = np.array(z_rep), np.array(m_rep)  # as arrays
resid = z_rep - m_rep  # noise: test Z minus the shortcut's expected Z
print(f"{N_REPS} trials: noise mean {resid.mean():.3f}, SD {resid.std(ddof=1):.3f} (shortcut: 0 and 1)")  # the check
if CHECK:  # stop if a quoted number moves
    assert abs(resid.mean()) < 0.15 and abs(resid.std(ddof=1) - 1) < 0.1  # the shortcut's noise is Normal(0, 1) within the check's precision

# %%
fig, ax = plt.subplots()  # one chart
bins = np.arange(-1.0, 6.25, 0.25)  # Z bins
ax.hist(z_rep, bins=bins, color=GREY, ec="white", lw=1.0, density=True)  # Z of the 400 simulated trials
grid = np.linspace(-1, 6, 300)  # Z values for the curve
ax.plot(grid, np.exp(-0.5 * (grid - m_rep.mean()) ** 2) / np.sqrt(2 * np.pi), color=INK, lw=1.6)  # shortcut: Normal(mean expected Z, 1)
ax.axvline(m_rep.mean(), color=INK, ls="--", lw=0.8)  # the shortcut's expected Z
ax.text(m_rep.mean() + 0.1, 0.43, f"Shortcut: Normal({m_rep.mean():.2f}, 1)", fontsize=8, color=INK)  # label
ax.text(-0.9, 0.43, f"Bars: log-rank Z of {N_REPS} simulated trials", fontsize=8, color=NOTE)  # label
ax.set_xlim(-1, 6)  # x range
ax.set_ylim(0, 0.47)  # y range
ax.set_xlabel("Log-rank Z (higher = more benefit on obicetrapib)")  # x axis
ax.set_ylabel("Density")  # y axis
ax.set_title(f"Across {N_REPS} simulated trials the log-rank Z follows the shortcut's Normal curve (noise SD {resid.std(ddof=1):.2f})")  # takeaway
fig.savefig(FIG_DIR / "fig02_shortcut_check.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_shortcut_check.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** The shortcut Z ≈ −ln(HR) × √D / 2 + Normal noise describes the full patient-level test. Grey bars:
# log-rank Z of 400 simulated PREVAIL-sized trials (9,541 patients each, true HR 0.85, censoring on 1 December 2026).
# Black curve: a Normal distribution centred on the shortcut's expected Z, with standard deviation 1. Simulation; a
# check of the method, not a forecast. Source: simulation in Section 2; hazards from step 01.
#
# **What it shows.** The full patient-level log-rank test and the shortcut agree: the noise around the shortcut's
# expected Z has a mean near 0 and a standard deviation near 1. So the later steps use Z ≈ −ln(HR) × √D / 2 + noise,
# with noise from a standard Normal distribution, and never need to simulate 9,541 patients per world.
#
# **For case A.** With 1,200 interim MACE-4 events (step 01), the standard error of the observed log HR is
# 2/√1,200 = 0.058. A true HR of 0.80 then gives an expected Z of −ln(0.80) × √1,200 / 2 = 3.86.
#
# **What Section 2 showed.** With D events, the test statistic is about −ln(HR) × √D / 2 plus noise of standard
# deviation 1. A simulated 9,541-patient trial confirms the shortcut.

# %%
SE_1200 = 2 / np.sqrt(VALUE["d4_interim"])  # standard error of the log HR with case A's interim count
Z_080 = -np.log(0.80) * np.sqrt(VALUE["d4_interim"]) / 2  # expected Z at a true HR of 0.80
print(f"Case A interim: SE of log HR {SE_1200:.3f}; expected Z at HR 0.80: {Z_080:.2f}")  # 0.058 and 3.86
if CHECK:  # stop if a quoted number moves
    assert abs(SE_1200 - 0.058) < 0.0005 and abs(Z_080 - 3.86) < 0.005  # quoted above

# %% [markdown]
# ### What step 02 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("z_shortcut", "z = -ln(HR) x sqrt(D) / 2 + Normal noise", "formula", "standard result, checked by simulation", "Step 02", "same"),
    ("logrank_variance_ratio", round(float(variance / (D / 4)), 6), "simulated variance / (D / 4)", "modelled (simulation)", "Step 02", "same"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per input
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text
rows["alternative"] = rows["alternative"].map(json.dumps)  # the alternative's value as JSON text
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str)  # earlier rows
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 02 showed.** With 1:1 randomization the log-rank score's variance is about D/4, so the test statistic is
# about −ln(HR) × √D / 2 plus standard Normal noise. With case A's 1,200 interim events the standard error of the log
# HR is 0.058.
