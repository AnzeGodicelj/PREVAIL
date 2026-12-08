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
# # PREVAIL step 02: From patient records to a test statistic
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How noisy an observed hazard ratio is for a given number of events, so the simulation can draw test results.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("02", globals())  # run steps 01 to 01 silently, once per kernel
THIS_STEP = "02"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 02. From patient records to a test statistic
#
# **The question.** How noisy an observed hazard ratio is for a given number of events, so the simulation can draw test results.

# %% [markdown]
# ## Section 3. From patient records to a hazard ratio and a test
#
# **The question.** How does a trial turn each patient's record into one test of "obicetrapib works"?
#
# **Why it matters.** The interim rule is a p-value from this test. To forecast the rule, we must know how the test
# behaves when the drug works and when it does not.
#
# **What we do.** Three steps. (1) The **hazard ratio (HR)**: how fast events happen on obicetrapib, compared with
# placebo. HR 0.80 means events come 20% slower. (2) **Kaplan-Meier**: a way to draw the share of patients still
# event-free over time when some patients leave early. Leaving early without an event is **censoring**. (3) The
# **log-rank test**: at each event, it compares who had the event with who could have had it. The people who could
# have had it are the **risk set**: everyone still followed and still event-free just before that moment.
#
# **Toy example: a hazard ratio.** On placebo, 10 events happen per 100 patient-years. On the drug, 8 happen.
# HR = 8 / 10 = 0.80. The drug arm has events at 80% of the placebo speed.

# %%
toy_rate_placebo = 10 / 100  # toy: events per patient-year on placebo
toy_rate_drug = 8 / 100  # toy: events per patient-year on the drug
print(f"Toy hazard ratio = {toy_rate_drug:.2f} / {toy_rate_placebo:.2f} = {toy_rate_drug / toy_rate_placebo:.2f}")  # toy HR

# %% [markdown]
# **Toy example: Kaplan-Meier and censoring with four people.** We use four fictional participants. All start at
# month 0.
#
# | Person | Arm | Last month seen | What happened |
# |---|---|---|---|
# | A | Placebo | 1 | First event |
# | B | Obicetrapib | 2 | Left event-free (censored) |
# | C | Placebo | 3 | First event |
# | D | Obicetrapib | 4 | Left event-free (censored) |
#
# Kaplan-Meier for both arms together: at month 1, 4 people are at risk and 1 has an event, so 3/4 stay event-free.
# B leaves at month 2 without an event; B is no longer in the risk set but does not count as an event. At month 3,
# 2 people (C and D) are at risk and 1 has an event, so the event-free share becomes 3/4 × 1/2 = 3/8 = 0.375.
# Censoring shrinks the risk set but never counts as an event.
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
# **Controlled edit:** censor B at month 4 instead of month 2. Prediction: month 1 does not change; at month 3 the
# risk set is B, C, D, with 2 of 3 on obicetrapib. Then E − O = 1/2 + 2/3 = 7/6 and the variance is
# 1/4 + 2/9 = 17/36. The code checks both versions by hand.

# %%
def logrank(time, event, treated):
    """Log-rank score for obicetrapib. Inputs are arrays: follow-up time, 1 = event / 0 = censored, 1 = obicetrapib.

    Returns E - O (expected minus observed obicetrapib events; positive = benefit), its variance and Z.
    Assumes no tied event times (true for continuous times)."""
    order = np.argsort(time, kind="stable")  # sort patients by follow-up time
    e, a = event[order], treated[order]  # events and arms in time order
    at_risk = len(time) - np.arange(len(time))  # people still followed just before each time
    treated_at_risk = np.cumsum(a[::-1])[::-1]  # obicetrapib patients still followed just before each time
    share = treated_at_risk / at_risk  # obicetrapib share of each risk set
    expected = np.sum(e * share)  # expected obicetrapib events if the drug does nothing
    observed = np.sum(e * a)  # observed obicetrapib events
    variance = np.sum(e * share * (1 - share))  # variance of the score, summed over events
    return expected - observed, variance, (expected - observed) / np.sqrt(variance)  # score, variance, Z


toy_time = np.array([1.0, 2.0, 3.0, 4.0])  # toy: last month seen for A, B, C, D
toy_event = np.array([1, 0, 1, 0])  # toy: 1 = event, 0 = censored
toy_arm = np.array([0, 1, 0, 1])  # toy: 1 = obicetrapib, 0 = placebo
score, var, z = logrank(toy_time, toy_event, toy_arm)  # toy: run the test
print(f"Four people: E - O = {score:.3f}, variance = {var:.3f}, Z = {z:.3f}")  # toy result
check("toy_score", score, 1.0, 1e-9)  # hand value 1
check("toy_var", var, 0.5, 1e-9)  # hand value 0.50
toy_time_edit = np.array([1.0, 4.0, 3.0, 4.0001])  # toy edit: B censored at month 4 (D a moment later, no ties)
score_e, var_e, z_e = logrank(toy_time_edit, toy_event, toy_arm)  # toy: run again
print(f"B censored at month 4: E - O = {score_e:.4f} (7/6 = {7/6:.4f}), variance = {var_e:.4f} (17/36 = {17/36:.4f})")  # toy edit
check("toy_score_edit", score_e, 7 / 6, 1e-9)  # hand value 7/6
check("toy_var_edit", var_e, 17 / 36, 1e-9)  # hand value 17/36

# %% [markdown]
# **Toy example: why the uncertainty of a log HR is 2/√D.** With 1:1 randomization and a modest effect, each event
# lands on obicetrapib with a chance near 1/2. Its variance is near 1/2 × 1/2 = 1/4. With D events, the score's
# variance is about D/4. The estimated log hazard ratio is about −score / (D/4), so its standard error is
# √(1 / (D/4)) = 2/√D. With D = 100 events, the standard error is 0.20; with 1,200 events it is 0.058.
# So the test statistic is about Z ≈ −ln(HR) × √D / 2, plus noise with a standard deviation of 1.

# %%
for toy_D in (100, 1200):  # toy: two event counts
    print(f"D = {toy_D}: standard error of log HR = 2/sqrt(D) = {2 / np.sqrt(toy_D):.3f}")  # toy SE

# %% [markdown]
# **The real step: one simulated PREVAIL-sized trial, patient by patient.** We now apply the same test to 9,541
# simulated patients. Each patient gets an enrolment month, a placebo hazard (4.5 per 100 patient-years in year 1,
# 3.6 later), a drug effect (HR 0.85, a round value for this demonstration only), other exits at 2% a year, and
# censoring at 1 December 2026. The table shows five patient records. Then we run the log-rank test and compare its
# Z with the shortcut Z ≈ −ln(HR) × √D / 2.
#
# **How the numbers here are made.** One random draw per patient, from the model's own random stream. The trial's
# actual result will differ; this only shows that the shortcut and the full test agree.

# %%
demo_rng = np.random.default_rng(SEED + 1)  # random stream for this demonstration
DEMO_HR = 0.85  # demonstration effect only (not a forecast)
arm = np.tile([1, 0], N_PATIENTS // 2 + 1)[:N_PATIENTS]  # alternate arms, 1:1
enrol = ENROL_MONTHS.values[demo_rng.integers(0, len(ENROL_MONTHS), N_PATIENTS)]  # each patient's enrolment month
admin = (np.datetime64("2026-12-01") - enrol) / np.timedelta64(1, "D") / 365.25  # years until the data cutoff
lam1_i = LAMBDA1 * np.where(arm == 1, DEMO_HR, 1.0)  # year-1 hazard of each patient
lam2_i = LAM2_GRID[j_mid] * np.where(arm == 1, DEMO_HR, 1.0)  # later hazard of each patient
u = demo_rng.random(N_PATIENTS)  # uniform draw that sets the event time
h1 = -np.log(u)  # cumulative hazard the patient reaches at the event
t_event = np.where(h1 < lam1_i, h1 / lam1_i, 1 + (h1 - lam1_i) / lam2_i)  # event time from a two-piece hazard
t_exit = demo_rng.exponential(1 / MU_LOSS, N_PATIENTS)  # time of death from other causes or leaving
t_obs = np.minimum.reduce([t_event, t_exit, admin])  # time last seen
had_event = (t_event <= np.minimum(t_exit, admin)).astype(int)  # 1 if the event came first
records = pd.DataFrame({"patient": np.arange(1, 6), "arm": np.where(arm[:5] == 1, "obicetrapib", "placebo"),
                        "enrolled": pd.to_datetime(enrol[:5]).strftime("%b %Y"), "years_followed": t_obs[:5].round(2),
                        "event": had_event[:5]})  # first five patient records
display(records)  # show them
demo_score, demo_var, demo_z = logrank(t_obs, had_event, arm)  # run the log-rank test on all patients
demo_D = had_event.sum()  # number of events
shortcut_z = -np.log(DEMO_HR) * np.sqrt(demo_D) / 2  # the shortcut's expected Z
print(f"Events: {demo_D}; log-rank Z = {demo_z:.2f}; shortcut expected Z = {shortcut_z:.2f} (noise SD 1)")  # compare
print(f"Variance of the score {demo_var:.1f} against D/4 = {demo_D/4:.1f}")  # information check
check("demo_info_ratio", demo_var / (demo_D / 4), 1.0, 0.01)  # variance is D/4 within 1%

# %%
fig, ax = plt.subplots()  # one chart
for a_val, colour, label in [(0, PLUM, "Placebo"), (1, TEAL, "Obicetrapib")]:  # one curve per arm
    m = arm == a_val  # patients in this arm
    tt, ee = t_obs[m], had_event[m]  # their times and events
    order = np.argsort(tt)  # sort by time
    tt, ee = tt[order], ee[order]  # sorted
    at_risk = len(tt) - np.arange(len(tt))  # risk set size just before each time
    surv = np.cumprod(1 - ee / at_risk)  # Kaplan-Meier event-free share
    ax.step(tt, 100 * (1 - surv), where="post", color=colour, lw=1.4)  # cumulative incidence in percent
    ax.text(tt[-1] + 0.03, 100 * (1 - surv[-1]), label, color=colour, va="center", fontsize=8.5)  # direct label
ticks = [0, 1, 2, 3, 4]  # years with numbers at risk
for k_t, tk in enumerate(ticks):  # numbers at risk under the axis
    for row, (a_val, colour) in enumerate([(0, PLUM), (1, TEAL)]):  # one row per arm
        n_risk = int(np.sum((t_obs >= tk) & (arm == a_val)))  # patients still followed and event-free at tk
        ax.text(tk, -4.2 - 1.6 * row, f"{n_risk:,}", color=colour, ha="center", fontsize=7.5)  # print the number
ax.text(-0.3, -4.2, "At risk:", color=NOTE, fontsize=7.5, ha="right")  # label for the at-risk rows
ax.set_xlim(-0.9, 5.2)  # x range, room for the at-risk label
ax.set_ylim(-8, 18)  # leave room for the numbers at risk
ax.set_yticks([0, 5, 10, 15])  # y ticks
ax.set_xlabel("Years since randomization")  # x axis
ax.set_ylabel("Patients with a first MACE-4 event (%)")  # y axis
ax.axhline(0, color=TEXT, lw=0.6)  # base line
show_plot("simulated_trial_km",
          "In one simulated PREVAIL-sized trial with a true HR of 0.85, the curves separate slowly and the test gives "
          f"Z = {demo_z:.2f}. Kaplan-Meier cumulative incidence of a first MACE-4 event, placebo (plum) and obicetrapib "
          f"(teal), for 9,541 simulated patients censored on 1 December 2026; {demo_D:,} events. Numbers under the axis "
          "are patients still at risk at each year. One random draw; a demonstration of the test, not a forecast.",
          "Simulation in Section 3; hazards from Section 2.")  # save and caption

# %% [markdown]
# **What it shows.** The full patient-level log-rank test and the shortcut agree: the score's variance equals D/4
# within 1%, and the shortcut's expected Z is within the noise of the test's Z. So the rest of the report can use
# the shortcut Z ≈ −ln(HR) × √D / 2 + noise, with noise drawn from a standard Normal distribution.
#
# **What would change this view.** Strongly unequal arms or large ties would break the D/4 rule. PREVAIL has 1:1
# randomization and continuous event times, so neither applies.
#
# **What Section 3 showed.** Each event adds "expected minus observed" obicetrapib events to a running score; each
# risk set adds about 1/4 to its variance. With D events, the test statistic is about −ln(HR) × √D / 2 plus noise of
# standard deviation 1. A simulated 9,541-patient trial confirms this shortcut.

# %% [markdown]
# ### What step 02 passes on
#
# The values below go to `outputs/step02.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("logrank_variance_ratio", demo_var / (demo_D / 4), "simulated variance / (D / 4)", "modelled (simulation)", "Step 02"),
 ("z_shortcut", "z = -ln(HR) x sqrt(D) / 2 + Normal noise", "formula", "standard result, checked by simulation", "Step 02")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 02 showed.** With 1:1 randomization the log-rank score's variance is about D/4, so the test statistic is about -ln(HR) x sqrt(D)/2 plus standard Normal noise. The simulation uses this shortcut.
