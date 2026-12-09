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
# **Version v07, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** How noisy an observed hazard ratio is for a given number of events, so that the
# simulation can draw test results without simulating every patient.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** A trial does not compare the two arms once, at the end. It compares them at every
# event. Each time a patient has an event, the test asks: of the people who could have had this event, what share was
# on obicetrapib? If the drug does nothing, the event falls on obicetrapib with exactly that chance. The test adds up,
# over all events, how many fewer events obicetrapib had than that chance predicts.
#
# **Words used here** (also in step 00, Section 4): event, censored, risk set, expected and observed events, score,
# variance, standard deviation, Z, hazard ratio, standard error.
#
# **Python used here** (step 00, Section 3): a table (`pd.DataFrame`), a loop over its rows, a function, and arrays.
# One new thing: `np.cumsum` gives a running total of an array, for example `np.cumsum([1, 0, 1])` is `[1, 1, 2]`.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # the Normal curve, and a trusted log-rank test to check ours against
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
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
SEED = VALUE["seed"]  # the model's seed (step 00)
TOY_SEED = VALUE["toy_seed"]  # seed of the small teaching examples
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 02. From patient records to a test statistic
#
# **The question.** How does a trial turn each patient's record into one test of "obicetrapib works", and how noisy is
# that test?

# %% [markdown]
# ## Section 1. Four patients
#
# **The question.** What does a patient's record look like, and who is "at risk" when an event happens?
#
# **Why it matters.** Everything a trial knows about a patient for this test is three things: the arm, the last time
# the patient was seen, and whether that time was an event. The whole test is built from these.
#
# **What we do.** We follow four invented people. All start at month 0.
#
# | Person | Arm | Last month seen | What happened |
# |---|---|---|---|
# | A | Placebo | 1 | First event |
# | B | Obicetrapib | 2 | Left event-free (censored) |
# | C | Placebo | 3 | First event |
# | D | Obicetrapib | 4 | Left event-free (censored) |
#
# **Censored** means: we followed the person to that month without an event, and then stopped observing (the trial
# ended, or the person left). A censored person is not an event. But until the month of leaving, the person counted as
# someone who *could* have had an event.
#
# **Predict before you look.** Just before A's event at month 1, who could have had an event? And just before C's
# event at month 3?

# %%
PEOPLE = pd.DataFrame({  # one row per person: the whole record the test needs
    "person": ["A", "B", "C", "D"],  # names
    "arm": ["Placebo", "Obicetrapib", "Placebo", "Obicetrapib"],  # treatment arm
    "month": [1, 2, 3, 4],  # last month the person was seen
    "event": [1, 0, 1, 0],  # 1 = first event in that month; 0 = censored (left event-free)
})  # edit a number here and run the step again to see every later result change
display(PEOPLE)  # show the records

fig, ax = plt.subplots(figsize=(6.5, 2.9))  # one chart: one horizontal line per person
ARM_COLOUR = {"Placebo": PLUM, "Obicetrapib": TEAL}  # colour of each arm
for row in PEOPLE.itertuples():  # one person at a time
    y = len(PEOPLE) - 1 - row.Index  # person A on top
    colour = ARM_COLOUR[row.arm]  # this person's colour
    ax.plot([0, row.month], [y, y], color=colour, lw=2.2)  # the time the person was followed
    if row.event == 1:  # an event
        ax.plot(row.month, y, "o", color=colour, ms=9, mec="white", mew=1.0)  # filled circle
    else:  # censored
        ax.plot(row.month, y, "|", color=colour, ms=14, mew=2.2)  # upright tick
    ax.text(-0.12, y, f"{row.person}  {row.arm}", ha="right", va="center", fontsize=8, color=INK)  # name and arm
for month in PEOPLE.month[PEOPLE.event == 1]:  # each month with an event
    at_risk = PEOPLE[PEOPLE.month >= month]  # everyone still followed and event-free just before it
    names = " ".join(at_risk.person)  # their names
    on_drug = (at_risk.arm == "Obicetrapib").sum()  # how many of them are on obicetrapib
    ax.axvline(month, color=NOTE, ls="--", lw=0.8)  # dashed line at the event
    ax.text(month + 0.06, 3.62, f"Month {month}: at risk {names}\n{on_drug} of {len(at_risk)} on obicetrapib", fontsize=8, color=INK, va="top")  # the risk set
ax.plot([3.25], [1.0], "o", color=NOTE, ms=7, mec="white", mew=1.0)  # key: event marker
ax.text(3.36, 1.0, "first event", fontsize=8, color=INK, va="center")  # key text
ax.plot([3.25], [0.55], "|", color=NOTE, ms=11, mew=2.0)  # key: censoring marker
ax.text(3.36, 0.55, "censored", fontsize=8, color=INK, va="center")  # key text
ax.set_xlim(-0.05, 4.6)  # x range
ax.set_ylim(-0.5, 3.75)  # y range with room for the notes
ax.set_yticks([])  # names are written beside the lines
ax.set_xticks([0, 1, 2, 3, 4])  # whole months
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.spines["left"].set_visible(False)  # no left axis line
ax.set_xlabel("Months since the start")  # x axis
ax.set_title("At each of the two events, half of the people at risk are on obicetrapib")  # takeaway
fig.savefig(FIG_DIR / "fig01_four_people.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_four_people.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Four invented people, followed from month 0. Lines: time followed (plum: placebo; teal: obicetrapib).
# Filled circle: first event. Upright tick: censored. Dashed lines: the two events, with the people at risk just before
# each. Teaching example; not PREVAIL data. Source: the table above.
#
# **What it shows.** At month 1 all four people are at risk, and 2 of 4 are on obicetrapib. B leaves at month 2. At
# month 3 only C and D are still followed, and 1 of 2 is on obicetrapib. The people at risk just before an event are
# its **risk set**.
#
# **What Section 1 showed.** A record is an arm, a last month and an event flag. Censoring removes a person from later
# risk sets but never counts as an event.

# %% [markdown]
# ## Section 2. The log-rank score, one event at a time
#
# **The question.** How do the two events become one number that says "fewer events than expected on obicetrapib"?
#
# **Why it matters.** This number, divided by its noise, is the test that decides PREVAIL.
#
# **The reasoning at one event.** Take month 1. Four people are at risk and one event happens. Suppose the drug does
# nothing. Then each of the four is equally likely to be the one. So the event falls on obicetrapib with chance
# p = 2 / 4 = 0.5.
#
# - **Expected** obicetrapib events at this moment: E = p = 0.5. Nobody has half an event. E is the average over
#   many repeats of this same moment: in half of them the event falls on obicetrapib.
# - **Observed** obicetrapib events: O = 0 (the event was A's, on placebo).
# - **Score** at this event: E − O = 0.5. We use E − O, not O − E, so that a positive score means fewer events on
#   obicetrapib than expected: a benefit.
# - **Variance** at this event: O is 1 with chance p and 0 with chance 1 − p. Its mean is p. Its variance is the
#   average squared distance from the mean: p × (1 − p)² + (1 − p) × (0 − p)² = p × (1 − p) = 0.25.
#
# Month 3 gives the same numbers: risk set C and D, p = 1 / 2, E = 0.5, O = 0, variance 0.25.
#
# **Adding up.** Score = 0.5 + 0.5 = 1.0 events. Variance = 0.25 + 0.25 = 0.50 events². The variance is in *squared*
# events, so we take its square root to get back to events: the **standard deviation** is √0.50 = 0.707 events. The
# standardized score is **Z = 1.0 / 0.707 = 1.41**: the score is 1.41 noise units away from "no effect".
#
# **What we do.** The function `inspect_event` does this arithmetic for one event and prints every piece. The function
# `logrank_by_hand` calls it for each event and keeps running totals.

# %%
def inspect_event(people, month):  # everything the test uses at the event in this month
    at_risk = people[people.month >= month]  # the risk set: everyone whose last month is this month or later
    with_event = people[(people.month == month) & (people.event == 1)]  # the person who has the event now
    n_at_risk = len(at_risk)  # people at risk
    n_drug = int((at_risk.arm == "Obicetrapib").sum())  # of them, on obicetrapib
    p = n_drug / n_at_risk  # chance that the event falls on obicetrapib if the drug does nothing
    observed = int((with_event.arm == "Obicetrapib").sum())  # O: obicetrapib events actually seen (0 or 1)
    expected = p  # E: obicetrapib events expected for one event
    variance = p * (1 - p)  # variance of O for one event
    return {"month": month, "at risk": " ".join(at_risk.person), "on obicetrapib": n_drug, "placebo": n_at_risk - n_drug,
            "p": p, "observed O": observed, "expected E": expected, "E - O": expected - observed, "variance": variance}  # one row of the table


def logrank_by_hand(people):  # the whole test: one row per event, with running totals
    event_months = sorted(people.month[people.event == 1])  # the months with an event, earliest first
    table = pd.DataFrame([inspect_event(people, month) for month in event_months])  # one row per event
    table["running score"] = table["E - O"].cumsum()  # score so far, in events
    table["running variance"] = table["variance"].cumsum()  # variance so far, in events squared
    return table  # the worked table


first = inspect_event(PEOPLE, 1)  # the event at month 1, piece by piece
for name, value in first.items():  # print each piece on its own line
    print(f"{name:>15}: {value}")  # name and value
HAND = logrank_by_hand(PEOPLE)  # the whole test
display(HAND)  # show the worked table
SCORE = HAND["E - O"].sum()  # total score, in events
VARIANCE = HAND["variance"].sum()  # total variance, in events squared
Z_FOUR = SCORE / np.sqrt(VARIANCE)  # standardized score
print(f"Four people: score E - O = {SCORE:.3f} events; variance = {VARIANCE:.3f} events squared; SD = {np.sqrt(VARIANCE):.3f} events; Z = {Z_FOUR:.3f}")  # the hand values
if CHECK:  # stop if the code and the hand calculation disagree
    assert abs(SCORE - 1.0) < 1e-9 and abs(VARIANCE - 0.5) < 1e-9, "by hand: score 1.0 and variance 0.5"  # the hand values
    assert abs(Z_FOUR - 1.414) < 0.0005, "by hand: Z = 1 / sqrt(0.5) = 1.414"  # the hand value

# %% [markdown]
# **What it shows.** The code gives the hand values: score 1.0, variance 0.50, Z = 1.41. With four people this Z
# means little (two events cannot prove anything); the example only shows the arithmetic.
#
# **Controlled edit 1: change one censoring time.** Suppose B is censored at month 4, not month 2. **Predict before
# you run the next cell:** which row of the table changes, and does the score go up or down?

# %%
EDIT_B = PEOPLE.copy()  # a copy of the records, so the original stays as it is
EDIT_B.loc[EDIT_B.person == "B", "month"] = 4  # B is now followed to month 4
HAND_B = logrank_by_hand(EDIT_B)  # the test again
display(HAND_B)  # the worked table after the edit
print(f"B censored at month 4: score = {HAND_B['E - O'].sum():.4f} (7/6 = {7 / 6:.4f}); variance = {HAND_B['variance'].sum():.4f} (17/36 = {17 / 36:.4f})")  # against the hand values
if CHECK:  # stop if the code and the hand calculation disagree
    assert abs(HAND_B["E - O"].sum() - 7 / 6) < 1e-9 and abs(HAND_B["variance"].sum() - 17 / 36) < 1e-9, "by hand: 7/6 and 17/36"  # hand values

# %% [markdown]
# **Answer.** Month 1 does not change: B was at risk then in both versions. Month 3 changes: the risk set is now B, C
# and D, so 2 of 3 are on obicetrapib and p = 2/3. The event is still C's (placebo), so E − O = 2/3 at month 3. The
# score becomes 1/2 + 2/3 = 7/6 and the variance 1/4 + 2/9 = 17/36. Following B for longer made the same two placebo
# events count as slightly stronger evidence, because more obicetrapib patients were at risk and still none had an
# event.
#
# **Controlled edit 2: change who has an event.** Now give the month-3 event to D (obicetrapib) and let C leave
# event-free. **Predict:** what happens to the score?

# %%
EDIT_D = PEOPLE.copy()  # a fresh copy of the original records
EDIT_D.loc[EDIT_D.person == "C", "event"] = 0  # C is now censored at month 3
EDIT_D.loc[EDIT_D.person == "D", ["month", "event"]] = [3, 1]  # D has the event at month 3
HAND_D = logrank_by_hand(EDIT_D)  # the test again
display(HAND_D)  # the worked table after the edit
print(f"Event on obicetrapib at month 3: score = {HAND_D['E - O'].sum():.3f}; variance = {HAND_D['variance'].sum():.3f}")  # score 0.0
if CHECK:  # stop if the code and the hand calculation disagree
    assert abs(HAND_D["E - O"].sum()) < 1e-9, "one event in each arm at p = 0.5 gives a score of 0"  # +0.5 and -0.5

# %% [markdown]
# **Answer.** At month 3, E is still 0.5 but O is now 1, so E − O = −0.5. The total score is 0.5 − 0.5 = 0: one event
# in each arm, no evidence either way. A negative total would mean more events on obicetrapib than expected.
#
# **What Section 2 showed.** Each event adds "expected minus observed" obicetrapib events to a running score and
# p × (1 − p) to its variance. Z is the score divided by the square root of the variance.

# %% [markdown]
# ## Section 3. From a score to a p-value
#
# **The question.** How large must the score be before we stop believing in luck?
#
# **Why it matters.** PREVAIL's interim rule is a p-value from this test (step 10).
#
# **What we do.** Three things.
#
# 1. We write a fast version of the test, `logrank_score`, for trials with thousands of patients. It sorts the
#    patients by time and uses running totals in place of a loop. We check it against the by-hand version and against
#    the log-rank test of the SciPy library.
# 2. We simulate 2,000 trials **in which the drug does nothing**, once with 200 patients per trial and once with
#    2,000, and collect the score of each trial.
# 3. We compare the raw scores and the Z values of the two trial sizes.
#
# **Predict.** Under no effect, will a 2,000-patient trial have a wider or a narrower spread of raw scores than a
# 200-patient trial? And of Z?
#
# **Reading the fast function.** After sorting by time, the patient at position i has n − i people at risk (itself
# and everyone later). `np.cumsum(a[::-1])[::-1]` counts, for each position, the obicetrapib patients at that position
# or later: `[::-1]` reverses an array, `np.cumsum` takes a running total, and the second `[::-1]` reverses it back.

# %%
def logrank_score(time, event, arm):  # fast log-rank: time followed, event flag (1/0) and arm (1 = obicetrapib, 0 = placebo), one value per patient
    order = np.lexsort((1 - event, time))  # positions sorted by time; at equal times, events come before censorings
    e = event[order]  # event flags in time order
    a = arm[order]  # arms in time order
    at_risk = len(time) - np.arange(len(time))  # people at risk at each position: n, n-1, ..., 1
    share = np.cumsum(a[::-1])[::-1] / at_risk  # p at each position: obicetrapib patients at risk / all at risk
    score = np.sum(e * share) - np.sum(e * a)  # E - O: expected minus observed obicetrapib events, events only
    variance = np.sum(e * share * (1 - share))  # sum of p(1 - p) over the events
    return score, variance  # score in events; variance in events squared


four_time = PEOPLE.month.to_numpy(dtype=float)  # the four people's months as an array
four_event = PEOPLE.event.to_numpy()  # their event flags
four_arm = (PEOPLE.arm == "Obicetrapib").to_numpy().astype(int)  # their arms as 1 and 0
fast_score, fast_variance = logrank_score(four_time, four_event, four_arm)  # the fast version on the four people
print(f"Fast version on the four people: score {fast_score:.3f}, variance {fast_variance:.3f}")  # 1.000 and 0.500 again


def simulate_trial(n_patients, true_hr, rng):  # a small invented trial: returns time, event, arm for each patient
    arm = np.tile([1, 0], n_patients // 2)  # arms alternate: obicetrapib, placebo, obicetrapib, ...
    hazard = 0.10 * np.where(arm == 1, true_hr, 1.0)  # 10 events per 100 patient-years on placebo; times the HR on obicetrapib
    t_event = rng.exponential(1 / hazard)  # each patient's time to an event, in years
    t_leave = rng.uniform(1, 5, n_patients)  # each patient's time of leaving the trial event-free
    time = np.minimum(t_event, t_leave)  # what we observe: whichever comes first
    event = (t_event <= t_leave).astype(int)  # 1 if the event came first
    return time, event, arm  # the three columns of the record


check_rng = np.random.default_rng(TOY_SEED)  # generator for the checks
t_chk, e_chk, a_chk = simulate_trial(400, 0.7, check_rng)  # one invented trial of 400 patients
ours = logrank_score(t_chk, e_chk, a_chk)  # our score and variance
drug = stats.CensoredData(uncensored=t_chk[(a_chk == 1) & (e_chk == 1)], right=t_chk[(a_chk == 1) & (e_chk == 0)])  # obicetrapib arm in SciPy's form
placebo = stats.CensoredData(uncensored=t_chk[(a_chk == 0) & (e_chk == 1)], right=t_chk[(a_chk == 0) & (e_chk == 0)])  # placebo arm in SciPy's form
trusted = stats.logrank(drug, placebo)  # SciPy's log-rank test
print(f"400 patients: our Z = {ours[0] / np.sqrt(ours[1]):.4f}; SciPy's Z = {-trusted.statistic:.4f} (SciPy's sign is the other way round)")  # the two agree
if CHECK:  # stop if the versions disagree
    assert abs(fast_score - SCORE) < 1e-9 and abs(fast_variance - VARIANCE) < 1e-9, "fast and by-hand versions must agree"  # four people
    assert abs(ours[0] / np.sqrt(ours[1]) + trusted.statistic) < 1e-6, "our Z must equal SciPy's"  # trusted implementation

null_rng = np.random.default_rng(TOY_SEED + 1)  # generator for the no-effect trials
N_NULL = 2000  # number of simulated trials of each size
NULL = {}  # results by trial size
for n_patients in (200, 2000):  # a small and a large trial
    scores, z_values = [], []  # one score and one Z per simulated trial
    for _ in range(N_NULL):  # repeat the trial
        t_sim, e_sim, a_sim = simulate_trial(n_patients, 1.0, null_rng)  # true HR 1.0: the drug does nothing
        sc, va = logrank_score(t_sim, e_sim, a_sim)  # its score and variance
        scores.append(sc)  # keep the raw score
        z_values.append(sc / np.sqrt(va))  # keep the standardized score
    NULL[n_patients] = (np.array(scores), np.array(z_values))  # store both
    print(f"{n_patients:>5} patients, no effect: SD of the raw score {np.std(scores):.2f} events; SD of Z {np.std(z_values):.3f}; share with |Z| > 1.96: {np.mean(np.abs(z_values) > 1.96):.1%}")  # spread and false alarms
if CHECK:  # stop if a claim in the text fails
    assert NULL[2000][0].std() > 2.5 * NULL[200][0].std(), "raw scores spread more in the larger trial"  # about sqrt(10) = 3.2 times
    assert abs(NULL[200][1].std() - 1) < 0.06 and abs(NULL[2000][1].std() - 1) < 0.06, "Z has SD 1 at both sizes"  # standardized
    assert abs(np.mean(np.abs(NULL[2000][1]) > 1.96) - 0.05) < 0.015, "about 5% of no-effect trials have |Z| > 1.96"  # false-alarm share

# %%
fig, (ax_raw, ax_z) = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={"wspace": 0.12})  # two charts side by side
for n_patients, style in [(200, dict(color=NOTE, lw=1.4, ls="--")), (2000, dict(color=INK, lw=1.6))]:  # small trial dashed grey, large trial black
    scores, z_values = NULL[n_patients]  # this size's results
    ax_raw.hist(scores, bins=np.linspace(-30, 30, 41), histtype="step", density=True, **style)  # outline histogram of raw scores
    ax_z.hist(z_values, bins=np.linspace(-4, 4, 41), histtype="step", density=True, label=f"{n_patients:,} patients per trial", **style)  # outline histogram of Z
grid = np.linspace(-4, 4, 200)  # points for the Normal curve
ax_z.plot(grid, stats.norm.pdf(grid), color=GOLD, lw=2.0, zorder=0, label="Standard Normal curve")  # the curve both histograms follow
ax_z.axvline(1.96, color=INK, lw=0.8)  # one cutoff for every trial size
ax_z.axvline(-1.96, color=INK, lw=0.8)  # and its mirror image
ax_z.text(2.05, 0.43, "±1.96", fontsize=8, color=INK)  # label of the cutoff
ax_raw.set_xlabel("Raw score E − O (events)")  # x axis, left
ax_z.set_xlabel("Z = score / √variance")  # x axis, right
ax_raw.set_ylabel("Share of trials (density)")  # y axis
for ax in (ax_raw, ax_z):  # both charts
    ax.set_yticks([])  # the height itself is not read
    ax.grid(False)  # no gridlines
ax_z.set_ylim(0, 0.47)  # room for the cutoff label
ax_z.legend(loc="upper right", bbox_to_anchor=(1.0, -0.2), ncol=3, handlelength=1.6)  # which line is which, under the charts
ax_raw.set_title("If the drug does nothing, raw scores spread with trial size, but Z does not", loc="left")  # takeaway over both charts
fig.savefig(FIG_DIR / "fig02_null_scores.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_null_scores.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** Scores of 2,000 simulated trials in which the drug does nothing, for trials of 200 patients (dashed
# grey) and 2,000 patients (black). Left: the raw score E − O in events. Right: the standardized score Z, with the
# standard Normal curve (gold) and the cutoff ±1.96. Simulation; invented trials, not PREVAIL. Source: Section 3.
#
# **What it shows.** The raw score of the larger trial spreads about three times as widely, because more events add
# more variance. A cutoff in raw events would have to change with every trial. Dividing by the square root of the
# variance removes this: Z follows the same standard Normal curve at both sizes, and about 5% of the no-effect trials
# land beyond ±1.96 by luck alone. So one table of cutoffs works for every trial: 1.96 for a two-sided p of 0.05, and
# 2.576 for 0.01.
#
# **The p-value.** For an observed Z, the two-sided p-value is the share of the no-effect curve that lies at least
# that far from 0, on both sides (step 00, Section 4.5).
#
# **What Section 3 showed.** Standardizing the score makes every trial comparable. If the drug does nothing, Z follows
# the standard Normal curve, so a p-value is an area under that curve.

# %% [markdown]
# ## Section 4. From the score to a hazard ratio and its uncertainty
#
# **The question.** How does the same score give an estimate of the hazard ratio, and how noisy is it for D events?
#
# **Why it matters.** The forecast never simulates 9,541 patients per world. It uses one line: Z ≈ −ln(HR) × √D / 2
# plus noise. This section shows where that line comes from.
#
# **What we do.** Call the total score U and the total variance V.
#
# - **The estimate.** The estimated log hazard ratio is about −U / V. (U counts events "saved" on obicetrapib; V is
#   how much evidence the events carry. The minus sign: a positive score means a hazard ratio below 1.)
# - **Its noise.** The standard error of that estimate is 1 / √V. V is also called the **information**: more
#   information, less noise.
# - **Why V ≈ D / 4.** With two equal arms and a modest effect, about half of the people at risk are on obicetrapib at
#   every event, so each event adds p × (1 − p) ≈ 1/2 × 1/2 = 1/4. With D events, V ≈ D / 4.
# - **So** SE = 1 / √(D / 4) = **2 / √D**, and Z = −ln(HR) / SE = **−ln(HR) × √D / 2**.
#
# **Toy example.** With D = 100 events the standard error of ln(HR) is 0.20; with 1,200 events it is 0.058.

# %%
for toy_D in (100, 1200):  # two event counts
    print(f"D = {toy_D}: standard error of ln(HR) = 2 / sqrt(D) = {2 / np.sqrt(toy_D):.3f}")  # the formula

hr_rng = np.random.default_rng(TOY_SEED + 2)  # generator for this example
t_one, e_one, a_one = simulate_trial(4000, 0.75, hr_rng)  # one invented trial with a true HR of 0.75
U, V = logrank_score(t_one, e_one, a_one)  # its score and variance
D_one = int(e_one.sum())  # its number of events
log_hr_estimate = -U / V  # estimated ln(HR)
se_estimate = 1 / np.sqrt(V)  # its standard error
low, high = np.exp(log_hr_estimate - 1.96 * se_estimate), np.exp(log_hr_estimate + 1.96 * se_estimate)  # 95% confidence interval
print(f"Events D = {D_one}; score U = {U:.1f}; variance V = {V:.1f}; D / 4 = {D_one / 4:.1f}")  # V is close to D / 4
print(f"Estimated HR = exp(-U / V) = {np.exp(log_hr_estimate):.3f} (95% CI {low:.3f} to {high:.3f}); true HR 0.75")  # the estimate
print(f"SE from V: {se_estimate:.4f}; from the shortcut 2 / sqrt(D): {2 / np.sqrt(D_one):.4f}")  # the two agree
if CHECK:  # stop if a claim in the text fails
    assert abs(V / (D_one / 4) - 1) < 0.02, "V should be within 2% of D / 4"  # balanced risk sets
    assert low < 0.75 < high, "the 95% interval should contain the true HR in this example"  # sanity check

# %% [markdown]
# **What it shows.** In an invented trial of 4,000 patients, the variance V is within 2% of D / 4, and the estimate
# −U / V recovers the true hazard ratio within its 95% interval. A Cox model, the usual way to estimate a hazard ratio,
# starts from this same score and variance; with one treatment variable and no ties its test of "no effect" is the
# log-rank test.
#
# **Limits of the shortcut.** It assumes two equal arms, a modest effect, and an effect that is the same over time
# (proportional hazards). PREVAIL has two equal arms and a modest effect. Its effect is *not* the same over time (no
# benefit in the first six months, step 06); the forecast handles that by averaging the log HR over when the events
# happen. Two events at exactly the same time (ties) need a small correction that this step does not use; with times
# measured in days and thousands of patients the correction is negligible.
#
# **What Section 4 showed.** The score U and its variance V give an estimated log HR of −U / V with standard error
# 1 / √V. With equal arms V ≈ D / 4, so the standard error is 2 / √D.

# %% [markdown]
# ## Section 5. The same test on a PREVAIL-sized trial
#
# **The question.** Does the shortcut Z ≈ −ln(HR) × √D / 2 + noise hold for a trial like PREVAIL?
#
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

score, variance = logrank_score(t_obs, had_event, arm)  # the same test as for the four people, on 9,541 patients
Z = score / np.sqrt(variance)  # standardized score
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
fig.savefig(FIG_DIR / "fig03_simulated_trial_km.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig03_simulated_trial_km.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 3.** In one simulated PREVAIL-sized trial with a true HR of 0.85, the curves separate slowly. Kaplan-Meier
# cumulative incidence of a first MACE-4 event, placebo (plum) and obicetrapib (teal), for 9,541 simulated patients
# censored on 1 December 2026. Numbers under the axis are patients still at risk at each year. One random draw; a
# demonstration of the test, not a forecast. Source: simulation in Section 5; hazards from step 01.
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
    sc, va = logrank_score(t_o, ev, arm)  # score and variance of this trial
    z_rep.append(sc / np.sqrt(va))  # its Z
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
fig.savefig(FIG_DIR / "fig04_shortcut_check.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig04_shortcut_check.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 4.** The shortcut Z ≈ −ln(HR) × √D / 2 + Normal noise describes the full patient-level test. Grey bars:
# log-rank Z of 400 simulated PREVAIL-sized trials (9,541 patients each, true HR 0.85, censoring on 1 December 2026).
# Black curve: a Normal distribution centred on the shortcut's expected Z, with standard deviation 1. Simulation; a
# check of the method, not a forecast. Source: simulation in Section 5; hazards from step 01.
#
# **What it shows.** The full patient-level log-rank test and the shortcut agree: the noise around the shortcut's
# expected Z has a mean near 0 and a standard deviation near 1. So the later steps use Z ≈ −ln(HR) × √D / 2 + noise,
# with noise from a standard Normal distribution, and never need to simulate 9,541 patients per world.
#
# **For the base case.** With 1,200 interim MACE-4 events (step 01), the standard error of the observed log HR is
# 2/√1,200 = 0.058. A true HR of 0.80 then gives an expected Z of −ln(0.80) × √1,200 / 2 = 3.86.
#
# **What Section 5 showed.** With D events, the test statistic is about −ln(HR) × √D / 2 plus noise of standard
# deviation 1. A simulated 9,541-patient trial confirms the shortcut.

# %%
SE_1200 = 2 / np.sqrt(VALUE["d4_interim"])  # standard error of the log HR with the base case's interim count
Z_080 = -np.log(0.80) * np.sqrt(VALUE["d4_interim"]) / 2  # expected Z at a true HR of 0.80
print(f"Base case interim: SE of log HR {SE_1200:.3f}; expected Z at HR 0.80: {Z_080:.2f}")  # 0.058 and 3.86
if CHECK:  # stop if a quoted number moves
    assert abs(SE_1200 - 0.058) < 0.0005 and abs(Z_080 - 3.86) < 0.005  # quoted above

# %% [markdown]
# ### Check yourself
#
# 1. At an event, 30 people are at risk and 12 are on obicetrapib. The event falls on placebo. What does this event add
#    to the score and to the variance?
#
# <details><summary>Answer</summary>
#
# p = 12 / 30 = 0.4. E − O = 0.4 − 0 = 0.4 events. Variance p × (1 − p) = 0.4 × 0.6 = 0.24.
#
# </details>
#
# 2. A patient moves abroad after two years without an event. Does the patient count in the test?
#
# <details><summary>Answer</summary>
#
# Yes, for two years. The patient is in the risk set of every event in those two years and in none after. The patient
# never counts as an event.
#
# </details>
#
# 3. A trial has 900 events. What is the standard error of ln(HR), and what Z do you expect if the true HR is 0.85?
#
# <details><summary>Answer</summary>
#
# SE = 2 / √900 = 0.067. Expected Z = −ln(0.85) × √900 / 2 = 0.1625 × 15 = 2.44, plus noise with a standard deviation
# of 1.
#
# </details>
#
# 4. Why does the forecast not need to simulate every patient?
#
# <details><summary>Answer</summary>
#
# Because Section 5 shows that the full patient-level test behaves like Z ≈ −ln(HR) × √D / 2 plus standard Normal
# noise. Drawing that one number per world gives the same answers.
#
# </details>
#
# ### Try one change
#
# Swap the arms of A and B: A (who has the first event) is now on obicetrapib and B on placebo. **Predict** the total
# score before you look. You can make the change in the table of Section 1 and run the step again; the next cell does
# it for you on a copy.

# %%
SWAP = PEOPLE.copy()  # a fresh copy of the records
SWAP.loc[SWAP.person == "A", "arm"] = "Obicetrapib"  # A, who has the first event, is now on obicetrapib
SWAP.loc[SWAP.person == "B", "arm"] = "Placebo"  # B is now on placebo, so the arms stay 2 and 2
HAND_SWAP = logrank_by_hand(SWAP)  # the test again
display(HAND_SWAP)  # the worked table
print(f"Score = {HAND_SWAP['E - O'].sum():.2f}; variance = {HAND_SWAP['variance'].sum():.2f}; Z = {HAND_SWAP['E - O'].sum() / np.sqrt(HAND_SWAP['variance'].sum()):.2f}")  # the result

# %% [markdown]
# **Answer.** At month 1, p is still 2/4 but the event is now on obicetrapib: E − O = 0.5 − 1 = −0.5. At month 3 the
# risk set is C (placebo) and D (obicetrapib), the event is C's: E − O = +0.5. The total is 0: one event in each arm.

# %% [markdown]
# ### What step 02 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("z_shortcut", "z = -ln(HR) x sqrt(D) / 2 + Normal noise", "formula", "standard result, checked by simulation", "Step 02", "same"),
    ("logrank_variance_ratio", round(float(variance / (D / 4)), 6), "simulated variance / (D / 4)", "modelled (simulation)", "Step 02", "same"),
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
# **What Step 02 showed.** The log-rank test adds, at each event, "expected minus observed" obicetrapib events (the
# score) and p × (1 − p) (its variance). With two equal arms the variance is about D / 4, so the test statistic is about
# −ln(HR) × √D / 2 plus standard Normal noise. With the base case's 1,200 interim events the standard error of the log HR is
# 0.058.
