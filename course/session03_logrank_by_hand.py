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
# # Session 3: The log-rank test by hand
#
# **PREVAIL teaching course, session 3 of 8 (2 hours).** Course version 1.1, 10 December 2026. The numbers come from the
# forecast of version v08 (frozen on 8 December 2026).
#
# **What you will be able to do after this session**
#
# 1. At each event, say which patients are at risk, what share of them are on obicetrapib, and how many obicetrapib
#    events you would **expect** if the drug did nothing.
# 2. Add the events up into a **score** (expected minus observed, in events), a **variance** (in events squared) and
#    a **Z** value (no unit), by hand and in code.
# 3. Predict which row of the table changes when one patient's record changes, and check it.
# 4. Build the distribution of Z when the drug does nothing (the **null distribution**), and turn an observed Z into a
#    **p-value**.
# 5. Read PREVAIL's interim bar (Z above 2.576) as "about 45 fewer obicetrapib events than expected".
#
# **Timetable**
#
# | Time | Part |
# |---|---|
# | 0:00-0:05 | Recap of Session 2 |
# | 0:05-0:20 | Part 1. The question and the idea |
# | 0:20-0:45 | Part 2. Two events by hand |
# | 0:45-1:05 | Part 3. The same in code, with an editable table |
# | 1:05-1:15 | Break |
# | 1:15-1:30 | Part 4. Change one record: which row moves? |
# | 1:30-1:50 | Part 5. If the drug does nothing: the null distribution and the p-value |
# | 1:50-2:00 | Part 6. PREVAIL's bar in events, and wrap-up |
#
# **Recap of Session 2.** A record is a time followed and an event flag. The risk set at a time is everyone still
# followed and event-free just before it. Censored patients stay in the risk set until their last month.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
from itertools import combinations  # all ways to choose items from a list
import json  # read the values that the forecast saved
import numpy as np  # arithmetic on whole lists of numbers at once
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the course font
from scipy import stats  # the Normal curve and a trusted log-rank test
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


print(f"Setup done. Sliders available: {HAVE_WIDGETS}.")  # confirm

# %% [markdown]
# ## Part 1. The question and the idea (15 minutes)
#
# **The question.** In our four patients, both events (A and C) were on placebo. Is that evidence that obicetrapib
# works, or could chance alone do it?
#
# **The idea, in one sentence.** If the drug does nothing, then at each event the patient who has it is like a name
# drawn at random from the risk set; so the chance that the event falls on an obicetrapib patient is the share of
# obicetrapib patients at risk at that moment.
#
# **Words and symbols used at each event**
#
# | Symbol | Meaning | Unit |
# |---|---|---|
# | n | patients at risk | patients |
# | n₁ | of them, on obicetrapib | patients |
# | p = n₁ / n | chance the event falls on obicetrapib, if the drug does nothing | none (a share) |
# | O | obicetrapib events actually seen at this event (0 or 1) | events |
# | E = p | obicetrapib events **expected** for one event, if the drug does nothing | events |
# | E − O | how many fewer obicetrapib events than expected | events |
# | V = p(1 − p) | variance of O for one event | events² |
#
# **Then add up over all events.** Score U = Σ(E − O), in events. Variance V = Σ p(1 − p), in events². The spread
# (standard deviation) of the score is √V, in events. **Z = U / √V** has no unit: it says how many spreads the score is
# from 0.
#
# **Why p(1 − p)?** One event is a draw that gives 1 (obicetrapib) with chance p and 0 with chance 1 − p. Its average is
# p, and its variance (the average squared distance from p) is p(1 − p). The next cell checks this by drawing many times.
#
# **Predict first.** For p = 0.5, what is p(1 − p)? For p = 0.9?

# %%
draw_rng = np.random.default_rng(VALUE["toy_seed"])  # the course's teaching seed (7)
for p in [0.5, 0.9]:  # two chances
    draws = (draw_rng.random(100_000) < p).astype(int)  # 100,000 draws of 0 or 1
    print(f"p = {p}: average of the draws {draws.mean():.3f} (p = {p}); variance {draws.var():.4f} (p(1 - p) = {p * (1 - p):.4f})")  # the two agree

# %% [markdown]
# **What Part 1 showed.** At each event we compare what happened (O) with what chance alone would give (E = p). A draw
# with chance p varies by p(1 − p). When p is near 0 or 1 there is little doubt where the event falls, so the variance
# is small.

# %% [markdown]
# ## Part 2. Two events by hand (25 minutes)
#
# **The four patients.**
#
# | Patient | Arm | Time followed (months) | Event |
# |---|---|---|---|
# | A | placebo | 1 | 1 |
# | B | obicetrapib | 2 | 0 (censored) |
# | C | placebo | 3 | 1 |
# | D | obicetrapib | 4 | 0 (censored) |
#
# **Event 1, month 1 (A).** Risk set: A, B, C, D, so n = 4, n₁ = 2 (B and D), p = 2/4 = 0.5. The event is on placebo,
# so O = 0. E = 0.5. E − O = +0.5 events. V = 0.5 × 0.5 = 0.25 events².
#
# **Event 2, month 3 (C).** A had an event and B was censored at month 2, so the risk set is C and D: n = 2, n₁ = 1,
# p = 0.5. O = 0, E = 0.5, E − O = +0.5 events, V = 0.25 events².
#
# **Totals.** U = 0.5 + 0.5 = **1.0 event** fewer on obicetrapib than expected. V = 0.25 + 0.25 = **0.5 events²**.
# √V = 0.707 events. **Z = 1.0 / 0.707 = 1.414.**
#
# **Plain words.** Obicetrapib had 1 event fewer than chance would give, and chance alone moves this count by about
# 0.7 events. So the result is 1.4 spreads from "no effect". Part 5 asks how often chance alone gives that much.
#
# ### Your turn 1
#
# Write the variance at event 2 if the risk set had been C, D **and** B (so n = 3, n₁ = 2). Use a fraction or a
# decimal.

# %%
my_answer_1 = None  # for example (2 / 3) * (1 - 2 / 3)

# %%
check("Your turn 1", my_answer_1, 2 / 9, tol=1e-3)  # p = 2/3, so p(1 - p) = 2/9 = 0.222

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# p = 2/3, so V = (2/3)(1/3) = 2/9 = 0.222 events². Part 4 uses exactly this case.
#
# </details>
#
# **What Part 2 showed.** By hand: score 1.0 event, variance 0.5 events², Z = 1.414. Every number came from a risk set.

# %% [markdown]
# ## Part 3. The same in code, with an editable table (20 minutes)
#
# Two functions. `inspect_event` builds one row: the risk set and its pieces at one event. `logrank_by_hand` builds one
# row per event and adds running totals. The code does exactly what you did by hand.

# %%
PEOPLE = pd.DataFrame({"person": ["A", "B", "C", "D"], "arm": ["Placebo", "Obicetrapib", "Placebo", "Obicetrapib"],  # names and arms
                       "month": [1, 2, 3, 4], "event": [1, 0, 1, 0]})  # times followed and event flags


def inspect_event(people, month):  # all pieces of the test at the event in this month
    at_risk = people[people.month >= month]  # the risk set: followed to this month or later
    event_now = people[(people.month == month) & (people.event == 1)]  # who has the event now
    n = len(at_risk)  # patients at risk
    n1 = int((at_risk.arm == "Obicetrapib").sum())  # of them, on obicetrapib
    p = n1 / n if n > 0 else 0.0  # chance the event falls on obicetrapib if the drug does nothing (0 if nobody is at risk)
    observed = int((event_now.arm == "Obicetrapib").sum())  # O: obicetrapib events seen now (0 or 1)
    return {"month": month, "event": " ".join(event_now.person),  # when, and who
            "at risk (obicetrapib)": " ".join(at_risk.person[at_risk.arm == "Obicetrapib"]),  # IDs at risk on obicetrapib
            "at risk (placebo)": " ".join(at_risk.person[at_risk.arm == "Placebo"]),  # IDs at risk on placebo
            "n": n, "n1": n1, "p": p, "O": observed, "E": p, "E - O": p - observed, "V": p * (1 - p)}  # the numbers


def logrank_by_hand(people):  # the whole test: one row per event, with running totals
    months = sorted(people.month[people.event == 1])  # months with an event, earliest first
    table = pd.DataFrame([inspect_event(people, m) for m in months])  # one row per event
    table["running score (events)"] = table["E - O"].cumsum()  # score so far
    table["running V (events²)"] = table["V"].cumsum()  # variance so far
    table["running Z"] = table["running score (events)"] / np.sqrt(table["running V (events²)"])  # Z so far
    return table  # the worked table


HAND = logrank_by_hand(PEOPLE)  # the four patients
display(HAND.round(3))  # the worked table
U, V = HAND["E - O"].sum(), HAND["V"].sum()  # score and variance
print(f"Score U = {U:.3f} events; variance V = {V:.3f} events²; spread √V = {np.sqrt(V):.3f} events; Z = U / √V = {U / np.sqrt(V):.3f}")  # the totals
if CHECK:  # course author's check
    assert abs(U - 1.0) < 1e-12 and abs(V - 0.5) < 1e-12 and abs(U / np.sqrt(V) - 1.414) < 0.0005  # the hand values

# %% [markdown]
# **The editable table and event selector.** Change any record. Pick an event month to see its pieces. The worked table
# and the running score update. Without sliders: change the numbers in the call `show_logrank(...)` and run again.

# %%
def show_logrank(selected_month=3, A_month=1, A_event=True, B_month=2, B_event=False, C_month=3, C_event=True, D_month=4, D_event=False):  # rebuild everything from the controls
    people = pd.DataFrame({"person": ["A", "B", "C", "D"], "arm": ["Placebo", "Obicetrapib", "Placebo", "Obicetrapib"],  # names and arms stay fixed
                           "month": [A_month, B_month, C_month, D_month], "event": [int(A_event), int(B_event), int(C_event), int(D_event)]})  # records from the controls
    if people.event.sum() == 0:  # no events at all
        print("No events: the test has nothing to count.")  # say so
        return None  # stop
    table = logrank_by_hand(people)  # the worked table
    display(table.round(3))  # show it
    row = inspect_event(people, selected_month)  # the selected month's pieces
    print(f"Month {selected_month}: at risk obicetrapib [{row['at risk (obicetrapib)']}], placebo [{row['at risk (placebo)']}]; "
          f"p = {row['n1']}/{row['n']} = {row['p']:.3f}; O = {row['O']}; E = {row['E']:.3f}; E - O = {row['E - O']:+.3f} events; V = {row['V']:.3f} events²"
          + ("" if row["event"] else "  (no event this month: these pieces are not added)"))  # the pieces in a sentence
    u, v = table["E - O"].sum(), table["V"].sum()  # totals
    print(f"Totals: U = {u:.3f} events, V = {v:.3f} events², Z = {u / np.sqrt(v) if v > 0 else float('nan'):.3f}")  # the result
    return round(u, 4), round(v, 4)  # score and variance


show_logrank()  # the plain-Python way: for example show_logrank(B_month=4)
if HAVE_WIDGETS:  # the slider way
    m = dict(min=1, max=6)  # times can be 1 to 6 months
    widgets.interact(show_logrank, selected_month=widgets.IntSlider(value=3, **m, description="event month"),  # the event selector
                     A_month=widgets.IntSlider(value=1, **m), A_event=widgets.Checkbox(value=True, description="A event"),  # A
                     B_month=widgets.IntSlider(value=2, **m), B_event=widgets.Checkbox(value=False, description="B event"),  # B
                     C_month=widgets.IntSlider(value=3, **m), C_event=widgets.Checkbox(value=True, description="C event"),  # C
                     D_month=widgets.IntSlider(value=4, **m), D_event=widgets.Checkbox(value=False, description="D event"));  # D

# %% [markdown]
# **What Part 3 showed.** The code builds the same rows as your hand calculation: the patient IDs at risk by arm, p, O,
# E, E − O, V, and the running score and Z.
#
# **Break: 10 minutes.**

# %% [markdown]
# ## Part 4. Change one record: which row moves? (15 minutes)
#
# **The change.** B is now followed to month 4 instead of month 2 (still censored).
#
# **Predict first.** Which row of the worked table changes: the month-1 row, the month-3 row, or both? Write it down.
#
# **By hand.** The month-1 row does not change: B was already at risk at month 1. The month-3 row changes: B is now at
# risk at month 3, so the risk set is B, C, D, n = 3, n₁ = 2, p = 2/3. E = 2/3, O = 0, E − O = 2/3, V = 2/9.
# Totals: U = 1/2 + 2/3 = **7/6 = 1.167 events**; V = 1/4 + 2/9 = **17/36 = 0.472 events²**; Z = 1.167 / 0.687 =
# **1.698**.
#
# **Why Z went up.** At month 3 there were now more obicetrapib patients at risk, so an event on placebo was less
# likely by chance (1/3 instead of 1/2). Seeing it anyway is stronger evidence.

# %%
EDIT_B = PEOPLE.copy()  # a copy, so the original stays as it is
EDIT_B.loc[EDIT_B.person == "B", "month"] = 4  # B followed to month 4
HAND_B = logrank_by_hand(EDIT_B)  # the test again
display(HAND_B.round(3))  # compare with the table in Part 3: only the month-3 row changed
u_b, v_b = HAND_B["E - O"].sum(), HAND_B["V"].sum()  # new totals
print(f"U = {u_b:.4f} (7/6 = {7 / 6:.4f}); V = {v_b:.4f} (17/36 = {17 / 36:.4f}); Z = {u_b / np.sqrt(v_b):.3f}")  # against the hand values
if CHECK:  # course author's check
    assert abs(u_b - 7 / 6) < 1e-12 and abs(v_b - 17 / 36) < 1e-12 and abs(u_b / np.sqrt(v_b) - 1.698) < 0.0005  # the hand values
    assert HAND_B.iloc[0].equals(HAND.iloc[0]) or (HAND_B.iloc[0, :11] == HAND.iloc[0, :11]).all()  # the month-1 row did not change

# %% [markdown]
# ### Your turn 2
#
# A second change, from the original records: C is censored at month 3 (no event) and D has an event at month 3.
# **Predict first:** what is the total score U? Then check it with `show_logrank(C_event=False, D_month=3, D_event=True)`
# or with the controls.

# %%
my_answer_2 = None  # the total score U, a number

# %%
check("Your turn 2", my_answer_2, 0.0, tol=1e-6)  # +0.5 at month 1 and -0.5 at month 3

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# U = 0. Month 1: A (placebo) has the event, E − O = +0.5. Month 3: the risk set is C and D, p = 0.5, and the event is on
# obicetrapib (D), so O = 1 and E − O = 0.5 − 1 = −0.5. One event in each arm, each as likely as the other: no evidence
# either way.
#
# </details>
#
# **What Part 4 showed.** Changing one record changes only the rows whose risk sets it enters. You can predict the
# change from the risk sets alone.

# %% [markdown]
# ## Part 5. If the drug does nothing: the null distribution and the p-value (20 minutes)
#
# **The question.** How often would chance alone give a Z of 1.414 or more?
#
# **The idea.** If the drug does nothing, the arm labels are just labels: any 2 of the 4 patients could have been the
# obicetrapib pair, each with the same chance. There are 6 ways to choose 2 of 4. We keep the times and events, try all
# 6 labellings, and compute Z for each. This list is the **null distribution** for these four records.
#
# **Predict first.** Of the 6 labellings, how many give a Z of 1.414 or more?

# %%
rows = []  # one row per labelling
for pair in combinations(["A", "B", "C", "D"], 2):  # every way to choose the 2 obicetrapib patients
    relabelled = PEOPLE.assign(arm=np.where(PEOPLE.person.isin(pair), "Obicetrapib", "Placebo"))  # same times and events, new arms
    t = logrank_by_hand(relabelled)  # the test
    u, v = t["E - O"].sum(), t["V"].sum()  # score and variance
    rows.append({"obicetrapib pair": "".join(pair), "U (events)": u, "V (events²)": v, "Z": u / np.sqrt(v)})  # one row
NULL4 = pd.DataFrame(rows)  # the null distribution of the four records
display(NULL4.round(3))  # all 6 labellings; BD is the real one
p_exact = (NULL4.Z >= 1.414 - 1e-9).mean()  # share of labellings at least as extreme as the real one
print(f"Labellings with Z >= 1.414: {int((NULL4.Z >= 1.414 - 1e-9).sum())} of 6, so the exact one-sided p-value is {p_exact:.3f}")  # the p-value
if CHECK:  # course author's check
    assert int((NULL4.Z >= 1.414 - 1e-9).sum()) == 1 and abs(p_exact - 1 / 6) < 1e-12  # only the real labelling: p = 1/6

# %% [markdown]
# **What it shows.** Only the real labelling (B and D on obicetrapib) gives Z = 1.414, so the exact one-sided p-value is
# 1/6 = 0.167. With four patients nothing can be shown: even the most extreme result happens 1 time in 6 by chance.
#
# **A bigger trial.** Now 600 patients, half on each arm, and a drug that does **nothing** (hazard ratio 1). We run 4,000
# such trials and compute Z in each with a fast version of the same calculation (explained below). If the theory is
# right, the Zs follow the **standard Normal curve**: centred on 0, with a spread of 1.

# %%
def logrank_score(time, event, arm):  # fast log-rank for many patients: arm is 1 = obicetrapib, 0 = placebo
    order = np.lexsort((1 - event, time))  # sort by time; at equal times, events before censorings
    e, a = event[order], arm[order]  # event flags and arms in time order
    n_at_risk = len(time) - np.arange(len(time))  # at the k-th position in time order, n - k patients are still at risk
    p = np.cumsum(a[::-1])[::-1] / n_at_risk  # share on obicetrapib among those at risk (count from the end backwards)
    score = np.sum(e * p) - np.sum(e * a)  # E - O, added over the events only (e is 0 for censorings)
    variance = np.sum(e * p * (1 - p))  # p(1 - p), added over the events only
    return score, variance  # events and events squared


def simulate_trial(n_patients, true_hr, rng):  # an invented trial: time, event and arm for each patient
    arm = np.tile([1, 0], n_patients // 2)  # half obicetrapib (1), half placebo (0)
    hazard = 0.10 * np.where(arm == 1, true_hr, 1.0)  # 10 events per 100 patient-years on placebo; times the HR on obicetrapib
    t_event = rng.exponential(1 / hazard)  # time to an event
    t_cut = rng.uniform(1, 5, n_patients)  # time of censoring
    return np.minimum(t_event, t_cut), (t_event <= t_cut).astype(int), arm  # what we observe


fast_u, fast_v = logrank_score(PEOPLE.month.to_numpy(float), PEOPLE.event.to_numpy(), (PEOPLE.arm == "Obicetrapib").to_numpy().astype(int))  # the four patients again
print(f"Fast version on the four patients: U = {fast_u:.3f}, V = {fast_v:.3f}")  # 1.000 and 0.500
null_rng = np.random.default_rng(VALUE["toy_seed"] + 1)  # a generator for the no-effect trials
null_z = []  # one Z per trial
for _ in range(4000):  # 4,000 trials (a fast teaching run)
    t, e, a = simulate_trial(600, 1.0, null_rng)  # a trial where the drug does nothing
    u, v = logrank_score(t, e, a)  # its score and variance
    null_z.append(u / np.sqrt(v))  # its Z
null_z = np.array(null_z)  # as an array
print(f"4,000 no-effect trials: mean Z {null_z.mean():+.3f} (theory 0), spread {null_z.std():.3f} (theory 1), share above 1.96: {(null_z > 1.96).mean():.4f} (theory 0.025)")  # check the theory
t_chk, e_chk, a_chk = simulate_trial(400, 0.7, np.random.default_rng(VALUE["toy_seed"]))  # one trial with an effect
ours = logrank_score(t_chk, e_chk, a_chk)  # our version
scipy_result = stats.logrank(stats.CensoredData(uncensored=t_chk[(a_chk == 1) & (e_chk == 1)], right=t_chk[(a_chk == 1) & (e_chk == 0)]),  # obicetrapib arm in SciPy's form
                             stats.CensoredData(uncensored=t_chk[(a_chk == 0) & (e_chk == 1)], right=t_chk[(a_chk == 0) & (e_chk == 0)]))  # placebo arm
print(f"One trial of 400 patients: our Z = {ours[0] / np.sqrt(ours[1]):.4f}; SciPy's Z = {-scipy_result.statistic:.4f} (SciPy uses the opposite sign)")  # the two agree
if CHECK:  # course author's check
    assert abs(fast_u - 1) < 1e-12 and abs(fast_v - 0.5) < 1e-12 and abs(null_z.mean()) < 0.05 and abs(null_z.std() - 1) < 0.05  # theory holds
    assert abs(ours[0] / np.sqrt(ours[1]) + scipy_result.statistic) < 1e-6  # the same as SciPy's trusted test

# %% [markdown]
# **How the fast version works.** Sort the patients by time. At the k-th patient in that order, everyone from k onwards
# is still at risk. Counting the obicetrapib patients from the end backwards (`cumsum` of the reversed list) gives n₁
# at every position at once. Multiplying by the event flag keeps only the positions with an event. It is the same sum
# as the table, without the loop.

# %%
x = np.linspace(-4, 4, 200)  # values of Z for the curve
fig, ax = plt.subplots(figsize=(6.5, 3.2))  # one chart
ax.hist(null_z, bins=np.arange(-4, 4.01, 0.2), density=True, color=GREY, ec="white", lw=0.4, label="4,000 no-effect trials")  # the simulated Zs
ax.plot(x, stats.norm.pdf(x), color=INK, lw=1.4, label="standard Normal curve")  # the theory
ax.axvline(1.414, color=TEAL, lw=1.4)  # the four-patient Z
ax.axvline(VALUE["z4_interim_bar"], color=GOLD, lw=1.6)  # PREVAIL's interim bar for MACE-4
ax.text(1.5, 0.36, "Z = 1.414\n(four patients)", fontsize=8)  # label
ax.text(2.63, 0.2, "PREVAIL's interim\nbar: 2.576", fontsize=8)  # label
ax.set_xlabel("Z (score divided by its spread)")  # x axis
ax.set_ylabel("Density")  # y axis
ax.legend(loc="upper left")  # which is which
ax.set_title("With no effect, Z follows the standard Normal curve: 1.414 is common, 2.576 is rare")  # takeaway
plt.show()  # draw it
p_one = stats.norm.sf(1.414)  # one-sided p-value: area to the right of 1.414
p_two = 2 * stats.norm.sf(1.414)  # two-sided p-value: both tails
p_bar = 2 * stats.norm.sf(VALUE["z4_interim_bar"])  # two-sided p-value at PREVAIL's interim bar
print(f"Z = 1.414: one-sided p = {p_one:.3f}, two-sided p = {p_two:.3f}. PREVAIL's bar Z = {VALUE['z4_interim_bar']:.3f}: two-sided p = {p_bar:.4f}")  # the p-values
if CHECK:  # course author's check
    assert abs(p_one - 0.079) < 0.0005 and abs(p_two - 0.157) < 0.0005 and abs(p_bar - 0.01) < 1e-6  # quoted below

# %% [markdown]
# **The p-value.** The share of no-effect trials that give a Z at least as large as the one observed. With many
# patients we read it off the Normal curve: `stats.norm.sf(z)` is the area to the right of z. **One-sided** counts only
# results in the drug's favour; **two-sided** counts both tails (a harmful drug too), so it is twice as large.
#
# - Z = 1.414: one-sided p = 0.079, two-sided p = 0.157. (The four-patient exact value was 0.167: four patients are too
#   few for the Normal curve to be exact.)
# - PREVAIL's interim bar for MACE-4 is Z above **2.576**: a two-sided p-value below **0.01**.
#
# **What a p-value is not.** It is not the chance that the drug does nothing. It is the chance of a result this strong
# **if** the drug did nothing. Session 8 shows how to get "the chance that the drug works", and what extra it needs.
#
# **What Part 5 showed.** If the drug does nothing, Z follows the standard Normal curve. A p-value is the area beyond
# the observed Z. A bar of 2.576 means that a drug that does nothing crosses it only 0.5% of the time in its favour.

# %% [markdown]
# ## Part 6. PREVAIL's bar in events, and wrap-up (10 minutes)
#
# **The question.** In events, what does "Z above 2.576 with 1,200 events" mean?
#
# **By hand.** With equal arms and a small effect, p is close to 0.5 at every event, so each event adds about
# 0.5 × 0.5 = 0.25 events² to the variance. With 1,200 events, V ≈ 1,200 / 4 = 300 events², and √V ≈ 17.3 events.
# Z > 2.576 needs a score U > 2.576 × 17.3 = **44.6 events**: about 45 fewer obicetrapib events than chance would put
# there, out of about 600 expected.

# %%
d4 = VALUE["d4_interim"]  # 1,200 MACE-4 events at the interim
v_interim = d4 / 4  # variance, events squared: each event adds about 0.25
u_needed = VALUE["z4_interim_bar"] * np.sqrt(v_interim)  # score needed to cross the bar, in events
print(f"V = {v_interim:.0f} events²; spread √V = {np.sqrt(v_interim):.1f} events; score needed = {u_needed:.1f} fewer obicetrapib events than expected")  # the bar in events
if CHECK:  # course author's check
    assert v_interim == 300 and abs(np.sqrt(v_interim) - 17.3) < 0.05 and abs(u_needed - 44.6) < 0.05  # quoted above
    assert abs(VALUE["z_final_bar"] * np.sqrt(VALUE["d4_final"] / 4) - 38.6) < 0.05  # Your turn 3's answer

# %% [markdown]
# ### Your turn 3
#
# At the final analysis (1,530 events) the MACE-4 bar is Z above 1.971. How many fewer obicetrapib events than
# expected does that need? One decimal place.

# %%
my_answer_3 = None  # for example 1.971 * np.sqrt(1530 / 4)

# %%
check("Your turn 3", my_answer_3, VALUE["z_final_bar"] * np.sqrt(VALUE["d4_final"] / 4), tol=0.06)  # about 38.6 events

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# 1.971 × √(1,530 / 4) = 1.971 × 19.56 = 38.6 events. The final bar is lower (Session 5 explains why), and the spread is
# larger, so fewer extra events are needed than at the interim.
#
# </details>
#
# ### Check yourself
#
# 1. At an event, 3 of the 5 patients at risk are on obicetrapib. What are E and V for that event?
# 2. The score is positive. What does that mean in words?
# 3. Why does Z have no unit?
# 4. A p-value of 0.01: what is it the chance of?
# 5. Why can four patients never give a convincing result, however the events fall?
#
# <details><summary>Show the answers</summary>
#
# 1. p = 3/5 = 0.6, so E = 0.6 events and V = 0.6 × 0.4 = 0.24 events².
# 2. Fewer events on obicetrapib than chance would give, if the drug did nothing.
# 3. The score (events) is divided by its spread (events), so the units cancel.
# 4. The chance of a result at least this strong if the drug did nothing. Not the chance that the drug does nothing.
# 5. There are only 6 ways to label them, so the smallest possible p-value is 1/6.
#
# </details>
#
# **Words from this session.** *Expected (E)*: obicetrapib events chance alone would give. *Score (U)*: E − O added over
# events. *Variance (V)*: p(1 − p) added over events. *Z*: U / √V. *Null distribution*: the results a do-nothing drug
# gives. *p-value*: the share of the null distribution at least as extreme as the result.
#
# **What Session 3 showed.** The log-rank test is built event by event from the risk set: expected minus observed
# obicetrapib events, divided by the spread that chance gives. If the drug does nothing, Z follows the standard Normal
# curve, which turns Z into a p-value. PREVAIL's interim bar needs about 45 fewer obicetrapib events than chance would
# give among 1,200.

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
    "z4_interim_bar",
    "d4_final",
    "z_final_bar",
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
