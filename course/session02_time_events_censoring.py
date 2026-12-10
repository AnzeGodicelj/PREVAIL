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
# # Session 2: Time, events, censoring and dropout
#
# **PREVAIL teaching course, session 2 of 8 (2 hours).** Course version 1.1, 10 December 2026. The numbers come from the
# forecast of version v08 (frozen on 8 December 2026).
#
# **What you will be able to do after this session**
#
# 1. Read a patient's record as a line in time that ends with an event or a censoring.
# 2. Say who is **at risk** at any month, for any set of records (the risk set).
# 3. Turn events and follow-up time into a rate, and a rate into a chance of an event by time t.
# 4. Draw a Kaplan-Meier curve by hand and in code, and see why it handles censoring correctly.
# 5. Tell apart the two kinds of "dropout", compare PREVAIL's assumption with eight trials, and say what each kind
#    does to the forecast.
#
# **Timetable**
#
# | Time | Part |
# |---|---|
# | 0:00-0:05 | Recap of Session 1 |
# | 0:05-0:25 | Part 1. A patient's record in time |
# | 0:25-0:45 | Part 2. The risk set |
# | 0:45-1:05 | Part 3. Rates and the chance of an event |
# | 1:05-1:15 | Break |
# | 1:15-1:40 | Part 4. Kaplan-Meier: a survival curve that respects censoring |
# | 1:40-2:00 | Part 5. Two kinds of dropout, and wrap-up |
#
# **Recap of Session 1.** A list keeps values in order (from position 0); a loop repeats lines; True/False values add
# up to counts; a probability is a long-run share; randomization makes the arms alike.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read the values that the forecast saved
import numpy as np  # arithmetic on whole lists of numbers at once
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the course font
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
# ## Part 1. A patient's record in time (20 minutes)
#
# **The question.** What does the trial know about one patient at the moment of an analysis?
#
# Each patient has a start (the day of randomization) and is then followed. Follow-up stops for one of three reasons:
#
# 1. **A first MACE-4 event.** This is what the trial counts. After it, the patient no longer adds to the count of
#    first events.
# 2. **The analysis date.** The patient is still event-free on the day the data are cut. Patients who joined late have
#    been followed for less time. This is the most common reason in PREVAIL.
# 3. **Leaving early.** The patient withdraws consent, cannot be traced, or dies of something that is not a MACE-4
#    event.
#
# Reasons 2 and 3 are both called **censoring**: we know the patient was event-free up to a time, but not what came
# after. The record is two numbers: the **time followed** and an **event flag** (1 = event, 0 = censored).
#
# **Two clocks.** The calendar clock (dates) and the trial clock (time since each patient's own start). PREVAIL enrolled
# from March 2022 to April 2024. On 1 November 2026 a patient who joined in March 2022 has been followed about 4.6
# years; one who joined in April 2024, about 2.5 years. The analysis uses the trial clock.

# %%
PEOPLE = pd.DataFrame({  # the four patients of the course
    "person": ["A", "B", "C", "D"],  # names
    "arm": ["Placebo", "Obicetrapib", "Placebo", "Obicetrapib"],  # treatment arm
    "month": [1, 2, 3, 4],  # time followed, in months on the trial clock
    "event": [1, 0, 1, 0],  # 1 = first event at that time; 0 = censored at that time
})  # one row per patient
ARM_COLOUR = {"Placebo": PLUM, "Obicetrapib": TEAL}  # course colours: plum = placebo, teal = obicetrapib
display(PEOPLE)  # show the records
first_join, last_join = pd.Timestamp("2022-03-15"), pd.Timestamp("2024-04-15")  # first and last enrolment months (mid-month)
cut = pd.Timestamp("2026-11-01")  # an example analysis date
print(f"On {cut:%d %b %Y}: early joiner followed {(cut - first_join).days / 365.25:.1f} years; late joiner {(cut - last_join).days / 365.25:.1f} years")  # the two clocks

# %%
def draw_timeline(people, month_line=None, ax=None):  # one horizontal line per patient; a dashed line at month_line
    if ax is None:  # no chart given
        fig, ax = plt.subplots(figsize=(6.5, 2.6))  # make one
    for i, row in enumerate(people.itertuples()):  # one patient at a time
        y = len(people) - 1 - i  # first patient on top
        colour = ARM_COLOUR[row.arm]  # arm colour
        ax.plot([0, row.month], [y, y], color=colour, lw=2.2)  # time followed
        if row.event == 1:  # an event
            ax.plot(row.month, y, "o", color=colour, ms=9, mec="white", mew=1.0)  # filled circle
        else:  # censored
            ax.plot(row.month, y, "|", color=colour, ms=14, mew=2.2)  # upright tick
        ax.text(-0.15, y, f"{row.person}  {row.arm}", ha="right", va="center", fontsize=8)  # label
    if month_line is not None:  # a month to mark
        ax.axvline(month_line, color=NOTE, ls="--", lw=0.9)  # dashed line
    ax.set_xlim(-0.05, max(6, people.month.max()) + 0.3)  # x range
    ax.set_ylim(-0.6, len(people) - 0.4)  # y range
    ax.set_yticks([])  # names are written beside the lines
    ax.grid(axis="y", visible=False)  # no horizontal grid
    ax.spines["left"].set_visible(False)  # no left axis line
    ax.set_xlabel("Months since randomization (trial clock)")  # x axis
    return ax  # give the chart back


ax = draw_timeline(PEOPLE)  # draw the four patients
ax.set_title("Circle = first event; tick = censored (left event-free)")  # what the marks mean
plt.show()  # draw it

# %% [markdown]
# **What Part 1 showed.** A record is a time followed and an event flag. Censoring means "event-free up to here, then
# unknown". Most PREVAIL patients will be censored at the analysis date, because they joined at different times.

# %% [markdown]
# ## Part 2. The risk set (20 minutes)
#
# **The question.** At a given month, which patients could have an event? These patients form the **risk set**.
#
# **The rule.** A patient is at risk at month m if they are still followed and event-free just before m: their time
# followed is m or more. If an event and a censoring happen in the same month, the censored patient counts as at risk
# (we assume the censoring came just after the event). This is the usual convention.
#
# **Predict first.** At month 3, who is at risk: A, B, C, D? Write your answer on paper before you run the cell.
#
# **By hand.** Month 1: A, B, C and D (all followed 1 month or more). Month 3: C and D (A had an event at 1; B was
# censored at 2).

# %%
def at_risk(people, month):  # the risk set at a month
    return people[people.month >= month]  # everyone followed for this many months or more


for m in [1, 2, 3, 4]:  # each month
    rs = at_risk(PEOPLE, m)  # the risk set
    print(f"Month {m}: at risk {' '.join(rs.person)} | obicetrapib {(rs.arm == 'Obicetrapib').sum()}, placebo {(rs.arm == 'Placebo').sum()}")  # names and arms
if CHECK:  # course author's check
    assert list(at_risk(PEOPLE, 3).person) == ["C", "D"]  # quoted above

# %% [markdown]
# **The editable patient table and time selector.** Change any patient's time followed and event flag, and move the
# month. The chart and the risk set update. Without sliders: change the numbers in the call `show_risk_set(...)` and run
# the cell again.

# %%
def show_risk_set(month=3, A_month=1, A_event=True, B_month=2, B_event=False, C_month=3, C_event=True, D_month=4, D_event=False):  # rebuild the table from the controls
    people = pd.DataFrame({"person": ["A", "B", "C", "D"], "arm": ["Placebo", "Obicetrapib", "Placebo", "Obicetrapib"],  # names and arms stay fixed
                           "month": [A_month, B_month, C_month, D_month],  # times followed from the controls
                           "event": [int(A_event), int(B_event), int(C_event), int(D_event)]})  # event flags from the controls
    rs = at_risk(people, month)  # the risk set at the chosen month
    events_now = people[(people.month == month) & (people.event == 1)]  # events in the chosen month
    ax = draw_timeline(people, month_line=month)  # chart with the chosen month marked
    ax.set_title(f"Month {month}: at risk {' '.join(rs.person) or 'nobody'}; events now: {' '.join(events_now.person) or 'none'}")  # the answer
    plt.show()  # draw it
    return list(rs.person)  # the names at risk


print("At risk:", show_risk_set(month=3))  # the plain-Python way: change month=3, or add for example B_month=4, and run again
if HAVE_WIDGETS:  # the slider way
    months_slider = dict(min=1, max=6)  # time followed can be 1 to 6 months
    widgets.interact(show_risk_set, month=widgets.IntSlider(value=3, **months_slider, description="month"),  # the time selector
                     A_month=widgets.IntSlider(value=1, **months_slider), A_event=widgets.Checkbox(value=True, description="A event"),  # patient A
                     B_month=widgets.IntSlider(value=2, **months_slider), B_event=widgets.Checkbox(value=False, description="B event"),  # patient B
                     C_month=widgets.IntSlider(value=3, **months_slider), C_event=widgets.Checkbox(value=True, description="C event"),  # patient C
                     D_month=widgets.IntSlider(value=4, **months_slider), D_event=widgets.Checkbox(value=False, description="D event"));  # patient D

# %% [markdown]
# ### Your turn 1
#
# **Predict first**, then check with the controls: if B is followed to month 4 instead of month 2 (still censored),
# who is at risk at month 3? Write the names as a list of letters, for example `["C", "D"]`.

# %%
my_answer_1 = None  # for example ["B", "C", "D"]

# %%
check("Your turn 1", my_answer_1, ["B", "C", "D"])  # B is now still followed at month 3

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# `["B", "C", "D"]`. B is followed to month 4, so B is still at risk at month 3. In Session 3 this one change moves
# the log-rank score from 1 to 7/6.
#
# </details>
#
# **What Part 2 showed.** The risk set at a month is everyone still followed and event-free just before it. A
# censored patient leaves the risk set after their last month, but counts fully until then. This is how censored
# patients carry information.

# %% [markdown]
# ## Part 3. Rates and the chance of an event (20 minutes)
#
# **The question.** PREVAIL's blinded MACE-4 rate in year 1 was about 4.5 events per 100 patient-years (both arms,
# read off a company chart; ledger value `lambda1_per_py`). What share of patients have an event within 1 year? Within
# 3 years?
#
# **Predict first.** Is the 3-year share 3 × 4.5% = 13.5%, more, or less?
#
# **By hand.** A rate is events per unit of time **at risk**. If the rate λ (lambda) stays the same, the share still
# event-free after t years is e^(−λt) ("e" is the number 2.718...), so the share with an event is 1 − e^(−λt).
# For λ = 0.045: after 1 year 1 − e^(−0.045) = 4.40%; after 3 years 1 − e^(−0.135) = 12.6%. Less than 13.5%, because
# patients who already had a first event cannot have a first event again: the group at risk shrinks.
#
# **Notation.** λ = hazard (event rate) per patient-year. S(t) = e^(−λt) = the **survival** share, event-free at time
# t. F(t) = 1 − S(t) = the share with an event. In Python `np.exp(x)` is e to the power x.

# %%
lam = VALUE["lambda1_per_py"]  # 0.045 events per patient-year
for t in [1, 3]:  # one and three years
    print(f"t = {t}: 1 - exp(-{lam} x {t}) = {1 - np.exp(-lam * t):.4f}   (straight multiplication: {lam * t:.4f})")  # the two answers
if CHECK:  # course author's check
    assert abs(1 - np.exp(-lam) - 0.0440) < 0.0001 and abs(1 - np.exp(-3 * lam) - 0.126) < 0.0005  # 4.40% and 12.6%

# %% [markdown]
# **Where the 4.5 comes from.** It is read off a company chart of blinded data (both arms together), below; the next slide uses the same 4.5% event rate.

# %%
for shot in ["src_deck_blinded_rate.png", "src_invday_slide96_dropin.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 26 (BROADWAY and PREVAIL year-1 MACE-4 rates, blinded). Company statement; values read off a chart. (2) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 96 (event rates across trials; drop-in illustrated as 1% and a 4.5% event rate). Company statement.

# %%
def show_event_share(rate_per_100py=4.5, years=5.0):  # chart: share with an event against time, for one constant rate
    lam_ = rate_per_100py / 100  # rate per patient-year
    t = np.linspace(0, years, 200)  # times from 0 to `years`
    fig, ax = plt.subplots(figsize=(6.5, 3.0))  # one chart
    ax.plot(t, 100 * (1 - np.exp(-lam_ * t)), color=PLUM, lw=1.8, label="1 - exp(-rate x t): the right answer")  # the curve
    ax.plot(t, 100 * lam_ * t, color=NOTE, ls="--", lw=1.1, label="rate x t: too high, ignores who already had an event")  # the straight line
    ax.set_xlabel("Years since randomization")  # x axis
    ax.set_ylabel("Share with a first event (%)")  # y axis
    ax.legend(loc="upper left")  # which line is which
    ax.set_title(f"Rate {rate_per_100py} per 100 patient-years: {100 * (1 - np.exp(-lam_ * years)):.1f}% by year {years:g}")  # takeaway
    plt.show()  # draw it


show_event_share()  # the plain-Python way: try show_event_share(rate_per_100py=20)
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_event_share, rate_per_100py=widgets.FloatSlider(value=4.5, min=0.5, max=40, step=0.5), years=widgets.FloatSlider(value=5, min=1, max=10, step=0.5));  # move and watch the gap grow

# %% [markdown]
# **What it shows.** At low rates the two lines are close. At high rates, or over long times, straight multiplication
# is wrong. Try a rate of 20 per 100 patient-years.
#
# ### Your turn 2
#
# After year 1, PREVAIL's rate is lower than expected (company statement); the forecast's middle value is 3.6 per 100
# patient-years. What share of patients who are event-free at the start of year 2 have an event during year 2? Give a
# percentage with two decimal places (use `np.exp`).

# %%
my_answer_2 = None  # for example 100 * (1 - np.exp(-0.036))

# %%
check("Your turn 2", my_answer_2, 100 * (1 - np.exp(-0.036)), tol=0.006)  # 3.54%

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# `100 * (1 - np.exp(-0.036))` = 3.54%.
#
# </details>
#
# **What Part 3 showed.** A rate is events per patient-year at risk. With a constant rate λ, the share with an event by
# time t is 1 − e^(−λt), a little less than λ × t.
#
# **Break: 10 minutes.**

# %% [markdown]
# ## Part 4. Kaplan-Meier: a survival curve that respects censoring (25 minutes)
#
# **The question.** In a real trial, patients are followed for different times. How do we estimate the share still
# event-free at each time, when many patients were censored early?
#
# **The idea.** Go through the events in time order. At each event, the chance of getting past it is
# (people at risk − events) / (people at risk). The share event-free is the product of these chances. A censored
# patient simply leaves the risk set: they count as long as they were followed, no longer.
#
# **By hand, four patients (both arms together).**
#
# | Month | At risk | Events | Chance of getting past | Share event-free |
# |---|---|---|---|---|
# | 1 | 4 (A, B, C, D) | 1 (A) | 3/4 | 0.75 |
# | 2 | B is censored: no event, no change | | | 0.75 |
# | 3 | 2 (C, D) | 1 (C) | 1/2 | 0.75 × 1/2 = 0.375 |

# %%
def kaplan_meier(time, event):  # Kaplan-Meier table: one row per time with an event
    time, event = np.asarray(time, float), np.asarray(event, int)  # make sure both are arrays
    rows, share = [], 1.0  # the table rows; the share event-free starts at 1
    for t in np.unique(time[event == 1]):  # each distinct event time, earliest first
        n_at_risk = int((time >= t).sum())  # followed to t or later
        n_events = int(((time == t) & (event == 1)).sum())  # events at t
        share = share * (n_at_risk - n_events) / n_at_risk  # multiply by the chance of getting past t
        rows.append({"time": t, "at risk": n_at_risk, "events": n_events, "share event-free": share})  # one row
    return pd.DataFrame(rows)  # the table


KM_FOUR = kaplan_meier(PEOPLE.month, PEOPLE.event)  # the four patients
display(KM_FOUR)  # 0.75 then 0.375
if CHECK:  # course author's check
    assert list(KM_FOUR["share event-free"]) == [0.75, 0.375]  # the hand values

# %% [markdown]
# **Why not just count?** Now a bigger example where we know the right answer. We make 10,000 patients whose event times
# follow a constant rate of 4.5 per 100 patient-years. Some leave early (2% a year), and the rest are cut at an analysis
# date after 2.5 to 4.6 years of follow-up, like PREVAIL. The true share with an event by 4 years is
# 1 − e^(−0.045 × 4) = 16.47%. Many patients were cut before 4 years, so this is a hard test.
#
# We compare three ways to estimate it:
#
# 1. **Count and divide by everyone:** events by 4 years ÷ 10,000. This treats patients who left early as event-free
#    afterwards. Too low.
# 2. **Leave out the censored patients:** events ÷ patients who were not censored before 4 years. Closer, but it uses
#    only part of the data and is biased if leaving depends on risk.
# 3. **Kaplan-Meier.**
#
# **Predict first.** Which of the three is closest to 16.47%?

# %%
km_rng = np.random.default_rng(VALUE["toy_seed"])  # the course's teaching seed (7)
n_sim = 10000  # patients in the example
event_time = km_rng.exponential(1 / lam, n_sim)  # time to a first event, constant rate 0.045 a year
leave_time = km_rng.exponential(1 / VALUE["other_exit_per_py"], n_sim)  # time to leaving early, 2% a year
cut_time = km_rng.uniform(2.5, 4.6, n_sim)  # follow-up at the analysis date (joined at different times)
followed = np.minimum.reduce([event_time, leave_time, cut_time])  # follow-up ends at whichever comes first
had_event = (event_time <= followed).astype(int)  # 1 if the event came first
display(pd.DataFrame({"event time": event_time, "leave time": leave_time, "analysis cut": cut_time, "followed": followed, "event": had_event}).head(6).round(2))  # look at six single patients first
by_4 = (followed <= 4) & (had_event == 1)  # events within 4 years
way1 = by_4.sum() / n_sim  # 1. divide by everyone
way2 = by_4.sum() / ((followed > 4) | (had_event == 1)).sum()  # 2. leave out patients censored before 4 years
km = kaplan_meier(followed, had_event)  # 3. Kaplan-Meier
way3 = 1 - km.loc[km.time <= 4, "share event-free"].iloc[-1]  # share with an event by 4 years
truth = 1 - np.exp(-lam * 4)  # the right answer
print(f"Truth {100 * truth:.2f}% | 1. divide by everyone {100 * way1:.2f}% | 2. leave out censored {100 * way2:.2f}% | 3. Kaplan-Meier {100 * way3:.2f}%")  # compare
if CHECK:  # course author's check
    assert abs(truth - 0.1647) < 0.0001 and way1 < truth - 0.025 and abs(way3 - truth) < 0.01 and abs(way2 - truth) > abs(way3 - truth)  # Kaplan-Meier is the closest

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))  # one chart
ax.step(np.r_[0, km.time], 100 * (1 - np.r_[1, km["share event-free"]]), where="post", color=PLUM, lw=1.6, label="Kaplan-Meier from 10,000 simulated patients")  # the estimate
t_line = np.linspace(0, 4.6, 200)  # times for the true curve
ax.plot(t_line, 100 * (1 - np.exp(-lam * t_line)), color=INK, ls="--", lw=1.0, label="Truth: 1 - exp(-0.045 t)")  # the true curve
ax.set_xlabel("Years since randomization")  # x axis
ax.set_ylabel("Share with a first event (%)")  # y axis
ax.legend(loc="upper left")  # which line is which
ax.set_title("Kaplan-Meier follows the true curve although most patients were censored")  # takeaway
plt.show()  # draw it
print(f"Patients censored: {(had_event == 0).mean():.0%}")  # most patients never had an event

# %% [markdown]
# **What it shows.** Kaplan-Meier uses every patient for exactly as long as they were followed. Counting and dividing
# by everyone is far too low, because patients cut before 4 years are treated as if they could not have an event.
# Leaving out the censored patients throws away the information that they were event-free for a long time, so it is
# too high. In real trials Kaplan-Meier curves are drawn per arm, like the curves you saw in the trial
# papers.
#
# **What Part 4 showed.** Kaplan-Meier multiplies the chances of getting past each event, using the risk set at each
# event. That is the same risk set that the log-rank test uses in Session 3.

# %% [markdown]
# ## Part 5. Two kinds of dropout (20 minutes)
#
# **The question.** What dropout does the forecast assume, how does it compare with similar trials, and what does it
# do to the answer?
#
# **Two kinds, with different effects.**
#
# 1. **Leaving the trial** (withdrawal of consent, loss to follow-up, death from another cause). The patient is
#    censored. Fewer events are counted, so the trial takes longer to reach 1,200 events. **It moves the date of the
#    interim, not its result**, because the analysis happens at a count of events (Session 4 shows that precision
#    depends on events).
# 2. **Stopping the study drug but staying in the trial.** The patient is still counted in the obicetrapib arm
#    ("intention to treat"), but no longer gets its LDL-C lowering. **This dilutes the effect** and does change the
#    result.
#
# **What the forecast assumes.** (1) Leaving: 2% of patients a year (ledger `other_exit_per_py`, a model choice with
# no source). (2) Stopping the drug: no separate input. The forecast holds the LDL-C fall at 36.5% for the whole trial.
#
# **What eight trials report** (each paper's own words are in the screenshots below; "per year" is a rough figure:
# the share divided by the median follow-up, unless the paper gives a rate per year).

# %%
DROP = pd.DataFrame([  # from the trial papers; see the screenshots below for each number
    ("FOURIER", "evolocumab (injection)", 2.17, 12.5, "5.7 (paper)", "0.7% consent, <0.1% lost: 0.33 (paper)"),
    ("ODYSSEY OUTCOMES", "alirocumab (injection)", 2.8, 15.0, None, "not in this paragraph"),
    ("IMPROVE-IT", "ezetimibe (pill)", 6.0, 42.0, None, "91% of potential follow-up achieved"),
    ("CLEAR Outcomes", "bempedoic acid (pill)", 3.38, 30.4, None, "4.7% without complete follow-up; planned 1% a year"),
    ("VESALIUS-CV", "evolocumab (injection)", 4.6, None, "4.5 (paper)", "0.3 consent + 0.1 lost: 0.4 (paper)"),
    ("REVEAL", "anacetrapib (pill, CETP)", 4.1, 13.5, None, "0.1% consent + 0.1% lost (76 patients)"),
    ("ACCELERATE", "evacetrapib (pill, CETP)", 2.33, 17.9, None, "0.2% consent + 0.1% lost (40 patients)"),
    ("BROADWAY", "obicetrapib (pill, CETP)", 1.0, 11.5, None, "2.1% lost + 1.5% consent in 1 year"),
], columns=["trial", "drug", "median years", "stopped drug (%)", "stopped drug per year (%)", "left the trial"])  # one row per trial
DROP["stopped drug per year (%)"] = [p if p else f"{s / y:.1f} (rough)" for p, s, y in zip(DROP["stopped drug per year (%)"], DROP["stopped drug (%)"].fillna(0), DROP["median years"])]  # fill the rough yearly figures
display(DROP)  # the table
fourier_non_cv_death = 100 * ((444 + 426) - (251 + 240)) / 27564 / 2.17  # FOURIER Table 2: all deaths minus cardiovascular deaths, per year
print(f"FOURIER deaths not from cardiovascular causes: {fourier_non_cv_death:.2f}% a year (also ends follow-up for MACE-4)")  # about 0.6% a year
if CHECK:  # course author's check
    assert abs(fourier_non_cv_death - 0.63) < 0.01 and abs(12.5 / 2.17 - 5.76) < 0.01  # quoted below

# %% [markdown]
# Two rows combine both arms from the paper's numbers: ODYSSEY OUTCOMES (14.2% alirocumab, 15.8% placebo; 15.0% is
# their average), CLEAR Outcomes (29.1% and 31.7%), and ACCELERATE (17.0% and 18.8%). BROADWAY's 11.5% is both arms;
# the company's topline slide gives 11.1% for obicetrapib.

# %%
for shot in [f"src_{name}_dropout.png" for name in ["fourier", "odyssey", "improveit", "clear", "clear_plan", "vesalius", "reveal", "accelerate", "broadway"]] + ["src_fourier_tab2.png", "src_broadway_topline_disposition.png", "src_invday_slide97_dropouts.png"]:  # the papers' own words, then two tables and the company's statement
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) FOURIER. N Engl J Med 2017;376:1713-22, Results, page 1715. (2) ODYSSEY OUTCOMES.
# N Engl J Med 2018;379:2097-107, Results, page 2100. (3) IMPROVE-IT. N Engl J Med 2015;372:2387-97, Results, page
# 2391. (4) CLEAR Outcomes. N Engl J Med 2023;388:1353-64, Results, page 1357. (5) The same paper, Statistical
# Analysis, page 1355 (planned loss to follow-up). (6) VESALIUS-CV. N Engl J Med 2026;394:117-28, Results, page 120.
# (7) REVEAL. N Engl J Med 2017;377:1217-27, Results, page 1221. (8) ACCELERATE. N Engl J Med 2017;376:1933-42,
# Results, page 1936. (9) BROADWAY. N Engl J Med 2025;393:51-62, Results, page 54. All peer-reviewed. (10) FOURIER,
# Table 2, page 1718. (11) NewAmsterdam Pharma, BROADWAY topline results, 10 December 2024, slide 6. Company statement.
# (12) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 97 (PREVAIL drop-in and dropouts "in the low single digit
# percentages"). Company statement.
#
# **What it shows.**
#
# - **Leaving the trial:** in the large trials, withdrawal of consent plus loss to follow-up is about 0.1% to 0.4% a
#   year. Deaths from other causes add about 0.6% a year (FOURIER). So about 1% a year in total. **PREVAIL's 2% is on
#   the high (cautious) side.** BROADWAY lost 3.6% of patients this way in its single year; the company says PREVAIL's
#   dropouts are "in the low single digit percentages" (Investor Day, 5 August 2026, slide 97, shown above).
# - **Stopping the drug:** 3% to 9% a year (rough), and more in the first year: BROADWAY 11.5% in year 1. The pills
#   most like obicetrapib (bempedoic acid, ezetimibe, evacetrapib) are at the high end, 7% to 9% a year.
#
# **What each kind does to PREVAIL.** First, leaving. The next cell uses the forecast's model of event timing (the same
# as the forecast's step 01): patients join evenly from March 2022 to April 2024, 4.5 events per 100 patient-years in
# year 1 and 3.6 after, and a yearly leaving rate. It finds the day when 1,200 events are expected.

# %% [markdown]
# **Where the timing inputs come from.** The company's timeline shows PREVAIL starting in 2022 and finishing enrolment in 2024; the exact months used (March 2022 to April 2024) are from a company press release of 7 May 2026, which is not held as a document here. Slide 95 shows the blinded event rate trending lower after year 1, which is why the model uses a lower rate later (3.0, 3.6 or 4.2 per 100 patient-years: a model choice).

# %%
for shot in ["src_invday_slide136_timeline.png", "src_invday_slide95_cvot_rates.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 136 (pipeline timeline: PREVAIL initiation 2022, enrolment complete 2024, interim late 2026). Company statement; dates read off a chart. (2) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 95 (PREVAIL blinded rates and baseline: age, LDL-C, diabetes, earlier MI, against other trials). Company statement.

# %%
ENROL = pd.date_range(VALUE["enrolment_months"][0] + "-01", VALUE["enrolment_months"][1] + "-01", freq="MS") + pd.Timedelta(days=14)  # 26 mid-month enrolment dates, March 2022 to April 2024
DAYS = pd.date_range("2022-03-01", "2028-12-31", freq="D")  # every calendar day
T = np.clip((DAYS.values[:, None] - ENROL.values[None, :]) / np.timedelta64(1, "D") / 365.25, 0, None)  # years followed: rows = days, columns = enrolment months


def date_of_events(target=VALUE["d4_interim"], leave_per_year=VALUE["other_exit_per_py"], rate_year1=VALUE["lambda1_per_py"], rate_later=VALUE["lambda2_per_py"][1]):  # day on which `target` events are expected (defaults: 1,200 events, 2%, 4.5 and 3.6 per 100 patient-years)
    a1, a2 = rate_year1 + leave_per_year, rate_later + leave_per_year  # total rate of ending follow-up, year 1 and later
    year1 = rate_year1 / a1 * (1 - np.exp(-a1 * np.minimum(T, 1)))  # chance of a first event in year 1, allowing for leaving
    later = np.exp(-a1) * rate_later / a2 * (1 - np.exp(-a2 * np.clip(T - 1, 0, None)))  # chance of a first event after year 1
    expected = VALUE["n_patients"] / len(ENROL) * (year1 + later).sum(axis=1)  # expected events on each day: add over the 26 groups
    return DAYS[np.searchsorted(expected, target)]  # the first day with at least `target` events


for leave in [0.01, 0.02, 0.03]:  # three leaving rates
    print(f"Leaving {100 * leave:.0f}% a year: 1,200 events expected on {date_of_events(leave_per_year=leave):%d %b %Y}")  # the date
D_2PCT, D_1PCT = date_of_events(leave_per_year=0.02), date_of_events(leave_per_year=0.01)  # the forecast's value and the trials' typical value
if CHECK:  # course author's check
    assert D_2PCT == pd.Timestamp("2026-11-17") and (D_2PCT - D_1PCT).days == 26 and (date_of_events(leave_per_year=0.03) - D_2PCT).days == 28  # step 01's date; 26 and 28 days
print(f"1% instead of 2% a year brings the date forward by {(D_2PCT - D_1PCT).days} days")  # the difference

# %% [markdown]
# **Second, stopping the drug.** If a share p of patients stops the drug each year, the share still on the drug after t
# years is (1 − p)^t, and its average over T years is (1 − e^(−hT)) / (hT), where h = −ln(1 − p). The LDL-C fall in the
# whole obicetrapib arm is then about (average share on drug) × (fall on treatment). If the fall on treatment is 40%,
# the forecast's 36.5% needs 36.5 / 40 = 91% of patients on the drug on average.
#
# **Predict first.** At 5% a year over 3.5 years, is the average share on the drug above or below 91%?

# %%
def show_dilution(stop_per_year_pct=5.0, fall_on_treatment_pct=40.0, years=3.5, forecast_fall=VALUE["ldl_fall_pct_by_half_year"][0]):  # chart: share on the drug and the diluted LDL-C fall
    p = stop_per_year_pct / 100  # yearly share that stops
    h = -np.log(1 - p) if p > 0 else 1e-12  # the matching constant rate
    t = np.linspace(0, years, 200)  # times
    on_drug = (1 - p) ** t  # share still on the drug at each time
    average = (1 - np.exp(-h * years)) / (h * years)  # average share on the drug over the whole time
    fig, ax = plt.subplots(figsize=(6.5, 2.8))  # one chart
    ax.plot(t, 100 * on_drug, color=TEAL, lw=1.8)  # share on the drug
    ax.axhline(100 * average, color=TEAL, ls=":", lw=1.0)  # its average
    needed = 100 * forecast_fall / fall_on_treatment_pct  # the share the forecast's 36.5% needs
    ax.axhline(needed, color=GOLD, lw=1.6)  # that share
    above = average * 100 >= needed  # is the average above the needed share?
    ax.text(0.05, needed + (-0.8 if above else 0.8), f"needed for 36.5%: {needed:.1f}%", fontsize=8, va="top" if above else "bottom")  # label on the side away from the average
    ax.text(years, 100 * average + (0.8 if above else -0.8), f"average on drug: {100 * average:.1f}%", fontsize=8, ha="right", va="bottom" if above else "top", color=TEAL)  # label of the average
    ax.set_ylim(60, 101)  # y range
    ax.set_xlabel("Years since randomization")  # x axis
    ax.set_ylabel("Patients still on obicetrapib (%)")  # y axis
    ax.set_title(f"{stop_per_year_pct:g}% stop each year: average {100 * average:.1f}% on drug; LDL-C fall in the arm {average * fall_on_treatment_pct:.1f}%")  # takeaway
    plt.show()  # draw it
    return average  # the average share on the drug


avg5 = show_dilution()  # the plain-Python way: try show_dilution(stop_per_year_pct=8)
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_dilution, stop_per_year_pct=widgets.FloatSlider(value=5, min=0, max=15, step=0.5), fall_on_treatment_pct=widgets.FloatSlider(value=40, min=30, max=45, step=0.5), years=widgets.FloatSlider(value=3.5, min=1, max=5, step=0.5));  # move and watch the diluted fall
if CHECK:  # course author's check
    assert abs(avg5 - 0.915) < 0.001 and abs(40 * (1 - 0.92 ** 3.5) / (-np.log(0.92) * 3.5) - 34.7) < 0.01  # 91.5% at 5% a year; 34.7% at 8% a year (Your turn 3)

# %% [markdown]
# **What the date cell showed.** Leaving at 1% a year instead of 2% brings the 1,200th event forward by about 26
# days; 3% pushes it back by about 28 days. The result at 1,200 events is the same.
#
# **What it shows.** At 5% a year the average is 91.5%, just enough for the forecast's 36.5%. At the 7% to 9% a year
# that the other pills saw, the arm's LDL-C fall is about 34% to 35%, not 36.5%. Session 6 shows what that
# does to the hazard ratio, and Session 7 what it does to the chance of an early stop.
#
# ### Your turn 3
#
# Use `show_dilution` (or the sliders) with 8% stopping a year and a 40% fall on treatment. What is the LDL-C fall in
# the whole arm, to one decimal place?

# %%
my_answer_3 = None  # for example show_dilution(stop_per_year_pct=8) * 40

# %%
check("Your turn 3", my_answer_3, ((1 - np.exp(np.log(0.92) * 3.5)) / (-np.log(0.92) * 3.5)) * 40, tol=0.06)  # about 34.7%

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# About 34.7%: 86.7% of patients on the drug on average × 40%.
#
# </details>
#
# ### Check yourself
#
# 1. A patient is censored at month 2. Is that patient in the risk set at month 2? At month 3?
# 2. Why is 1 − e^(−λt) smaller than λ × t?
# 3. In the four-patient Kaplan-Meier table, why does the share not change at month 2?
# 4. Which kind of dropout moves the date of the interim, and which changes the result?
# 5. Is PREVAIL's 2% a year for leaving the trial optimistic or cautious, compared with the large trials?
#
# <details><summary>Show the answers</summary>
#
# 1. Yes at month 2 (followed to month 2); no at month 3.
# 2. Patients who already had a first event leave the group at risk, so fewer patients can have one.
# 3. Month 2 has a censoring, not an event. Censoring changes who is at risk later, not the share at that time.
# 4. Leaving the trial moves the date. Stopping the drug while staying in the trial dilutes the effect and changes
#    the result.
# 5. Cautious: the large trials lost about 1% a year in total. It only moves the date.
#
# </details>
#
# **Words from this session.** *Censoring*: follow-up ends without an event. *Risk set*: patients still followed and
# event-free. *Hazard (λ)*: events per patient-year at risk. *Survival S(t)*: share event-free at time t.
# *Kaplan-Meier*: product of the chances of getting past each event. *Intention to treat*: every patient counts in the
# arm they were assigned to, whatever they took.
#
# **What Session 2 showed.** Records are times with an event flag. At each event, the risk set says who could have had
# it. Censoring is handled by keeping patients in the risk set for exactly as long as they were followed. Leaving the
# trial moves PREVAIL's calendar; stopping the drug dilutes its effect, and the forecast's 36.5% assumes less of that
# than similar pill trials saw.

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
    "lambda2_per_py",
    "other_exit_per_py",
    "enrolment_months",
    "n_patients",
    "d4_interim",
    "ldl_fall_pct_by_half_year",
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
