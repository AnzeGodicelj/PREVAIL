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
# # Session 1: Python from zero, and PREVAIL as a table of patients
#
# **PREVAIL teaching course, session 1 of 8 (2 hours).** Course version 1.1, 10 December 2026. The numbers come from the
# forecast of version v08 (frozen on 8 December 2026).
#
# **What you will be able to do after this session**
#
# 1. Run a notebook, read its output and recover from an error.
# 2. Store numbers under names, do arithmetic and print the result in a sentence.
# 3. Keep many numbers in a list or an array, go through them with a loop, and count with True/False.
# 4. Write a small function.
# 5. Make random numbers and see that a probability is a long-run share.
# 6. Simulate the randomization of 9,541 patients, and say why it makes a fair test.
# 7. Keep patient records in a table, pick rows and count events by arm.
#
# **Timetable**
#
# | Time | Part |
# |---|---|
# | 0:00-0:10 | Part 0. How a notebook works |
# | 0:10-0:30 | Part 1. Numbers and names |
# | 0:30-0:50 | Part 2. Lists, loops and decisions |
# | 0:50-1:05 | Part 3. Functions |
# | 1:05-1:15 | Break |
# | 1:15-1:35 | Part 4. Arrays, True/False and random numbers |
# | 1:35-1:50 | Part 5. Randomization: why the arms are alike |
# | 1:50-2:00 | Part 6. Tables, and wrap-up |
#
# **How each part works.** A question. A guess from you ("Predict first"). The numbers by hand. The code, with a comment
# on every line. A result you can see. Sometimes a chart. Then one change you make yourself ("Your turn"). The answers
# are hidden under "Show the answer": try first, then click.

# %% [markdown]
# ## Part 0. How a notebook works (10 minutes)
#
# A notebook is a list of **cells**. A grey cell holds Python code. A white cell, like this one, holds text.
#
# - **Run a cell:** click in it and press **Shift + Enter**. The output appears under the cell, and the next cell is
#   selected.
# - **The order matters.** A cell can use a name only after the cell that makes the name has run. If something looks
#   wrong, use **Restart and Run All** (in the Kernel or Run menu). That runs every cell from the top, in order.
# - **A comment** starts with `#`. Python skips it. In this course every line of code has a comment that says what
#   the line does.
# - **An error is normal.** Python prints the line that failed and the reason. Read the last line first.
#
# **The setup cell.** The next cell loads the tools that the rest of the notebook uses. Run it now. Part 6 explains
# each line.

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
CHECK = True  # True: stop if a number quoted in the text changes (for the course author); you can leave it as it is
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


print(f"Setup done. Sliders available: {HAVE_WIDGETS}. The forecast ledger has {len(LEDGER)} values.")  # confirm

# %% [markdown]
# **An error, on purpose.** The next cell asks for a name that does not exist. We catch the error so that "Run All"
# goes on, and print the message that Python gives. In your own work you will see the same message in red.

# %%
try:  # try the line below; if it fails, go to "except"
    print(number_of_patients)  # this name was never made, so Python cannot find it
except NameError as error:  # the kind of error Python raises for an unknown name
    print("Python says:", error)  # the message: name 'number_of_patients' is not defined

# %% [markdown]
# **What Part 0 showed.** You run cells with Shift + Enter, from top to bottom. An error message names the problem.
# "Name is not defined" nearly always means a cell above was not run, or a name has a typing mistake.

# %% [markdown]
# ## Part 1. Numbers and names (20 minutes)
#
# **The question.** PREVAIL randomized 9,541 patients, half to obicetrapib and half to placebo. How many patients is
# that in each arm, and what share of all patients will have had an event at the interim analysis (1,200 events)?
#
# **Predict first.** Write your guess for the share on paper: about 5%, 13% or 25%?
#
# **By hand.** 9,541 / 2 = 4,770.5, so the arms have 4,770 and 4,771 patients. 1,200 / 9,541 = 0.126, which is
# 12.6%.

# %%
2 + 2  # Python as a calculator: the value of the last line of a cell is shown under it

# %%
9541 / 2  # division with / always gives a decimal number

# %%
9541 // 2  # // divides and drops the part after the decimal point: whole patients

# %%
9541 % 2  # % gives the remainder after the division: 1 patient is left over

# %% [markdown]
# **Names (variables).** A name stores a value so that you can use it again. `=` means "store the value on the right
# under the name on the left". It is not the "equals" of algebra. Good names say what the value is, and its unit.

# %%
n_patients = 9541  # patients randomized in PREVAIL
d4_interim = 1200  # MACE-4 events at the interim analysis
share_with_event = d4_interim / n_patients  # events divided by patients: a share between 0 and 1
print(share_with_event)  # print shows a value, even when it is not on the last line
print(f"{d4_interim:,} events among {n_patients:,} patients is a share of {share_with_event:.3f}, or {100 * share_with_event:.1f}%")  # an f-string puts values into a sentence

# %% [markdown]
# **How the f-string works.** Text in `f"..."` is printed as it is, except the parts in `{ }`, which Python works out.
# After a colon you can say how to print the number: `:,` adds thousands separators, `:.3f` gives 3 decimal places,
# `:.1f` gives 1.
#
# **Powers.** `**` means "to the power of". You will need it for the LDL-C rule in Session 6: 0.78 ** 2 means
# 0.78 × 0.78.

# %%
print(f"0.78 ** 2 = {0.78 ** 2:.4f}")  # 0.78 times 0.78
print(f"0.78 ** 0.5 = {0.78 ** 0.5:.4f}")  # the square root of 0.78
print(f"round(2 / 3, 2) = {round(2 / 3, 2)}")  # round to 2 decimal places
if CHECK:  # course author's check: stop if a number quoted above changes
    assert 9541 // 2 == 4770 and round(100 * share_with_event, 1) == 12.6  # 4,770 and 12.6%

# %% [markdown]
# **Where these PREVAIL numbers come from.** The 9,541 patients are on the company's slide below. The company's event numbers (about 950 at the start, more later) and its statement that the interim and final will have more events are on the next two slides. The 1,200 and 1,530 events used in the forecast come from a call transcript, which is not held as a document here; the list at the end of this session says so.

# %%
for shot in ["src_deck_prevail_baseline.png", "src_invday_slide88_events.png", "src_invday_slide98_design.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 25 (PREVAIL design, patient count, baseline lipids). Company statement. (2) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 88 (event numbers, follow-up, extension to end 2027). Company statement. (3) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 98 ('increased number of events at interim and end of study'). Company statement.

# %% [markdown]
# ### Your turn 1
#
# The final analysis is planned at 1,530 MACE-4 events. What share of the 9,541 patients is that, as a percentage
# with one decimal place? Replace `None` with your Python expression (for example `100 * 1530 / 9541`), then run this
# cell and the next one.

# %%
my_answer_1 = None  # replace None with your expression

# %%
check("Your turn 1", my_answer_1, 100 * 1530 / 9541, tol=0.05)  # compares your answer with the right one

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# `my_answer_1 = 100 * 1530 / 9541` gives 16.0%. Hint, if it said "not yet": did you multiply by 100?
#
# </details>
#
# **What Part 1 showed.** Python does arithmetic. `=` stores a value under a name. An f-string prints values in a
# sentence. At the interim, about 1 patient in 8 will have had a first MACE-4 event.

# %% [markdown]
# ## Part 2. Lists, loops and decisions (20 minutes)
#
# **The question.** Four patients, A, B, C and D, are the example that this whole course comes back to. Each has a
# last month in which we saw them, and a flag: 1 if they had an event in that month, 0 if they left the trial
# event-free (we say they were **censored**). How many events are there, and how many patient-months of follow-up?
#
# | Patient | Arm | Last month seen | Event (1) or censored (0) |
# |---|---|---|---|
# | A | placebo | 1 | 1 |
# | B | obicetrapib | 2 | 0 |
# | C | placebo | 3 | 1 |
# | D | obicetrapib | 4 | 0 |
#
# **By hand.** Events: 1 + 0 + 1 + 0 = 2. Follow-up: 1 + 2 + 3 + 4 = 10 patient-months.
#
# **A list** keeps values in order, in square brackets. Python counts positions **from 0**: the first item is
# `months[0]`.
#
# **Predict first.** What is `months[2]`: 2 or 3?

# %%
names = ["A", "B", "C", "D"]  # the four patients, in order
arms = ["placebo", "obicetrapib", "placebo", "obicetrapib"]  # each patient's arm, in the same order
months = [1, 2, 3, 4]  # last month each patient was seen
events = [1, 0, 1, 0]  # 1 = an event in that month; 0 = censored
print("months[0] =", months[0], "and months[2] =", months[2])  # positions count from 0, so months[2] is the third item
print("Number of patients:", len(months))  # len gives the length of a list
print("Events:", sum(events), "| patient-months of follow-up:", sum(months))  # sum adds the items

# %% [markdown]
# **A loop** repeats lines for each item in a list. The lines that repeat are indented by four spaces. `zip` walks
# through several lists side by side. **A decision** (`if ... else`) runs one block or the other.

# %%
for name, arm, month, event in zip(names, arms, months, events):  # one patient at a time
    if event == 1:  # == asks "is it equal?"; it gives True or False
        what = f"had an event in month {month}"  # text for an event
    else:  # event is 0
        what = f"was censored after month {month}"  # text for a censoring
    print(f"Patient {name} ({arm}) {what}")  # one line per patient

# %% [markdown]
# ### Your turn 2
#
# Count the events in the placebo arm with a loop. Start a counter at 0 and add 1 for each patient who is on placebo
# **and** had an event. In Python, "and" is written `and`.

# %%
placebo_events = 0  # the counter starts at zero
for arm, event in zip(arms, events):  # one patient at a time
    pass  # replace this line with: if arm == "placebo" and event == 1: placebo_events = placebo_events + 1
my_answer_2 = placebo_events if placebo_events > 0 else None  # the answer to check (None while the counter is still 0)

# %%
check("Your turn 2", my_answer_2, 2)  # two placebo patients (A and C) had an event

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# ```python
# for arm, event in zip(arms, events):
#     if arm == "placebo" and event == 1:
#         placebo_events = placebo_events + 1
# ```
# Both events (A and C) are on placebo, so the answer is 2. The obicetrapib patients B and D were both censored.
#
# </details>
#
# **What Part 2 showed.** A list keeps values in order and counts positions from 0. A loop repeats lines for each
# item. `if` chooses what to do. In the four-patient example there are 2 events and 10 patient-months.

# %% [markdown]
# ## Part 3. Functions (15 minutes)
#
# **The question.** An **event rate** is events divided by the time that patients were followed. Trials give it per
# 100 patient-years. What is the rate in our four patients, and how many first events does PREVAIL expect in year 1?
#
# **By hand.** 10 patient-months = 10 / 12 = 0.833 patient-years. 2 events / 0.833 years = 2.4 events per
# patient-year, or 240 per 100 patient-years. (Four patients is far too few for a real estimate; this is only
# arithmetic.) PREVAIL's blinded rate in year 1 was about 4.5 per 100 patient-years. If no one left the trial, 9,541
# patients followed for one year give about 9,541 × 0.045 = 429 events.
#
# **A function** packs lines into one name, so you can use them again with other numbers. `def` starts it; the
# values in brackets are its inputs; `return` gives back the result.

# %%
def rate_per_100_patient_years(n_events, patient_years):  # a function with two inputs
    return 100 * n_events / patient_years  # events per 100 patient-years


four_rate = rate_per_100_patient_years(2, 10 / 12)  # our four patients: 2 events in 10 patient-months
print(f"Four patients: {four_rate:.0f} events per 100 patient-years")  # 240
year1_events = n_patients * VALUE["lambda1_per_py"]  # 9,541 patients x 0.045 events per patient-year x 1 year
print(f"PREVAIL, year 1, if no one left: about {year1_events:.0f} first events")  # about 429
if CHECK:  # course author's check
    assert round(four_rate) == 240 and round(year1_events) == 429  # quoted above

# %% [markdown]
# ### Your turn 3
#
# Write a function `percent(part, whole)` that returns `100 * part / whole`. Then use it to say what percentage of
# the four patients had an event.

# %%
def percent(part, whole):  # replace the line below with: return 100 * part / whole
    return None  # a function that returns nothing yet


my_answer_3 = percent(2, 4)  # 2 of the 4 patients had an event

# %%
check("Your turn 3", my_answer_3, 50.0, tol=1e-9)  # 2 of 4 is 50%

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# ```python
# def percent(part, whole):
#     return 100 * part / whole
# ```
# `percent(2, 4)` gives 50.0.
#
# </details>
#
# **What Part 3 showed.** A function gives a name to a calculation. The event rate is events divided by patient-years.
# PREVAIL expects roughly 430 first events in its first year of follow-up, if all patients were enrolled on day one.
# (They were not: Session 2 adds enrolment over 26 months.)
#
# **Break: 10 minutes.**

# %% [markdown]
# ## Part 4. Arrays, True/False and random numbers (20 minutes)
#
# **Arrays.** A numpy array is like a list, but arithmetic works on every item at once. `months_array / 12` divides
# each item by 12. A comparison such as `events_array == 1` gives one True or False per item. Python counts True as 1
# and False as 0, so the **mean of True/False values is a share**.

# %%
months_array = np.array(months)  # the same four months, as an array
events_array = np.array(events)  # the same four flags
print("Years:", months_array / 12)  # every month divided by 12 at once
had_event = events_array == 1  # one True or False per patient
print("Had an event:", had_event)  # [ True False  True False]
print("Months of the patients with an event:", months_array[had_event])  # pick the items where the mask is True
print("Share with an event:", had_event.mean())  # True = 1, False = 0, so the mean is the share: 0.5

# %% [markdown]
# **Probability as a long-run share.** "The chance of heads is 0.5" means: in many flips, about half are heads. A
# computer makes **random numbers** with a generator. A **seed** fixes the start, so the same seed always gives the
# same numbers. That is how this course gets the same answer every time you run it.
#
# **Predict first.** In 10 flips, will you get exactly 5 heads? In 10,000 flips, will the share be within 0.02 of 0.5?

# %%
rng = np.random.default_rng(7)  # a random-number generator with seed 7
u = rng.random(10)  # 10 random numbers between 0 and 1, spread evenly
heads = u < 0.5  # a number below 0.5 counts as heads: chance 0.5
print(np.round(u, 2))  # the 10 numbers
print("Heads:", heads.sum(), "of 10; share", heads.mean())  # rarely exactly 5

# %%
def show_running_share(n_flips=2000, seed=7, chance=0.5):  # chart: the share of heads after each flip
    gen = np.random.default_rng(seed)  # a generator with this seed
    flips = gen.random(n_flips) < chance  # True with probability `chance`
    running = np.cumsum(flips) / np.arange(1, n_flips + 1)  # share of heads after flip 1, 2, 3, ...
    fig, ax = plt.subplots(figsize=(6.5, 3.0))  # one chart
    ax.plot(np.arange(1, n_flips + 1), running, color=TEAL, lw=1.4)  # the running share
    ax.axhline(chance, color=INK, ls="--", lw=0.9)  # the true chance
    ax.set_xscale("log")  # 1, 10, 100, 1,000 flips spread evenly
    ax.set_ylim(0, 1)  # shares go from 0 to 1
    ax.set_xlabel("Number of flips (log scale)")  # x axis
    ax.set_ylabel("Share of heads so far")  # y axis
    ax.set_title(f"After {n_flips:,} flips the share is {running[-1]:.3f}; the true chance is {chance}")  # takeaway
    plt.show()  # draw it
    return running[-1]  # the final share


final_share = show_running_share()  # the plain-Python way: change the numbers in the brackets and run again
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_running_share, n_flips=widgets.IntSlider(value=2000, min=10, max=20000, step=10), seed=widgets.IntSlider(value=7, min=0, max=50), chance=widgets.FloatSlider(value=0.5, min=0.05, max=0.95, step=0.05));  # move a slider and the chart redraws
if CHECK:  # course author's check
    assert abs(final_share - 0.5) < 0.03  # the share settles near 0.5

# %% [markdown]
# **What it shows.** With few flips the share jumps around. With many it settles near the true chance. This is the
# idea behind the whole forecast: in Session 7 we "flip" 200,000 possible worlds and read the share that stop early.
#
# **Notation.** We write P(heads) = 0.5. "P" means probability.
#
# **What Part 4 showed.** Arrays do arithmetic on every item. True/False values add up to a count and average to a
# share. A probability is a long-run share, and a seed makes random numbers repeatable.

# %% [markdown]
# ## Part 5. Randomization: why the arms are alike (15 minutes)
#
# **The question.** Each PREVAIL patient was given an arm by chance, like a coin flip. How unequal can the two arms be?
# And are they alike in other ways, for example the share with diabetes (about 49% in PREVAIL, company figure)?
#
# **Predict first.** If you flip 9,541 coins, how far from 4,770 is the number of heads usually: about 5, 50 or 500?
#
# **By hand.** For n flips with chance 0.5, the spread (standard deviation, SD) of the number of heads is
# √(n × 0.5 × 0.5) = √(9,541 / 4) = 48.8. Most results lie within 2 SDs: about 4,672 to 4,868.
#
# PREVAIL itself used a randomization scheme that keeps the arms closer than pure coin flips, but the idea is the same.

# %%
trial_rng = np.random.default_rng(2026)  # a generator for this part
n_repeats = 2000  # simulate the randomization 2,000 times
on_drug = trial_rng.random((n_repeats, n_patients)) < 0.5  # a table of True/False: rows = repeats, columns = patients
n_drug = on_drug.sum(axis=1)  # patients on obicetrapib in each repeat (add across each row)
print("First five repeats:", n_drug[:5])  # look at a few single repeats before summarizing
print(f"Spread (SD) of the number on obicetrapib: {n_drug.std():.1f}; by hand {np.sqrt(n_patients / 4):.1f}")  # about 48.8
diabetes = trial_rng.random(n_patients) < VALUE["prevail_baseline_company"]["diabetes_pct"] / 100  # one set of patients: True = has diabetes, chance 0.49 (company)
diff_points = [100 * (diabetes[row].mean() - diabetes[~row].mean()) for row in on_drug[:500]]  # % with diabetes, obicetrapib minus placebo, in 500 randomizations
print(f"Diabetes share, obicetrapib minus placebo: SD {np.std(diff_points):.2f} percentage points over 500 randomizations")  # about 1 point
if CHECK:  # course author's check
    assert abs(n_drug.std() - 48.8) < 3 and abs(np.std(diff_points) - 1.0) < 0.15  # quoted below

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.0))  # one chart
ax.hist(n_drug, bins=40, color=TEAL, ec="white", lw=0.4)  # how often each arm size came up
ax.axvline(n_patients / 2, color=INK, ls="--", lw=0.9)  # an exact half
ax.set_xlabel("Patients on obicetrapib in one randomization")  # x axis
ax.set_ylabel("Number of repeats")  # y axis
ax.set_title("Coin-flip randomization of 9,541 patients: the arm size is usually within 100 of 4,770")  # takeaway
plt.show()  # draw it

# %% [markdown]
# **Where the 49% comes from.** The company's Investor Day slide 95 gives PREVAIL's baseline: age 65, LDL-C 103 mg/dL, 49% with diabetes, 50% with an earlier MI.

# %%
for shot in ["src_invday_slide95_cvot_rates.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Source.* (1) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 95 (PREVAIL blinded rates and baseline: age, LDL-C, diabetes, earlier MI, against other trials). Company statement.

# %% [markdown]
# **What it shows.** The arm sizes are close to equal, and so is everything else about the patients: the share with
# diabetes differs between arms by about 1 percentage point. Chance makes the arms alike in things we measured **and
# in things we did not**. So if the obicetrapib arm has fewer events, only two explanations are left: the drug, or
# chance. Sessions 3 to 5 measure how big "chance" is.
#
# ### Your turn 4
#
# Change `n_repeats` to 500 and the seed `2026` to another number, then run the two cells again. **Predict first:** will
# the SD change much? Write the new SD (one decimal place) below.

# %%
my_answer_4 = None  # write the SD you saw, for example 48.5

# %%
check("Your turn 4", my_answer_4, 48.8, tol=4.0)  # any value near 48.8 is right: the SD does not depend on the seed

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# The SD stays near 48.8 (between about 45 and 53 with 500 repeats). The seed changes the single repeats, not the
# spread. Fewer repeats make the estimate of the SD a little rougher.
#
# </details>
#
# **What Part 5 showed.** Randomization makes the arms nearly equal in size and alike in every other way, on average.
# That is why a difference in events can be read as an effect of the drug, once chance is measured.

# %% [markdown]
# ## Part 6. Tables, and wrap-up (10 minutes)
#
# **A table (pandas DataFrame)** keeps the four patients' records in rows and columns, like a spreadsheet. You pick a
# column with `table["name"]`, pick rows with a True/False mask, and count by group with `groupby`.

# %%
PEOPLE = pd.DataFrame({"person": names, "arm": arms, "month": months, "event": events})  # one row per patient
display(PEOPLE)  # show the table
print("Patients on placebo:")  # a heading
display(PEOPLE[PEOPLE.arm == "placebo"])  # rows where the arm is placebo
by_arm = PEOPLE.groupby("arm").agg(patients=("person", "count"), events=("event", "sum"), months=("month", "sum"))  # one row per arm: patients, events, patient-months
display(by_arm)  # obicetrapib: 2 patients, 0 events; placebo: 2 patients, 2 events

# %% [markdown]
# **The forecast's saved values.** The forecast keeps every input in one table, the **ledger**
# (`data/inputs_ledger_v08.csv`). The setup cell read it and made `VALUE`, a look-up from a name to its value. The
# setup cell, line by line: `import` loads a package; `Path("fonts").glob(...)` finds the font files;
# `plt.style.use` sets the chart style; the colour names are the course colours (plum = placebo, teal = obicetrapib,
# gold = the base-case forecast); `pd.read_csv` reads the ledger; `check` is the function that marks your exercises.

# %%
facts = pd.DataFrame([
    ("Patients randomized", VALUE["n_patients"], "company"),  # 9,541
    ("MACE-4 events at the interim", VALUE["d4_interim"], "company statement, second-hand (Session 5)"),  # 1,200
    ("MACE-4 events at the final analysis", VALUE["d4_final"], "company statement, second-hand"),  # 1,530
    ("MACE-3 events at the interim", VALUE["d3_interim"], "model choice"),  # 640
    ("Baseline LDL-C (mg/dL)", VALUE["baseline_ldl_mgdl"], "company"),  # 103
], columns=["what", "value", "kind of source"])  # a small table of PREVAIL facts from the ledger
display(facts)  # show it
print("The kinds of MACE-4 event:", VALUE["event_types"])  # MACE-4 counts the first of these
if CHECK:  # course author's check
    assert VALUE["n_patients"] == 9541 and VALUE["d4_interim"] == 1200 and VALUE["d4_final"] == 1530  # the facts quoted in this session

# %% [markdown]
# **Where the kinds of MACE-4 event come from.** The company changed the endpoint definitions during the trial; this slide shows the current MACE-3 and MACE-4.

# %%
for shot in ["src_invday_slide87_endpoints.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Source.* (1) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 87 (change of the MACE-3 and MACE-4 definitions). Company statement.

# %% [markdown]
# ### Check yourself
#
# 1. What does `months[1]` give for `months = [1, 2, 3, 4]`?
# 2. Why does `True + True + False` give 2?
# 3. Why does the course fix a seed for its random numbers?
# 4. Two arms of 4,770 patients differ in the share with diabetes by 1 percentage point. Is that a sign that
#    randomization failed?
# 5. Why does the trial count events, not patients?
#
# <details><summary>Show the answers</summary>
#
# 1. 2: positions count from 0, so `months[1]` is the second item.
# 2. Python counts True as 1 and False as 0.
# 3. So that the same code gives the same numbers every time, and the text can quote them.
# 4. No. Part 5 showed that a difference of about 1 point is what chance alone gives.
# 5. Only patients with an event carry information about whether the drug changes the event rate. A patient who was
#    followed event-free still counts in the time at risk (Session 2), but the test statistic is built at the events
#    (Session 3).
#
# </details>
#
# **Words from this session.** *Variable*: a name for a value. *List / array*: many values in order. *Loop*: repeat
# lines for each item. *Function*: a named calculation. *Seed*: the start of a random sequence. *Randomization*:
# giving each patient an arm by chance. *Censored*: left the trial event-free. *Event rate*: events per patient-year.
#
# **Before Session 2.** Run the notebook again with **Restart and Run All** and check that all your "Your turn" cells
# say "correct".
#
# **What Session 1 showed.** Python stores values under names, repeats work with loops and functions, and counts with
# True/False. A probability is a long-run share. Randomization makes the arms alike, so a difference in events is
# either the drug or chance.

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
    "n_patients",
    "d4_interim",
    "d4_final",
    "lambda1_per_py",
    "prevail_baseline_company",
    "d3_interim",
    "baseline_ldl_mgdl",
    "event_types",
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
