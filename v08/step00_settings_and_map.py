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
# # PREVAIL step 00: Start here. The answer, how to read the steps, and the map
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
#
# **What PREVAIL is.** A trial of obicetrapib 10 mg against placebo in 9,541 patients with cardiovascular disease. It
# counts major adverse cardiovascular events (MACE: heart attacks, strokes, coronary deaths and coronary procedures). An
# independent committee (the DSMB) looks at the results once before the end. This look is the **interim**; its result
# is expected in 1Q 2027. If the drug clearly works, the committee can stop the trial early. If not, the trial runs to
# its **full analysis**, expected at the end of 2027.
#
# **The forecast is the base case**: one set of 17 inputs, first set out in the analysis of 3 December 2026 and fixed
# as the base case by the user on 8 and 9 December 2026. Steps 01-10 give each input, its source and the case for it.
#
# **Every other set of inputs is an alternative scenario.** For each one the steps give its evidence, what it would do
# to the answer, and why the base case judges it less likely, with a plain statement of how strong that judgment is
# (step 14, Section 3). The largest is the **measured-inputs scenario**: the forecast of v02 and v03, built on values
# measured in obicetrapib's own trials and in the trials of other add-on drugs. Its notebooks stay unchanged in the
# folder `v03/`.
#
# **What changed in v08.** No forecast number changed. Step 19, the assumptions document, now shows the source
# screenshot and the full citation for each assumption, says where no screenshot exists, and ends with a list of all
# its sources.
#
# **What changed in v07.** No forecast number changed.
#
# 1. "Case A" is now the base case, and the "measured alternative" is the measured-inputs scenario, one of several
#    alternative scenarios.
# 2. Step 14, Section 3 lists every alternative scenario, why it is judged less likely, and how strong that argument
#    is. Steps 04, 05 and 07 give the same for the three inputs that matter.
# 3. Step 12, Section 5 shows the events needed for 80% power at the interim and at the final, for each true hazard
#    ratio.
# 4. Step 07 now shows the source screenshots for each trial's LDL-C difference and hazard ratio.
# 5. Step 18 is new: what besides LDL-C set the event rate and the benefit per mmol/L in the trials behind the
#    LDL-C rule, which population is closest to PREVAIL's, and how to allow for other baseline differences.
# 6. Step 19 is new: the register of every assumption, with its value, source and effect. It is also issued as a
#    report of its own.
# 7. `run_all_steps.py` runs every step in order and checks the result.
#
# **What changed in v06.** No forecast number changed.
#
# 1. Every step now starts with the words and the Python it uses, and ends with questions (with answers) and one change
#    to try.
# 2. This step has two primers: the Python (Section 3) and the statistics (Section 4) that the other steps need.
# 3. Step 02 follows four named patients through the log-rank test by hand, one event at a time.
# 4. New step 16 reads the same trial result with standard and with Bayesian statistics, and compares the answers.
# 5. New step 17 looks at diabetes: what it does to the hazard ratio and whether it matters in PREVAIL.
# 6. Charts and code were revised after a figure review and a code review (folder `review/`).
#
# **Colours in every chart.** Plum = placebo. Teal = obicetrapib (its trial arm and its own trials). Gold = the base case.
# Dark grey, with dashed lines or open markers = the measured-inputs scenario. Black = other trials and
# statistical bars.
#
# **How the steps fit together.** Each step is a complete notebook. It defines everything it uses. There are no
# shared functions and no hidden code. A step reads the numbers that earlier steps found from one table,
# `outputs/inputs_ledger.csv` (the **ledger**), and adds its own rows to it. So you can run the steps in order, or open
# any one step and run it alone: the kit ships with a full ledger.
#
# | Step | What it solves | Base-case numbers (Section 6 table) |
# |---|---|---|
# | 00 | the answer, the primers, settings, this map | - |
# | 01 | MACE-4 and MACE-3 events at the interim and the final | 8, 9, 10 |
# | 02 | how a patient record becomes a test statistic | - |
# | 03 | what MACE-4 counts, and the mix of event types | 6 (event mix) |
# | 04 | LDL-C lowering in PREVAIL | 1, 17 |
# | 05 | lipid worth: how much each point of LDL-C lowering counts | 3 |
# | 06 | benefit per mmol/L by event type and year; the 6-month delay; event timing | 4, 5, 6 (timing) |
# | 07 | how much of the statin-trial benefit obicetrapib delivers (k) | 2 |
# | 08 | the chance of no benefit; BROADWAY's MACE result | 15, 16 |
# | 09 | MACE-3 effect against MACE-4 effect | 7 |
# | 10 | the bars at the interim and the final; correlation of the two tests | 11, 12, 13, 14 |
# | 11 | the forecast | - |
# | 12 | events needed for a stop, and the chance of a stop | - |
# | 13 | what "the trial continues" means; futility | - |
# | 14 | the alternative scenarios, and why each is judged less likely | - |
# | 15 | frozen forecast, scoring, sources | - |
# | 16 | standard and Bayesian statistics on the same result | - |
# | 17 | diabetes and the hazard ratio | - |
# | 18 | the trial populations behind the LDL-C rule; which is closest to PREVAIL | - |
# | 19 | every assumption: what it is, where it comes from, what it moves | - |
#
# **If you are new to statistics or Python, read in this order.** Step 00 (all of it) → step 02 (the test) → step 10
# (the bars) → step 11 (the forecast) → step 16 (two ways to read a result). Then steps 01 and 03-09 (the inputs), and
# steps 12-15 and 17.
#
# **How to run a step.** Open the `.ipynb` file in Jupyter or Positron and choose "Restart kernel and Run All". A grey
# box is a code cell; the text under it is its output. In code, everything after a `#` is a comment: Python ignores it;
# it is there for you. Every line of code in these steps has one.

# %% [markdown]
# ## Step 00. Start here
#
# **The question.** What does the forecast say, what must a reader know to follow it, and where does each number of the
# main case come from?

# %% [markdown]
# **The setup cell.** The next cell is almost the same in every step. It loads the tools (the `import` lines), the
# font and the chart style, names the colours, and makes the folders. Section 3 explains each line. You can run it
# without reading it.

# %%
from pathlib import Path  # file and folder paths
import io  # lets pandas read a table typed in as text
import json  # stores numbers and lists as text in the ledger
import numpy as np  # arrays: arithmetic on whole columns of numbers
import pandas as pd  # tables with named columns
from scipy import stats  # the Normal curve and other distributions
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # font loading
from IPython.display import display, Markdown  # show tables and text in the notebook

THIS_STEP = "00"  # this step's number in the ledger
CHECK = True  # True: stop if a number quoted in the text moves; False: explore freely
for font_file in Path("fonts").glob("*.ttf"):  # each font file shipped with the kit
    font_manager.fontManager.addfont(str(font_file))  # make the font available to the charts
plt.style.use("prevail.mplstyle")  # chart style: font sizes, left-aligned titles, light gridlines
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
Path("outputs").mkdir(exist_ok=True)  # folder for results
Path("figures_step00").mkdir(exist_ok=True)  # folder for this step's charts

# %% [markdown]
# ## Section 1. The answer first
#
# **The question.** What does the forecast say?
#
# **Why it matters.** Everything after this section explains how these numbers are made and how far to trust them. It
# is easier to follow when you know where it ends.
#
# **What we do.** We type in the six headline numbers of the frozen forecast and draw the base case next
# to the measured-inputs scenario. Step 15 checks that the typed numbers equal the computed ones.
#
# **How to read a chance here.** The model builds 200,000 possible worlds. Each world has its own true drug effect and
# its own luck. "A 68.9% chance of a stop" means: the trial stops for efficacy at the interim in 68.9% of those worlds.
#
# **Toy example.** If 3 of 4 simulated worlds stop, the chance of a stop is 3 / 4 = 75%.

# %%
print(f"Toy: 3 of 4 worlds stop: {3 / 4:.0%}")  # toy share
HEADLINE = pd.DataFrame([  # outcome, the base case (%), measured-inputs scenario (%), whether higher is better for obicetrapib
    ("Stop for efficacy at the interim", 68.9, 11.9, True),
    ("MACE-4 crosses at the interim", 74.2, 16.0, True),
    ("MACE-3 crosses at the interim", 75.1, 21.7, True),
    ("MACE-4 win by the full analysis", 87.2, 39.3, True),
    ("Final win if the trial continues", 58.8, 31.1, True),
    ("Futility stop, if a dal-OUTCOMES-type rule applies", 10.3, 37.7, False),
], columns=["outcome", "base_case", "alternative", "higher_is_better"])  # frozen on 8 December 2026 (steps 11, 13 and 15)
display(HEADLINE)  # show the table

fig, ax = plt.subplots(figsize=(6.5, 3.3))  # one chart
y = np.arange(len(HEADLINE))  # one row per outcome
ax.hlines(y, HEADLINE.alternative, HEADLINE.base_case, color=GREY, lw=3)  # the gap between the base case and the scenario
ax.plot(HEADLINE.alternative, y, "o", color=NOTE, mfc="white", mew=1.6, ms=8, label="Measured-inputs scenario (v03)")  # open dark grey dots
ax.plot(HEADLINE.base_case, y, "o", color=GOLD, ms=9, mec="white", mew=1.0, label="Base case")  # gold dots
for row in HEADLINE.itertuples():  # one row of the table at a time
    low = min(row.base_case, row.alternative)  # the left dot
    high = max(row.base_case, row.alternative)  # the right dot
    ax.text(low - 1.5, row.Index, f"{low:.1f}", ha="right", va="center", fontsize=8, color=INK)  # left value
    ax.text(high + 1.5, row.Index, f"{high:.1f}", ha="left", va="center", fontsize=8, color=INK)  # right value
ax.set_yticks(y)  # one tick per outcome
ax.set_yticklabels(HEADLINE.outcome)  # outcome names
ax.invert_yaxis()  # first outcome on top
ax.set_xlim(0, 100)  # chances run from 0 to 100%
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=2)  # which dot is which, under the axis
ax.set_xlabel("Chance (%)")  # x axis
ax.set_title("Base case: a stop at the interim is about 2 in 3; the measured-inputs scenario: about 1 in 8")  # takeaway
fig.savefig("figures_step00/fig01_answer_first.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig("figures_step00/fig01_answer_first.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart
if CHECK:  # stop if a quoted number moves
    assert abs(HEADLINE.base_case[0] / 100 - 2 / 3) < 0.03 and abs(HEADLINE.alternative[0] / 100 - 1 / 8) < 0.01  # "2 in 3" and "1 in 8" in the title

# %% [markdown]
# **Figure 1.** The frozen forecast of 8 December 2026. Gold dots: the base case. Open dark grey dots: the
# measured-inputs scenario (v03). Grey bars: the gap. For the last row (a futility stop) a lower chance is better for
# obicetrapib. Modelled; 200,000 simulated worlds for each forecast. Source: steps 11, 13 and 15.
#
# **What it shows.** The base case gives a 68.9% chance that the interim stops the trial for efficacy and an 87.2% chance that
# MACE-4 wins by the full analysis. The measured-inputs scenario gives 11.9% and 39.3%. The base case and the scenario use the same
# model and differ in their inputs. Step 14 shows that two inputs carry almost the whole gap: how much of the statin
# benefit obicetrapib delivers per mmol/L of LDL-C lowering (k), and how long its LDL-C lowering lasts.
#
# **What Section 1 showed.** The answer depends on which inputs you believe: about 2 in 3 for a stop under the base case,
# about 1 in 8 under the measured-inputs scenario. The steps below let you check each input.

# %% [markdown]
# ## Section 2. Settings
#
# **The question.** Which settings control every number in the steps?
#
# **Why it matters.** A reader must be able to change one number and run the steps again.
#
# **What we do.** We set the version, the freeze date, the random seeds and the number of simulated worlds. `CHECK`
# (in the setup cell) is `True`: the run then stops if a number quoted in the text moves. Set it to `False` at the top
# of a step to explore other inputs; the checks are then skipped.
#
# **Toy example: why a seed.** A computer makes "random" numbers from a start value, the seed. The same seed gives the
# same numbers on every computer, so every result can be checked.

# %%
VERSION = "v08"  # version of this delivery
AS_OF = "2026-12-08"  # date on which the forecast was frozen
SEED = 20261208  # seed of the forecast's random numbers
TOY_SEED = 7  # seed of the small teaching examples
N_WORLDS = 200_000  # number of simulated worlds (the underscore only makes the number easier to read)

toy_a = np.random.default_rng(TOY_SEED).random(3)  # three random numbers from seed 7
toy_b = np.random.default_rng(TOY_SEED).random(3)  # the same again, from a fresh generator
print(f"Toy: seed 7 gives {np.round(toy_a, 3)} and again {np.round(toy_b, 3)}")  # the two lists are equal
print(f"Version {VERSION}, frozen {AS_OF}, {N_WORLDS:,} worlds, seed {SEED}")  # the settings
if CHECK:  # stop if the claim fails
    assert np.array_equal(toy_a, toy_b), "the same seed must give the same numbers"  # same seed, same numbers

# %% [markdown]
# **What Section 2 showed.** Every step uses seed 20261208 and 200,000 simulated worlds. The same seed gives the same
# numbers on any computer.

# %% [markdown]
# ## Section 3. The Python you need
#
# **The question.** What must you be able to read in the code cells?
#
# **Why it matters.** You do not need to write Python to follow the forecast. You need to read eight things. Each is
# shown below with the smallest example that works. Run each cell, change a number and run it again.
#
# **3.1 A name gets a value; arithmetic; printing.** `name = value` stores a value under a name. `print(...)` shows
# it. An **f-string** (`f"..."`) puts values into text: `{rate:.1f}` means "the value of `rate` with 1 decimal", and
# `{share:.0%}` means "as a percentage with no decimals".

# %%
events_placebo = 10  # the name on the left gets the value on the right: 10 events on placebo
patient_years = 100  # 100 patient-years of follow-up (100 patients for 1 year each, or 50 for 2 years)
rate_placebo = events_placebo / patient_years  # divide: events per patient-year
print(rate_placebo)  # show the value: 0.1
print(f"Placebo rate: {rate_placebo * 100:.1f} events per 100 patient-years")  # the same value inside a sentence

# %% [markdown]
# **3.2 A list** holds several values in order. Positions start at 0.

# %%
months = [1, 2, 3, 4]  # a list of four values
print(months[0], months[3])  # the first value (position 0) and the fourth (position 3)
print(len(months))  # how many values the list has

# %% [markdown]
# **3.3 A loop** does the same lines once for each value of a list. The indented lines are inside the loop. Follow one
# pass by hand first: `total` starts at 0; in the first pass `month` is 1, so `total` becomes 0 + 1 = 1.

# %%
total = 0  # running total, starts at 0
for month in months:  # take each value of the list in turn and call it `month`
    total = total + month  # add this month to the running total
    print(f"after month {month}: total = {total}")  # show the total after each pass

# %% [markdown]
# **3.4 A function** is a named recipe. `def` names it and its inputs; `return` gives the result back. Functions here
# are short, and each is defined in the step that uses it.

# %%
def rate_per_100(events, years):  # a recipe with two inputs
    return events / years * 100  # the value the recipe gives back


print(rate_per_100(10, 100), rate_per_100(8, 100))  # use the recipe twice: 10.0 and 8.0

# %% [markdown]
# **3.5 An array** (from the library NumPy, written `np`) is a column of numbers. Arithmetic and comparisons apply to
# every value at once, with no loop. A comparison gives `True` or `False` for each value, and **the mean of True/False
# values is the share that is True**. That one line makes every chance in the forecast.

# %%
z = np.array([1.2, 2.9, 0.4, 3.1])  # an array of four test results
print(z * 2)  # every value doubled at once
crossed = z > 2.576  # True where a result is above the bar 2.576, False where not
print(crossed)  # [False  True False  True]
print(crossed.mean())  # share of True values: 2 of 4 = 0.5

# %% [markdown]
# **3.6 Random numbers.** A generator (`rng`) with a seed gives repeatable "random" numbers. `rng.random(n)` gives n
# numbers spread evenly between 0 and 1. `rng.standard_normal(n)` gives n numbers from the Normal curve (Section 4).

# %%
rng = np.random.default_rng(TOY_SEED)  # a random-number generator with the toy seed
coin = rng.random(10) < 0.5  # 10 numbers between 0 and 1; True ("heads") where the number is below 0.5
print(coin.sum(), "heads in 10 throws")  # count the True values
noise = rng.standard_normal(5)  # 5 draws from the standard Normal curve (mean 0, standard deviation 1)
print(np.round(noise, 2))  # show them with 2 decimals

# %% [markdown]
# **3.7 A table and a dictionary.** A pandas table (`pd.DataFrame`) has named columns; `table.column` picks one
# column, and `table[condition]` keeps the rows where the condition is true. A dictionary stores values under names.

# %%
people = pd.DataFrame({"person": ["A", "B", "C", "D"], "month": [1, 2, 3, 4], "event": [1, 0, 1, 0]})  # a table: one row per person
display(people)  # show the table
print(people.event.sum(), "events")  # the column `event`, added up
display(people[people.event == 1])  # only the rows where `event` equals 1 (== asks "is it equal?")
settings = {"seed": 7, "worlds": 200_000}  # a dictionary: two values stored under two names
print(settings["worlds"])  # look a value up by its name

# %% [markdown]
# **3.8 A check.** `assert condition, "message"` stops the run with the message when the condition is false. Every
# number quoted in the text has one. If you see `AssertionError`, a quoted number no longer matches the code. Either
# you changed an input (then set `CHECK = False` at the top of the step), or something is wrong and worth a look.

# %%
if CHECK:  # only when checks are on
    assert abs(rate_placebo - 0.10) < 1e-9, "the placebo rate should be 0.10"  # passes silently; change 0.10 to 0.20 to see it fail

# %% [markdown]
# **3.9 The lines that every step repeats.**
#
# | Line | What it does |
# |---|---|
# | `import numpy as np` (and the other imports) | loads a library and gives it a short name |
# | `THIS_STEP = "01"` | the step's number, used when it writes to the ledger |
# | `CHECK = True` | turns the checks of quoted numbers on |
# | `plt.style.use("prevail.mplstyle")` | loads the chart style |
# | `PLUM, TEAL, GOLD, ... = "#442142", ...` | names the six colours (the same in every step) |
# | `LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)` | reads the ledger table as text |
# | `VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))` | turns it into a dictionary: `VALUE["d4_interim"]` gives 1200 |
# | `rows = pd.DataFrame([...])` near the end | the new ledger rows of this step |
# | `old[old.step != THIS_STEP]` | the ledger without this step's old rows, so a re-run replaces them |
# | `ledger.to_csv(...)` | writes the ledger back to the file |
#
# **What Section 3 showed.** Names and values, lists, loops, functions, arrays, random numbers, tables and checks are
# all the Python the steps use. The share of `True` values in an array is how every chance is computed.

# %% [markdown]
# ## Section 4. The statistics you need
#
# **The question.** Which ideas does the forecast rest on?
#
# **Why it matters.** Six ideas carry the whole forecast: a chance as a share of worlds, noise and the Normal curve,
# the hazard ratio, its logarithm, the Z statistic and the p-value. Each is shown with numbers you can change.
#
# **4.1 A chance is a share of repeated worlds.** Throw a fair coin 10 times. How often do you get 8 or more heads?
# We repeat the 10 throws in 200,000 worlds and count. A formula gives the same answer; the simulation needs no
# formula. The forecast works the same way, with a trial in place of the coin.

# %%
rng = np.random.default_rng(TOY_SEED)  # generator with the toy seed
throws = rng.random((N_WORLDS, 10)) < 0.5  # a table of 200,000 rows (worlds) and 10 columns (throws): True = heads
heads = throws.sum(axis=1)  # heads counted along each row: one count per world
share_8_or_more = (heads >= 8).mean()  # share of worlds with 8 or more heads
exact = stats.binom.sf(7, 10, 0.5)  # the exact chance of more than 7 heads from the binomial formula
print(f"8 or more heads: {share_8_or_more:.2%} of {N_WORLDS:,} worlds; exact {exact:.2%}")  # the two agree
if CHECK:  # stop if the simulation and the formula disagree
    assert abs(share_8_or_more - exact) < 0.002, "simulation and formula should agree within 0.2 points"  # 5.47% exactly

# %% [markdown]
# **4.2 Noise, the standard deviation and the Normal curve.** A result that adds up many small chance events (who has
# a heart attack this month) follows a bell-shaped curve, the **Normal curve**. Its centre is the **mean**. Its width
# is the **standard deviation (SD)**. For a Normal curve, 68% of results fall within 1 SD of the mean and 95% within
# 1.96 SD. Only 1% fall more than 2.576 SD away. These two numbers, 1.96 and 2.576, return in every bar of step 10.

# %%
draws = rng.standard_normal(N_WORLDS)  # 200,000 draws from the standard Normal curve (mean 0, SD 1)
within_1 = (np.abs(draws) < 1).mean()  # share within 1 SD of the mean
within_196 = (np.abs(draws) < 1.96).mean()  # share within 1.96 SD
beyond_2576 = (np.abs(draws) > 2.576).mean()  # share more than 2.576 SD away, on either side
print(f"Within 1 SD: {within_1:.1%}; within 1.96 SD: {within_196:.1%}; beyond 2.576 SD: {beyond_2576:.2%}")  # 68%, 95%, 1%
if CHECK:  # stop if a quoted share moves
    assert abs(within_1 - 0.683) < 0.005 and abs(within_196 - 0.95) < 0.003 and abs(beyond_2576 - 0.01) < 0.001  # the three shares in the text

# %% [markdown]
# **4.3 The hazard ratio (HR) and its logarithm.** The **hazard** is the rate at which events happen: events per
# patient-year among patients who have not had one yet. The **hazard ratio** is the hazard on the drug divided by the
# hazard on placebo. HR 0.80 means events come 20% slower on the drug; HR 1.00 means no difference.
#
# Statistics uses the **natural logarithm** of the HR, written ln(HR). Two reasons. First, "no effect" becomes 0, a
# benefit becomes negative and a harm positive. Second, equal ratios become equal distances: ln(0.80) = −0.223 and
# ln(1 / 0.80) = +0.223. `np.log` computes ln and `np.exp` undoes it.

# %%
hazard_placebo = 10 / 100  # 10 events per 100 patient-years on placebo
hazard_drug = 8 / 100  # 8 events per 100 patient-years on the drug
hr = hazard_drug / hazard_placebo  # the hazard ratio
print(f"HR = {hazard_drug:.2f} / {hazard_placebo:.2f} = {hr:.2f}; ln(HR) = {np.log(hr):.3f}; ln(1/HR) = {np.log(1 / hr):+.3f}")  # 0.80, −0.223, +0.223
print(f"Back again: exp({np.log(hr):.3f}) = {np.exp(np.log(hr)):.2f}")  # exp undoes ln
if CHECK:  # stop if a quoted number moves
    assert abs(np.log(hr) + 0.223) < 0.0005, "ln(0.80) should be -0.223"  # quoted above

# %% [markdown]
# **4.4 The Z statistic: signal divided by noise.** A trial observes an HR, never the true one. The observed ln(HR)
# equals the true value plus noise. The size of the noise is the **standard error (SE)**. For a trial with D events and
# two equal arms, SE = 2 / √D (step 02 shows why, with four patients). The **Z statistic** is
#
# Z = −ln(observed HR) / SE = −ln(observed HR) × √D / 2.
#
# The minus sign makes a benefit positive. Z says how many "noise units" the result is away from "no effect".
#
# **4.5 The p-value.** If the drug did nothing, Z would follow the standard Normal curve of 4.2. The **p-value** is the
# chance, in that no-effect world, of a Z at least as far from 0 as the one observed. "Two-sided" counts both
# directions (benefit and harm). A small p-value means: luck alone rarely gives this. It is **not** the chance that the
# drug does nothing (step 16 returns to this).
#
# **Toy example: the same observed HR with few and with many events.** An observed HR of 0.85 with 250 events gives
# Z = 1.28 and a two-sided p of 0.20: ordinary luck. With 1,000 events the same HR gives Z = 2.57 and p = 0.010.

# %%
observed_hr = 0.85  # the same observed hazard ratio in both toy trials
toy = []  # a list that will collect one row per trial
for events in (250, 1000):  # a small trial and a large one
    se = 2 / np.sqrt(events)  # standard error of ln(HR): the noise
    z_value = -np.log(observed_hr) / se  # signal divided by noise
    p_two_sided = 2 * stats.norm.sf(z_value)  # chance of a Z this far from 0, in either direction, if the drug did nothing
    toy.append((events, se, z_value, p_two_sided))  # keep the row
    print(f"{events:>5} events: SE = {se:.3f}, Z = {z_value:.2f}, two-sided p = {p_two_sided:.3f}")  # show it
if CHECK:  # stop if a quoted number moves
    assert abs(toy[0][2] - 1.28) < 0.005 and abs(toy[1][2] - 2.57) < 0.005, "Z should be 1.28 and 2.57"  # quoted above
    assert abs(toy[0][3] - 0.20) < 0.005 and abs(toy[1][3] - 0.010) < 0.0005, "p should be 0.20 and 0.010"  # quoted above

x = np.linspace(-4, 4, 401)  # 401 points from −4 to 4 for the curve
curve = stats.norm.pdf(x)  # height of the standard Normal curve at each point
fig, ax = plt.subplots(figsize=(6.5, 3.2))  # one chart
ax.plot(x, curve, color=INK, lw=1.6)  # the curve of Z if the drug does nothing
ax.fill_between(x, curve, where=np.abs(x) >= 1.96, color=GREY, lw=0)  # the outer 5%: beyond ±1.96
ax.fill_between(x, curve, where=np.abs(x) >= 2.576, color=NOTE, lw=0)  # the outer 1%: beyond ±2.576
for events, se, z_value, p_two_sided in toy:  # mark the two toy trials
    ax.plot([z_value, z_value], [0, 0.30], color=INK, ls="--", lw=0.8)  # dashed line at the trial's Z
    ax.text(z_value, 0.31, f"{events:,} events\nZ = {z_value:.2f}\np = {p_two_sided:.3f}", ha="center", va="bottom", fontsize=8, color=INK)  # label
ax.text(-3.9, 0.36, "Light grey: the outer 5% (beyond ±1.96)\nDark grey: the outer 1% (beyond ±2.576)", fontsize=8, color=NOTE, va="top")  # key
ax.set_ylim(0, 0.46)  # room for the labels
ax.set_xlim(-4, 4)  # x range
ax.set_yticks([])  # the height itself is not read
ax.grid(False)  # no gridlines on a sketch
ax.set_xlabel("Z if the drug does nothing (higher = more benefit observed)")  # x axis
ax.set_title("An observed HR of 0.85 is ordinary luck with 250 events and rare luck with 1,000")  # takeaway
fig.savefig("figures_step00/fig02_normal_curve_and_p.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig("figures_step00/fig02_normal_curve_and_p.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** The standard Normal curve: how Z is spread if the drug does nothing. Shaded: the results that luck
# alone gives 5% of the time (light grey, beyond ±1.96) and 1% of the time (dark grey, beyond ±2.576). Dashed lines:
# an observed HR of 0.85 with 250 events (Z = 1.28) and with 1,000 events (Z = 2.57). Teaching example; not PREVAIL
# data. Source: Section 4.
#
# **4.6 Power, and the chance of success.** **Power** is the chance that a trial crosses its bar *if* the true HR
# has one given value. The **chance of success** averages the power over what we believe about the true HR. The
# forecast's 68.9% is a chance of success. Steps 12 and 16 show the difference with numbers.
#
# **Words used in the steps.**
#
# | Word | Plain meaning | Step |
# |---|---|---|
# | Event | a patient's first MACE; later ones do not count | 01 |
# | Censored | followed for a time without an event, then no longer observed | 02 |
# | Risk set | everyone still followed and still event-free just before an event | 02 |
# | Log-rank test | compares, at each event, who had it with who could have had it | 02 |
# | Hazard ratio (HR) | event rate on the drug divided by the rate on placebo | 02 |
# | Standard error (SE) | the size of the noise in an estimate | 02 |
# | Z | the result in noise units: signal divided by noise | 02 |
# | p-value | chance of a Z this extreme if the drug did nothing | 10 |
# | Bar | the Z that a result must exceed to count as a win | 10 |
# | mmol/L | the unit of LDL-C in the statin trials; 1 mmol/L = 38.67 mg/dL | 04 |
# | Rate ratio per mmol/L | how much events fall for each mmol/L of LDL-C lowering | 06 |
# | k | the share of the statin-trial benefit that obicetrapib delivers | 07 |
# | World | one simulated version of the truth and of the trial's luck | 11 |
# | Prior, posterior | what you believe before and after the data (Bayesian) | 16 |
#
# **What Section 4 showed.** A chance is a share of simulated worlds. Noise follows the Normal curve. The trial's
# result is summarized as Z, the observed benefit in noise units, and the p-value says how rarely luck alone gives
# such a Z.

# %% [markdown]
# ## Section 5. How the 17 numbers become a forecast
#
# **The question.** What does the model do with the 17 numbers?
#
# **Why it matters.** Every later step feeds one box of this chart. Seeing the whole path first makes each step easier
# to place.
#
# **What we do.** We draw the path of one simulated world, from the inputs to the stop-or-continue decision. Step 11
# repeats it 200,000 times and counts the outcomes.

# %%
from matplotlib.patches import FancyBboxPatch  # rounded boxes for the chart

fig, ax = plt.subplots(figsize=(6.5, 3.9))  # one wide chart
ax.set_xlim(0, 1)  # horizontal room, as a fraction
ax.set_ylim(0, 1)  # vertical room, as a fraction
ax.axis("off")  # a diagram: no axes


def box(x, y, w, h, text, fill):  # draw one rounded box with centred text
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=fill, ec="none"))  # the box
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=INK)  # its text


def arrow(x0, y0, x1, y1):  # draw one arrow between two points
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=NOTE, lw=0.9, shrinkA=0, shrinkB=0))  # the arrow


INPUT_FILL, MODEL_FILL, OUT_FILL = "#EFEBDD", "#EEEEEE", "#E3EFEB"  # light gold (base-case inputs), light grey (method), light teal (outcomes)
inputs = ["Events: 1,200 interim, 1,530 final,\n640 MACE-3 (step 01)", "LDL-C 36.5% of 103 mg/dL,\nworth 1.0 (steps 04-05)",
          "CTT rate ratios by year, mix,\ntiming, 6-month delay (03, 06)", "Statin benefit k = 1.0 ± 0.25;\n10% no benefit (steps 07-08)",
          "MACE-3 gap 0.01-0.07; bars;\ncorrelation 0.71 (steps 09-10)"]  # the five groups of base-case inputs
for i, text in enumerate(inputs):  # one box per group, top to bottom
    y = 0.76 - i * 0.175  # bottom edge of this box
    box(0.0, y, 0.29, 0.14, text, INPUT_FILL)  # input box
    arrow(0.297, y + 0.07, 0.345, 0.70)  # into the model of one world
model = ["One world: does the drug work?\nDraw k; true HR4 and HR3", "Expected Z = −ln(HR) × √D / 2\n(step 02)",
         "Add Normal noise (SD 1);\nZ4 and Z3 correlated 0.71"]  # the model of one world
outs = ["Interim: stop if Z4 > 2.576\nand Z3 > 2.241 (step 10)", "Else final: win if Z4 > 1.97\nwith 1,530 events",
        "Repeat for 200,000 worlds:\nshare of worlds = chance"]  # decision and count
for col_x, texts, fill in [(0.35, model, MODEL_FILL), (0.71, outs, OUT_FILL)]:  # the two right-hand columns
    for i, text in enumerate(texts):  # three boxes, top to bottom
        y = 0.62 - i * 0.255  # bottom edge of this box
        box(col_x, y, 0.29, 0.16, text, fill)  # the box
        if i:  # an arrow from the box above
            arrow(col_x + 0.145, y + 0.255, col_x + 0.145, y + 0.165)  # downward arrow
arrow(0.645, 0.19, 0.705, 0.70)  # from the noisy Z to the interim decision
for x, text in [(0.0, "The base case's inputs"), (0.35, "Model of one world (step 11)"), (0.71, "Decision and count (step 11)")]:  # column headers
    ax.text(x, 0.93, text, fontsize=9, color=INK)  # header
ax.set_title("Each world turns the base case's inputs into a true effect, a noisy test and a decision")  # takeaway title
fig.savefig("figures_step00/fig03_method_map.png", dpi=300, bbox_inches="tight")  # PNG copy at 300 dpi
fig.savefig("figures_step00/fig03_method_map.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 3.** How the forecast works. Gold boxes: the base case's inputs and the steps that argue them. Grey boxes: what
# happens in one simulated world. Teal boxes: the interim and final decisions, and the count over 200,000 worlds. Z4
# and Z3 are the MACE-4 and MACE-3 test statistics; D is the number of events. Source: steps 01-11.
#
# **What Section 5 showed.** Each world draws whether the drug works and how well, turns that into expected test
# statistics, adds noise and applies the bars. The forecast is the share of worlds with each outcome.

# %% [markdown]
# ## Section 6. The 17 numbers of the main case
#
# **The question.** Which numbers make up the base case, where does each come from, and which step makes the case for it?
#
# **Why it matters.** A forecast is only as good as its inputs. Each input must be traceable, labelled and argued.
#
# **What we do.** We type in every numerical assumption of the base case, with its source, its status and the value that the
# measured-inputs scenario (v03) uses instead. Status is one of: *observed* (measured in a trial), *company statement*,
# *secondary* (a broker note, cited only by its date), *meeting notes* (the user's notes of a management meeting),
# *assumed* (a modelling choice) or *modelled* (an output). "3 Dec model" means the patient-level model behind the
# analysis of 3 December 2026.
#
# **Toy example: why labels matter.** Two inputs can both read "36.5%". One measured in a trial and one taken from a
# summary are not equally strong. The status column says which is which.

# %%
MAP = pd.read_csv(io.StringIO("""no|number|base_case|source|status|step|scenario_v03
1|LDL-C lowering, placebo-adjusted|36.5% for the whole trial|a broker note of 18 May 2026 (pooled obicetrapib trials); company: 35-40% (investor presentation 4 Nov 2026, slide 3)|secondary; company statement|04|31.5% in year 1, then 24.0-30.2% losing 0-4% a year
2|Benefit per mmol/L relative to statin trials (k)|1.00 +/- 0.25|working assumption of 3 Dec 2026; spread from the 3 Dec model|assumed|07|0.59 +/- 0.20
3|Lipid worth of each point of LDL-C lowering|1.00 (LDL-C at face value)|working assumption of 3 Dec 2026|assumed|05|0.78 +/- 0.15 (apoB-centred)
4|Benefit in the first 6 months|none|broker notes of 18 May and 13 Sep 2026 (curves separate at about day 200); company: Investor Day slide 89|secondary; company statement|06|CTT year 0-1 values from day 0
5|Benefit per mmol/L by event type and year|five event types; years 1, 2, 3 on|a broker note of 8 Sep 2026 reproducing CTT 2010 (years 1 and 2); 3 Dec model (five types; year 3 on)|secondary; assumed|06|CTT web appendix values for years 0-1 to 5+
6|Event mix and timing|3 Dec model shares by type and half-year|3 Dec model|assumed|03, 06|v03 accrual model by follow-up year
7|MACE-3 effect against MACE-4|MACE-3 HR 0.01-0.07 below MACE-4's|working rule of 2 Dec 2026; a broker note of 8 Sep 2026|secondary; assumed|09|log ratio 1.23 +/- 0.16 (six trials)
8|MACE-4 events at the interim|1,200|moderator's arithmetic at the conference of 30 Nov 2026; company: more than 950|company statement (lower bound)|01|median 1,210 (1,087-1,337)
9|MACE-4 events at the final|1,530|company: 25-30% more events (transcript 30 Nov 2026)|company statement|01|1.25-1.30 times the interim
10|MACE-3 events at the interim|640 (53% of MACE-4)|3 Dec model; BROADWAY: 63 hard of 114 MACE-4 events (55%)|assumed; observed check|01|50-65% of MACE-4
11|MACE-4 interim bar|p < 0.01 two-sided|company (transcript 30 Nov 2026)|company statement|10|p < 0.01 two-sided
12|MACE-3 interim bar|p < 0.025 two-sided|user's notes of a management meeting (2 Dec 2026); CEO: lower than MACE-4's (9 Jun 2026)|meeting notes; company statement|10|O'Brien-Fleming-type at t (about p < 0.027)
13|Correlation of the two tests|0.71|3 Dec model (simulated patients)|modelled|10|square root of D3/D4 (about 0.77)
14|Final MACE-4 bar|z 1.97 (keeps 2.5% one-sided overall)|calculated|modelled|10|same rule
15|Chance the drug does nothing|10%|ACCELERATE (LDL-C fell, no benefit)|assumed|08|10%
16|BROADWAY's MACE result as evidence|not used|3 Dec model did not use it|assumed|08|used as a weight
17|Baseline LDL-C|103 mg/dL|company (investor presentation 4 Nov 2026, slide 25)|company statement|04|103 mg/dL
"""), sep="|", dtype={"step": str})  # the 17 numbers of the base case, with source, status, the step that argues each, and the v03 value
display(MAP)  # show the map
if CHECK:  # stop if a quoted number moves
    assert len(MAP) == 17  # 17 numbers, as quoted
    assert (MAP.base_case == MAP.scenario_v03).sum() == 3  # three numbers are word-for-word the same in both (rows 11, 15 and 17)

# %% [markdown]
# **What it shows.** The base case rests on 17 numbers. Several are the same as, or close to, the measured-inputs scenario's
# (rows 8-11, 14, 15, 17). The numbers that separate the base case from the measured-inputs scenario are the LDL-C lowering (row 1), the benefit per
# mmol/L (row 2), the lipid worth (row 3) and the way the effect builds over time (rows 4-6). Two inputs are secondary:
# the 36.5% and the table of years 1 and 2 both came from broker notes. Steps 04-07 check each against primary sources.
#
# **What Section 6 showed.** The base case has 17 numerical assumptions; steps 01-10 make the case for each and give the
# counter-evidence. Four of them separate the base case from the measured-inputs scenario: LDL-C lowering, benefit per mmol/L,
# lipid worth and the timing of the effect.

# %% [markdown]
# ### Check yourself
#
# 1. Step 11 has an array `stop` with one True or False per world. Which single expression gives the chance of a stop?
#
# <details><summary>Answer</summary>
#
# `stop.mean()`: the mean of True/False values is the share that is True (Section 3.5).
#
# </details>
#
# 2. A trial observes HR 0.90 with 400 events. What are the SE of ln(HR) and Z?
#
# <details><summary>Answer</summary>
#
# SE = 2 / √400 = 0.10. Z = −ln(0.90) / 0.10 = 1.05. That is well inside the middle 95% of the no-effect curve, so
# luck alone often gives it.
#
# </details>
#
# 3. A two-sided p-value is 0.01. Does that mean a 1% chance that the drug does nothing?
#
# <details><summary>Answer</summary>
#
# No. It means: if the drug did nothing, luck would give a result this extreme 1% of the time. The chance that the
# drug does nothing also depends on what was believed before the trial (step 16).
#
# </details>
#
# ### Try one change
#
# In Section 4.4, change `observed_hr = 0.85` to `0.80` and run the cell again. **Predict first:** does Z go up or
# down, and by more for 250 events or for 1,000? The next cell does the change for you.

# %%
for events in (250, 1000):  # the same two toy trials
    z_085 = -np.log(0.85) * np.sqrt(events) / 2  # Z with an observed HR of 0.85
    z_080 = -np.log(0.80) * np.sqrt(events) / 2  # Z with an observed HR of 0.80
    print(f"{events:>5} events: Z goes from {z_085:.2f} to {z_080:.2f} (+{z_080 - z_085:.2f})")  # the change is larger with more events

# %% [markdown]
# **Answer.** Z goes up in both trials, because the observed benefit is larger. It goes up by twice as much with 1,000
# events as with 250, because Z grows with the square root of the event count (√1,000 / √250 = 2).

# %% [markdown]
# ### What step 00 passes on
#
# The rows below go to the ledger `outputs/inputs_ledger.csv`. Each row has a name, a value (as text, so lists
# survive), a unit, a status, a source and the measured-inputs scenario's value.

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("version", VERSION, "label", "setting", "Step 00", "v03"),
    ("as_of", AS_OF, "date", "setting", "Step 00", AS_OF),
    ("seed", SEED, "integer", "setting", "Step 00", SEED),
    ("toy_seed", TOY_SEED, "integer", "setting", "Step 00", TOY_SEED),
    ("n_worlds", N_WORLDS, "simulated worlds", "setting", "Step 00", N_WORLDS),
    ("headline_typed_pct", dict(zip(HEADLINE.outcome, HEADLINE.base_case)), "the base case headline chances typed in Section 1, %", "typed; checked in step 15", "Steps 11, 13, 15", dict(zip(HEADLINE.outcome, HEADLINE.alternative))),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per input
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text, so numbers, text and lists all survive the CSV
rows["alternative"] = rows["alternative"].map(json.dumps)  # the same for the scenario's value
MAP.to_csv("outputs/table_base_case_map.csv", index=False)  # save the map for the reader
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str) if ledger_file.exists() else rows.iloc[0:0]  # earlier rows, if any
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 00 showed.** Under the base case the interim stops for efficacy in about 2 of 3 worlds; under the measured
# alternative in about 1 of 8. Every step uses seed 20261208 and 200,000 worlds and reads earlier results from the
# ledger. The base case rests on 17 numbers; steps 01-10 argue them one by one.
