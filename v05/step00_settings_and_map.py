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
# # PREVAIL step 00: Settings and the map of the main case
#
# **Version v05, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
#
# **The main forecast is case A**: the 17 numbers of the analysis of 3 December 2026 (user decision, 8 December
# 2026). Each step gives one of these numbers, the case for it and the counter-evidence. The forecast of v02 and v03,
# built on measured values, is the **measured alternative**. Its notebooks stay unchanged in the folder `v03/`; step 14
# compares the two.
#
# **What changed in v05.** Only the charts: each now states its finding in its title, uses one colour per entity
# across all steps, and nine new charts show the method and the results. No forecast number changed.
#
# **Colours in every chart.** Plum = placebo. Teal = obicetrapib (its trial arm and its own trials). Gold = case A,
# the main forecast. Dark grey, with dashed lines or open markers = the measured alternative. Black = other trials and
# statistical bars.
#
# **What this step solves.** Which settings every step uses, and which step justifies each of the 17 numbers.
#
# **How the steps fit together.** Each step is a complete notebook. It defines everything it uses. There are no
# shared functions and no hidden code. A step reads the numbers that earlier steps found from one table,
# `outputs/inputs_ledger.csv` (the **ledger**), and adds its own rows to it. So you can run the steps in order, or open
# any one step and run it alone: the kit ships with a full ledger.
#
# | Step | What it solves | Case A numbers (Section 1 table) |
# |---|---|---|
# | 00 | settings, seeds, this map | - |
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
# | 14 | case A against the measured alternative, one number at a time | - |
# | 15 | frozen forecast, scoring, sources | - |

# %% [markdown]
# ## Step 00. Settings and the map of the main case
#
# **The question.** Which settings control every number, and where does each number of the main case come from?

# %% [markdown]
# ## Section 0. Settings
#
# **The question.** Which settings control every number in the steps?
#
# **Why it matters.** A reader must be able to change one number and run the steps again. Each step sets up its own
# tools with the same few lines, so you can read any step alone.
#
# **What we do.** We set the version, the date, the random seeds and the number of simulated worlds. We load the font
# and the chart style. We define `CHECK`: when it is `True`, the run stops if a number quoted in the text moves. Set it
# to `False` at the top of a step to explore other inputs; the checks are then skipped.
#
# **Toy example: why a seed.** A computer makes "random" numbers from a start value, the seed. The same seed gives the
# same numbers on every computer, so every result can be checked.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # read small text tables typed into this notebook
import json  # write the ledger values as text
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display, Markdown  # show tables and text

THIS_STEP = "00"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it, so charts use Roboto Condensed
plt.style.use("prevail.mplstyle")  # one chart style for every step (sizes, gridlines, no top or right frame)
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); case A; light grey; text; notes and the measured alternative
Path("outputs").mkdir(exist_ok=True)  # folder for the ledger and results
Path("figures_step00").mkdir(exist_ok=True)  # folder for this step's chart

VERSION = "v05"  # version of this delivery
AS_OF = "2026-12-08"  # freeze date; no PREVAIL outcome data are public on this date
SEED = 20261208  # seed of the model's random numbers (the same as in v01-v03, so the draws match)
TOY_SEED = 7  # separate seed for toy examples, so toys never move the model's numbers
N_WORLDS = 200_000  # simulated possible worlds; Monte Carlo error on a probability is below 0.25 points

toy_a = np.random.default_rng(TOY_SEED).random(3)  # toy: three numbers from seed 7
toy_b = np.random.default_rng(TOY_SEED).random(3)  # toy: the same seed again
print(f"Toy: seed 7 gives {np.round(toy_a, 3)} and again {np.round(toy_b, 3)}")  # the same numbers twice
print(f"Version {VERSION}, frozen {AS_OF}, {N_WORLDS:,} worlds, seed {SEED}")  # confirm the settings
if CHECK:  # stop if a quoted number moves
    assert np.array_equal(toy_a, toy_b)  # the same seed gives the same numbers

# %% [markdown]
# **What Section 0 showed.** Every step uses seed 20261208 and 200,000 simulated worlds. The same seed gives the same
# numbers on any computer.

# %% [markdown]
# ## Section 0b. How the 17 numbers become a forecast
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


INPUT_FILL, MODEL_FILL, OUT_FILL = "#EFEBDD", "#EEEEEE", "#E3EFEB"  # light gold (case A inputs), light grey (method), light teal (outcomes)
inputs = ["Events: 1,200 interim, 1,530 final,\n640 MACE-3 (step 01)", "LDL-C 36.5% of 103 mg/dL,\nworth 1.0 (steps 04-05)",
          "CTT rate ratios by year, mix,\ntiming, 6-month delay (03, 06)", "Statin benefit k = 1.0 ± 0.25;\n10% no benefit (steps 07-08)",
          "MACE-3 gap 0.01-0.07; bars;\ncorrelation 0.71 (steps 09-10)"]  # the five groups of case A inputs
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
for x, text in [(0.0, "Case A's inputs"), (0.35, "Model of one world (step 11)"), (0.71, "Decision and count (step 11)")]:  # column headers
    ax.text(x, 0.93, text, fontsize=9, color=INK)  # header
ax.set_title("Each world turns case A's inputs into a true effect, a noisy test and a decision")  # takeaway title
fig.savefig("figures_step00/fig01_method_map.png", dpi=300, bbox_inches="tight")  # PNG copy at 300 dpi
fig.savefig("figures_step00/fig01_method_map.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** How the forecast works. Gold boxes: case A's inputs and the steps that argue them. Grey boxes: what
# happens in one simulated world. Teal boxes: the interim and final decisions, and the count over 200,000 worlds. Z4
# and Z3 are the MACE-4 and MACE-3 test statistics; D is the number of events. Source: steps 01-11.
#
# **What Section 0b showed.** Each world draws whether the drug works and how well, turns that into expected test
# statistics, adds noise and applies the bars. The forecast is the share of worlds with each outcome.

# %% [markdown]
# ## Section 1. The 17 numbers of the main case
#
# **The question.** Which numbers make up case A, where does each come from, and which step makes the case for it?
#
# **Why it matters.** A forecast is only as good as its inputs. Each input must be traceable, labelled and argued.
#
# **What we do.** We type in every numerical assumption of case A, with its source, its status and the value that the
# measured alternative (v03) uses instead. Status is one of: *observed* (measured in a trial), *company statement*,
# *secondary* (a broker note, cited only by its date), *meeting notes* (the user's notes of a management meeting),
# *assumed* (a modelling choice) or *modelled* (an output). "3 Dec model" means the patient-level model behind the
# analysis of 3 December 2026.
#
# **Toy example: why labels matter.** Two inputs can both read "36.5%". One measured in a trial and one taken from a
# summary are not equally strong. The status column says which is which.

# %%
MAP = pd.read_csv(io.StringIO("""no|number|case_a|source|status|step|alternative_v03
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
"""), sep="|", dtype={"step": str})  # the 17 numbers of case A, with source, status, the step that argues each, and the v03 value
display(MAP)  # show the map
if CHECK:  # stop if a quoted number moves
    assert len(MAP) == 17  # 17 numbers, as quoted
    assert (MAP.case_a == MAP.alternative_v03).sum() == 3  # three numbers are word-for-word the same in both (rows 11, 15 and 17)

# %% [markdown]
# **What it shows.** Case A rests on 17 numbers. Several are the same as, or close to, the measured alternative's
# (rows 8-11, 14, 15, 17). The numbers that separate the two forecasts are the LDL-C lowering (row 1), the benefit per
# mmol/L (row 2), the lipid worth (row 3) and the way the effect builds over time (rows 4-6). Two inputs are secondary:
# the 36.5% and the table of years 1 and 2 both came from broker notes. Steps 04-07 check each against primary sources.
#
# **What Section 1 showed.** Case A has 17 numerical assumptions; steps 01-10 make the case for each and give the
# counter-evidence. Four of them separate case A from the measured alternative: LDL-C lowering, benefit per mmol/L,
# lipid worth and the timing of the effect.

# %% [markdown]
# ### What step 00 passes on
#
# The rows below go to the ledger `outputs/inputs_ledger.csv`. Each row has a name, a value (as text, so lists
# survive), a unit, a status, a source and the measured alternative's value.

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("version", VERSION, "label", "setting", "Step 00", "v03"),
    ("as_of", AS_OF, "date", "setting", "Step 00", AS_OF),
    ("seed", SEED, "integer", "setting", "Step 00", SEED),
    ("toy_seed", TOY_SEED, "integer", "setting", "Step 00", TOY_SEED),
    ("n_worlds", N_WORLDS, "simulated worlds", "setting", "Step 00", N_WORLDS),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per input
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text, so numbers, text and lists all survive the CSV
rows["alternative"] = rows["alternative"].map(json.dumps)  # the same for the alternative's value
MAP.to_csv("outputs/table_case_a_map.csv", index=False)  # save the map for the reader
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str) if ledger_file.exists() else rows.iloc[0:0]  # earlier rows, if any
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 00 showed.** Every step uses seed 20261208 and 200,000 worlds and reads earlier results from the ledger.
# Case A rests on 17 numbers; steps 01-10 argue them one by one.
