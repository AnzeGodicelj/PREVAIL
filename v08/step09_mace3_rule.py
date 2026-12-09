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
# # PREVAIL step 09: The MACE-3 effect against the MACE-4 effect
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case number 7: the MACE-3 hazard ratio is 0.01 to 0.07 below the MACE-4 hazard ratio.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** The trial can stop early only if two endpoints cross their bars: MACE-4 and the narrower MACE-3. The forecast builds the MACE-4 effect from the evidence and then needs a rule for the MACE-3 effect.
#
# **Words used here** (see also step 00, Section 4): gap (MACE-4 hazard ratio minus MACE-3 hazard ratio), log ratio (ln of one hazard ratio divided by ln of the other).
#
# **Python used here** (step 00, Section 3 has the basics): nothing new.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # read small text tables typed into this notebook
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display, Image  # show tables and source screenshots

THIS_STEP = "09"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
ALT_LEDGER = pd.read_csv("inputs/v03_inputs_ledger.csv", dtype=str)  # inputs of the measured-inputs scenario (v03)
ALT = dict(zip(ALT_LEDGER.name, ALT_LEDGER.value.map(json.loads)))  # alternative input name -> value
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 09. The MACE-3 effect against the MACE-4 effect
#
# **The question.** How much stronger, or weaker, is obicetrapib's effect on MACE-3 than on MACE-4?

# %% [markdown]
# ## Section 1. Base case: MACE-3's HR is 0.01 to 0.07 below MACE-4's
#
# **Why it matters.** A stop needs MACE-3 to cross its own bar too (step 10), with only about half as many events. A
# stronger MACE-3 effect makes that easier.
#
# **Where it comes from.** A working rule of 2 December 2026, based on a broker note of 8 September 2026 (secondary;
# assumed). In each world, MACE-3's HR = MACE-4's HR minus a gap drawn evenly between 0.01 and 0.07 (never below 0.3).
#
# **The case for it.** In six recent outcome trials, the 3-point HR was equal to or below the wider composite's HR in
# every one: the gap ran from 0 (REVEAL) to 0.06 (VESALIUS-CV), 0.03 on average (table below; trial papers).
# Management says MACE-3 usually ends better than MACE-4 (fireside chat after the AHA 2026 meeting).
#
# **Toy example.** If MACE-4's HR is 0.80 and the gap is 0.04, MACE-3's HR is 0.76.

# %%
print(f"Toy: 0.80 - 0.04 = {0.80 - 0.04:.2f}")  # toy result
PAIRS = pd.read_csv(io.StringIO("""trial|hr3|hr4|source
FOURIER|0.80|0.83|NEJM 2017;376:1713-22, Table 2 p.1718
VESALIUS-CV|0.75|0.81|NEJM 2026;394:117-28, abstract p.117
CLEAR Outcomes|0.85|0.87|NEJM 2023;388:1353-64, abstract p.1353
IMPROVE-IT|0.90|0.928|NEJM 2015;372:2387-97, Table 2 p.2393
REVEAL|0.93|0.93|NEJM 2017;377:1217-27, Figure 2 p.1224
ACCELERATE|0.97|1.01|NEJM 2017;376:1933-42, Table 2 p.1939
"""), sep="|")  # 3-point and wider-composite HRs in the same trial (observed); composites as in v03 step 09
PAIRS["gap"] = PAIRS.hr4 - PAIRS.hr3  # wider-composite HR minus 3-point HR
PAIRS["log_ratio"] = np.where(PAIRS.hr4 < 1, np.log(PAIRS.hr3) / np.log(PAIRS.hr4), np.nan)  # ln HR3 / ln HR4 (undefined at HR4 >= 1)
display(PAIRS.round(3))  # show the table
GAP_MEAN = float(PAIRS.gap.mean())  # mean gap, six trials
print(f"Gap: {PAIRS.gap.min():.2f} to {PAIRS.gap.max():.2f}, mean {GAP_MEAN:.3f}; the base case's rule: 0.01 to 0.07, mean 0.04")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(PAIRS.gap.min()) < 1e-9 and abs(PAIRS.gap.max() - 0.06) < 1e-9 and abs(GAP_MEAN - 0.03) < 0.002  # quoted above
    assert abs(ALT["mace3_log_ratio"][0] - 1.23) < 0.005  # the scenario's log ratio, quoted below

# %%
display(Image(filename="sources/src_vesalius_abstract.png", width=487))  # VESALIUS-CV abstract

# %% [markdown]
# *Source.* Bohula EA et al. VESALIUS-CV. N Engl J Med 2026;394:117-28, abstract (Results), page 117. Peer-reviewed.
# The other trials' pages are in the table; their screenshots are in `sources/` and in v03 step 09.
#
# **What Section 1 showed.** In six outcome trials the 3-point HR was 0 to 0.06 below the wider composite's (0.03 on
# average). The base case's gap of 0.01 to 0.07 (0.04 on average) sits at the upper end of that range.

# %% [markdown]
# ## Section 2. The counter-evidence: BROADWAY's first year, and the form of the rule
#
# **The question.** Does obicetrapib's own data fit a stronger MACE-3 effect, and does the form of the rule matter?
#
# **The evidence.**
#
# 1. **BROADWAY.** Management gave a MACE-3 HR of 0.95 against 0.79 for MACE-4 (transcript, 30 November 2026). Stroke
#    went the wrong way (5 placebo, 14 obicetrapib; HR 1.39), and most of the early benefit was in revascularization
#    (HR 0.72; slide 21). These are 63 hard-event counts in both arms, so noise explains a lot.
# 2. **The form.** An absolute gap gives a larger relative boost when the MACE-4 effect is small. The measured
#    alternative uses a ratio on the log scale: ln HR3 = r × ln HR4, with r = 1.23 ± 0.16 from five of the six trials.
#    At MACE-4 HR 0.80 the two forms agree; at 0.92 the gap rule gives a stronger MACE-3 effect.

# %%
for hr4 in (0.80, 0.92):  # two MACE-4 HRs
    rule = hr4 - 0.04  # the base case at its mean gap
    ratio = np.exp(ALT["mace3_log_ratio"][0] * np.log(hr4))  # the scenario's log ratio
    print(f"MACE-4 HR {hr4:.2f}: MACE-3 HR {rule:.3f} (the base case rule) against {ratio:.3f} (log ratio 1.23)")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(np.exp(ALT["mace3_log_ratio"][0] * np.log(0.80)) - 0.760) < 0.001  # the two agree at 0.80 (0.760)
    assert abs(np.exp(ALT["mace3_log_ratio"][0] * np.log(0.92)) - 0.902) < 0.001  # 0.902 against 0.880 at 0.92

# %%
fig, ax = plt.subplots()  # one chart
hr4 = np.linspace(0.70, 1.02, 100)  # MACE-4 HRs
ax.plot(hr4, hr4, color=GREY, lw=1.0)  # equal effects
ax.fill_between(hr4, hr4 - 0.07, hr4 - 0.01, color=GOLD, alpha=0.3, lw=0)  # the base case: gap 0.01-0.07
ax.plot(hr4, hr4 - 0.04, color=GOLD, lw=2.2)  # the base case mean gap
r_mean, r_sd = ALT["mace3_log_ratio"]  # the scenario's log ratio and spread
ax.plot(hr4, np.exp(r_mean * np.log(hr4)), color=NOTE, ls="--", lw=1.4)  # alternative: log ratio
ax.plot(PAIRS.hr4, PAIRS.hr3, "o", color=INK, ms=6, mec="white", mew=1.0)  # the six trials
for r in PAIRS.itertuples():  # trial labels
    ax.text(r.hr4 + 0.006, r.hr3 - 0.016, r.trial, fontsize=8, color=INK, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85))  # label on a white patch, legible over the lines
ax.plot(0.79, 0.95, "D", color=TEAL, ms=7, mec="white", mew=1.0)  # BROADWAY, management's numbers
ax.text(0.797, 0.95, "BROADWAY year 1 (management;\n63 hard-event counts)", fontsize=8, color=INK, va="center")  # label
for yk, style, label in [(0.665, dict(color=GOLD, lw=2.2), "Base case: gap 0.01-0.07 (band), mean 0.04"),
                         (0.635, dict(color=NOTE, lw=1.4, ls="--"), "Scenario: ln HR3 = 1.23 × ln HR4"),
                         (0.605, dict(color=GREY, lw=1.0), "Equal effects")]:  # key
    ax.plot([0.875, 0.895], [yk, yk], **style)  # line sample
    ax.text(0.90, yk, label, fontsize=8, va="center", color=INK)  # key text
ax.set_xlim(0.70, 1.03)  # x range
ax.set_ylim(0.58, 1.03)  # y range
ax.set_xlabel("MACE-4 (wider composite) hazard ratio (lower = more benefit)")  # x axis
ax.set_ylabel("MACE-3 (3-point) hazard ratio")  # y axis
ax.set_title("In six outcome trials the 3-point effect was as strong or stronger; BROADWAY's first year was not")  # takeaway
fig.savefig(FIG_DIR / "fig01_mace3_vs_mace4.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_mace3_vs_mace4.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** In six outcome trials the 3-point HR sat at or below the wider composite's; BROADWAY's first year did
# not. Black dots: 3-point against wider-composite HR in the same trial (observed). Gold band and line: the base case's rule
# (gap 0.01-0.07, mean 0.04). Dashed dark grey line: the measured-inputs scenario (ln HR3 = 1.23 × ln HR4). Light grey
# line: equal effects. Teal diamond: BROADWAY year 1 as given by management (63 hard-event counts). Source: trial papers (table);
# transcript 30 Nov 2026; investor presentation 4 Nov 2026, slide 21.
#
# **What it shows.** Near the base case's central MACE-4 HR (0.80), the gap rule and the log ratio give the same MACE-3 HR
# (0.76). They differ only when the effect is weak, where the gap rule is a little more generous. BROADWAY's first year
# is the one point above the line, on few events. Step 14 shows that replacing the rule with the log ratio changes
# the base case's stop chance by about 1.5 points.
#
# **What Section 2 showed.** The base case's MACE-3 rule fits the six outcome trials and agrees with the measured
# alternative's ratio at the base case's central effect. BROADWAY's first year points the other way, on small numbers.

# %% [markdown]
# ### Check yourself
#
# 1. MACE-4's hazard ratio is 0.80 and the gap is 0.04. What is MACE-3's?
#
# <details><summary>Answer</summary>
#
# 0.80 − 0.04 = 0.76.
#
# </details>
#
# 2. MACE-3 has a stronger effect in the base case. Why can it still be the harder test to pass?
#
# <details><summary>Answer</summary>
#
# It has about half the events (640 against 1,200), so its noise is larger: 2 / √640 = 0.079 against 2 / √1,200 = 0.058.
#
# </details>
#
# ### Try one change
#
# **Predict:** if the gap were 0 (the same hazard ratio for both endpoints), how much lower would the expected MACE-3 Z be at a MACE-4 hazard ratio of 0.80? The next cell computes both.

# %%
d3 = VALUE["d3_interim"]  # MACE-3 events at the interim (step 01)
for gap in (0.04, 0.0):  # the base case's mean gap, and no gap
    print(f"Gap {gap:.2f}: MACE-3 HR {0.80 - gap:.2f}; expected Z3 = {-np.log(0.80 - gap) * np.sqrt(d3) / 2:.2f}")  # signal x sqrt(events) / 2

# %% [markdown]
# **Answer.** About 0.65 lower (3.47 against 2.82): the gap is worth two thirds of a noise unit on the test that has the fewest events.

# %% [markdown]
# ### What step 09 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("mace3_gap", [0.01, 0.07], "MACE-4 HR minus MACE-3 HR, drawn evenly", "secondary; assumed", "working rule of 2 Dec 2026; a broker note of 8 Sep 2026", ALT["mace3_log_ratio"]),
    ("mace3_hr_floor", 0.3, "lowest MACE-3 HR allowed", "assumed", "3 Dec model", "not needed"),
    ("mace3_gap_six_trials", [round(float(PAIRS.gap.min()), 3), round(GAP_MEAN, 4), round(float(PAIRS.gap.max()), 3)], "min, mean, max of the observed gap", "observed", "six outcome trials (Step 09 table)", "same"),
    ("mace3_log_ratio_alt", ALT["mace3_log_ratio"], "ln HR3 / ln HR4, mean and SD (for step 14)", "observed in five trials", "v03 step 09", "used by the scenario"),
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
# **What Step 09 showed.** The base case sets MACE-3's HR 0.01-0.07 below MACE-4's; six outcome trials showed gaps of 0 to
# 0.06. At the base case's central effect the rule and the scenario's log ratio agree (MACE-3 HR 0.76).
