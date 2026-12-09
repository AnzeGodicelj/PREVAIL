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
# # PREVAIL step 03: What MACE-4 counts, and the mix of event types
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case number 6, first part: the share of MACE-4 events of each type (CHD death,
# non-fatal MI, ischaemic stroke, urgent and other coronary revascularization), in year 1 and later.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** MACE-4 is a basket of five kinds of event. LDL-C lowering does not cut each kind by the same amount (step 06), so the forecast must know how much of the basket each kind fills.
#
# **Words used here** (see also step 00, Section 4): composite endpoint (the first of several kinds of event), revascularization (a stent or a bypass operation; urgent or planned), hard events (coronary death, heart attack, stroke).
#
# **Python used here** (step 00, Section 3 has the basics): a table typed in as text and read with `pd.read_csv(io.StringIO(...))`; `table.column.isin([...])` marks the rows whose value is in a list.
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

THIS_STEP = "03"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 03. What MACE-4 counts, and the mix of event types
#
# **The question.** Which events does MACE-4 count, and what share of them is each type?

# %% [markdown]
# ## Section 1. The 2026 endpoint change
#
# **The question.** What did widening "urgent coronary revascularization" to "all coronary revascularization" add?
#
# **Why it matters.** More events give more power. But if elective procedures respond less to the drug, they dilute
# the hazard ratio. The base case gives each revascularization type its own benefit per mmol/L (step 06).
#
# **What we do.** FOURIER (evolocumab) reports urgent and elective revascularizations separately in its placebo arm.
# We count how many patients had only elective ones.
#
# **Toy example: adding a softer event type.** A trial has 100 hard events with HR 0.80 and adds 30 elective
# procedures with HR 0.90. The composite has 130 events with a log HR of (100 × ln 0.80 + 30 × ln 0.90) / 130 =
# ln 0.82. The expected Z changes by √(130/100) × ln 0.822 / ln 0.80 = 1.00: more events and a weaker effect give about
# the same power.

# %%
toy_lhr = (100 * np.log(0.80) + 30 * np.log(0.90)) / 130  # toy: event-weighted log HR of the wider composite
toy_gain = np.sqrt(130 / 100) * toy_lhr / np.log(0.80)  # toy: ratio of the expected Z, wider against narrower
print(f"Toy: composite HR = {np.exp(toy_lhr):.3f}; expected Z changes by a factor {toy_gain:.2f}")  # 0.822 and 1.00

# %%
display(Image(filename="sources/src_invday_slide87_endpoints.png", width=620))  # endpoint change

# %% [markdown]
# *Source.* NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 87 (change of the MACE-3 and MACE-4 definitions).
# Company statement.

# %%
display(Image(filename="sources/src_fourier_tab2.png", width=620))  # FOURIER Table 2

# %% [markdown]
# *Source.* Sabatine MS et al. Evolocumab and clinical outcomes in patients with cardiovascular disease (FOURIER).
# N Engl J Med 2017;376:1713-22, Table 2, page 1718. Peer-reviewed.

# %%
FOURIER_URGENT, FOURIER_ANY_REVASC = 547, 965  # placebo patients with an urgent / any coronary revascularization (Table 2)
FOURIER_CTTC = 1512  # placebo patients with coronary death, MI, stroke or any coronary revascularization (Table 2)
FOURIER_MI, FOURIER_STROKE = 639, 262  # placebo patients with MI and with stroke (Table 2)
elective_only = FOURIER_ANY_REVASC - FOURIER_URGENT  # at most this many patients had only elective procedures
overlap = FOURIER_CTTC / (FOURIER_MI + FOURIER_STROKE + FOURIER_ANY_REVASC)  # share of component counts that are first events
ADDED_LOW = elective_only * overlap / FOURIER_CTTC  # added events if electives were first events as often as other components
ADDED_HIGH = elective_only / (FOURIER_CTTC - elective_only)  # added events if every elective-only patient was a first event
print(f"Elective-only revascularization patients in FOURIER placebo: {elective_only}")  # 418
print(f"Events added by counting elective procedures: {ADDED_LOW:.0%} to {ADDED_HIGH:.0%} of the narrower count")  # 22% to 38%
if CHECK:  # stop if a quoted number moves
    assert elective_only == 418  # quoted below
    assert abs(ADDED_LOW - 0.22) < 0.01 and abs(ADDED_HIGH - 0.38) < 0.01, (ADDED_LOW, ADDED_HIGH)  # quoted below

# %% [markdown]
# **What it shows.** In FOURIER's placebo arm, at most 418 patients had only elective procedures. Counting them adds
# about 22% to 38% to the narrower count (modelled from FOURIER placebo counts). The company later said "about 20%"
# (Goldman Sachs conference, 9 June 2026). In FOURIER, the elective HR (0.83) was weaker than the urgent HR (0.73).
#
# **What Section 1 showed.** The 2026 change adds about 20-38% more MACE-4 events, mostly elective procedures that
# respond a little less to LDL-C lowering. It raises the power for MACE-4 and does nothing for MACE-3.

# %% [markdown]
# ## Section 2. Base case: the mix of event types
#
# **The question.** What share of MACE-4 events is each type, in year 1 and later?
#
# **Why it matters.** Each type responds differently to LDL-C lowering (step 06). The MACE-4 effect is the
# event-weighted mix of the five types.
#
# **Where it comes from.** The 3 Dec model (assumed). It split MACE-4 into five types, with one mix for year 1 and one
# for later years.
#
# **The case for it.** We check the mix against three facts. (1) Other (elective) revascularization is 21.9% of
# year-1 events. Removing it would leave 78.1%, so it adds 0.219 / 0.781 = 28% to the narrower count: inside FOURIER's
# 22-38%. (2) Hard events (CHD death, MI, stroke) are 46% of year-1 events and 54% later; in BROADWAY's first year they
# were 55% of the MACE-4 count (step 01), and the base case's interim count uses 53%. (3) Hard events become a larger share
# later, as patients who need a stent get one early.
#
# **Toy example: a mix.** If 30% of events fall by 30% and 70% fall by 10%, the composite falls by about
# 1 − (0.3 × 0.70 + 0.7 × 0.90) = 16%.

# %%
print(f"Toy: 1 - (0.3 x 0.70 + 0.7 x 0.90) = {1 - (0.3 * 0.70 + 0.7 * 0.90):.0%}")  # toy result
MIX = pd.read_csv(io.StringIO("""event_type,share_year1,share_later
CHD death,0.102,0.128
non-fatal MI,0.251,0.268
ischaemic stroke,0.111,0.140
urgent coronary revascularization,0.317,0.299
other coronary revascularization,0.219,0.165
"""))  # 3 Dec model: share of MACE-4 events of each type (assumed)
display(MIX)  # show the mix
hard = MIX.event_type.isin(["CHD death", "non-fatal MI", "ischaemic stroke"])  # the MACE-3 types
HARD_Y1, HARD_LATER = MIX.share_year1[hard].sum(), MIX.share_later[hard].sum()  # hard-event share in year 1 and later
OTHER_REV_Y1 = float(MIX.share_year1[MIX.event_type == "other coronary revascularization"].iloc[0])  # elective share, year 1
ADDED_BASE_CASE = OTHER_REV_Y1 / (1 - OTHER_REV_Y1)  # events added by counting elective procedures
STROKE_OF_HARD = MIX.share_year1[2] / HARD_Y1  # stroke share of hard events, year 1
print(f"Hard-event share: year 1 {HARD_Y1:.3f}, later {HARD_LATER:.3f}; elective procedures add {ADDED_BASE_CASE:.0%}; stroke is {STROKE_OF_HARD:.0%} of hard events")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(MIX.share_year1.sum() - 1) < 1e-9 and abs(MIX.share_later.sum() - 1) < 1e-9  # each mix adds to 1
    assert abs(HARD_Y1 - 0.464) < 1e-9 and abs(HARD_LATER - 0.536) < 1e-9  # quoted as 46% and 54%
    assert abs(ADDED_BASE_CASE - 0.28) < 0.005 and ADDED_LOW < ADDED_BASE_CASE < ADDED_HIGH  # quoted as 28%, inside 22-38%
    assert abs(STROKE_OF_HARD - 0.24) < 0.005  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
y = np.arange(len(MIX))[::-1]  # one row per event type, first type at the top
LIGHT_GOLD, DARK_GOLD = "#D8D0B2", "#8C7F4F"  # an ordinal ramp of the base case's gold: year 1 lighter, later darker
ax.barh(y + 0.19, 100 * MIX.share_year1, height=0.34, color=LIGHT_GOLD, label="Year 1")  # year-1 share
ax.barh(y - 0.19, 100 * MIX.share_later, height=0.34, color=DARK_GOLD, label="Later years")  # later share
for yy, a, b in zip(y, MIX.share_year1, MIX.share_later):  # value labels at the bar tips
    ax.text(100 * a + 0.4, yy + 0.19, f"{100 * a:.1f}%", va="center", fontsize=8, color=INK)  # year-1 value
    ax.text(100 * b + 0.4, yy - 0.19, f"{100 * b:.1f}%", va="center", fontsize=8, color=INK)  # later value
ax.axhline(1.5, color=NOTE, lw=0.8)  # line between hard events (above) and revascularizations (below)
ax.text(36.5, 1.58, "MACE-3 types above, revascularizations below", fontsize=8, color=NOTE, ha="right", va="bottom")  # label
ax.set_yticks(y)  # one tick per type
ax.set_yticklabels(MIX.event_type)  # type names
ax.set_xlim(0, 37)  # x range
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.legend(loc="lower right", handlelength=1.0)  # which shade is which period
ax.set_xlabel("Share of MACE-4 events (%)")  # x axis
ax.set_title("In the base case, revascularizations are about half of MACE-4 events; hard events rise from 46% to 54%")  # takeaway
fig.savefig(FIG_DIR / "fig01_event_mix.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_event_mix.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** In the base case, revascularizations are about half of MACE-4 events; hard events grow from 46% in year 1 to
# 54% later. Bars: share of MACE-4 events of each type in year 1 (light gold) and in later years (dark gold); each
# shade adds to 100%. The grey line separates the MACE-3 types from the revascularizations. Assumed (3 Dec model).
# Source: 3 Dec model; checks in Section 2.
#
# **What it shows.** The mix fits the public checks: elective procedures add 28% (FOURIER: 22-38%; company: about
# 20%), and hard events are about half of all events, as in BROADWAY (55%).
#
# **Counter-evidence.** PREVAIL has not published its event mix. The split between urgent and other
# revascularization is an assumption. Stroke is 24% of hard events here; in REVEAL's placebo arm it was 32%, which the
# measured-inputs scenario uses. Stroke responds least to LDL-C lowering in year 1 (step 06), so more stroke would weaken
# MACE-3 slightly.
#
# **What Section 2 showed.** The base case's event mix is an assumption, but it fits FOURIER's revascularization counts and
# BROADWAY's share of hard events.

# %% [markdown]
# ### Check yourself
#
# 1. The base case's year-1 mix has 46.4% hard events. What are the other 53.6%?
#
# <details><summary>Answer</summary>
#
# Coronary revascularizations: urgent (31.7%) and other, mostly planned (21.9%).
#
# </details>
#
# 2. Why can adding a softer event type to the endpoint help the test even if the drug works less well on it?
#
# <details><summary>Answer</summary>
#
# More events lower the noise (Z grows with √D). That can outweigh the weaker average effect. The toy example in Section 1 shows a case where the two roughly cancel.
#
# </details>
#
# ### Try one change
#
# In the toy example of Section 1, the added elective procedures had an HR of 0.90. **Predict:** if the drug did nothing for them (HR 1.00), would adding them help or hurt the test? The next cell repeats the toy with HR 1.00.

# %%
toy_lhr_null = (100 * np.log(0.80) + 30 * np.log(1.00)) / 130  # event-weighted ln(HR): 100 hard events at 0.80 and 30 added events at 1.00
toy_gain_null = np.sqrt(130 / 100) * toy_lhr_null / np.log(0.80)  # expected Z with the added events, relative to the 100 hard events alone
print(f"Toy: composite HR = {np.exp(toy_lhr_null):.3f}; expected Z changes by a factor {toy_gain_null:.2f}")  # below 1: the test gets weaker
if CHECK:  # stop if a number quoted in the answer moves
    assert abs(toy_gain_null - 0.88) < 0.005, "factor 0.88"  # quoted in the answer

# %% [markdown]
# **Answer.** It hurts: the expected Z falls by about 12% (factor 0.88). Events that do not respond add noise-free weight to "no effect": the composite HR moves toward 1 faster than the extra events lower the noise.

# %% [markdown]
# ### What step 03 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("event_types", MIX.event_type.tolist(), "names, in table order", "assumed", "3 Dec model", "hard events (coronary 68%, stroke 32%) and revascularization"),
    ("mix_year1", MIX.share_year1.tolist(), "share of MACE-4 events in year 1, by type", "assumed", "3 Dec model", "hard share 50-65%, drawn"),
    ("mix_later", MIX.share_later.tolist(), "share of MACE-4 events after year 1, by type", "assumed", "3 Dec model", "hard share 50-65%, drawn"),
    ("added_events_elective", [round(float(ADDED_LOW), 4), round(float(ADDED_HIGH), 4)], "share of the narrower MACE-4 count", "modelled from FOURIER placebo counts", "FOURIER NEJM 2017, Table 2", "same"),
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
# **What Step 03 showed.** MACE-4 now counts all coronary revascularizations, which adds about 20-38% events. The base case's
# event mix (46% hard events in year 1, 54% later; elective procedures adding 28%) fits FOURIER and BROADWAY.
