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
# # PREVAIL step 05: Lipid worth
#
# **Version v07, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case number 3: each point of obicetrapib's LDL-C lowering counts as much as a point of
# statin LDL-C lowering (lipid worth 1.0).

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** The link between LDL-C and events was measured with statins. Obicetrapib lowers LDL-C in a different way. This step asks whether one unit of its LDL-C lowering should count as much as one unit of a statin's.
#
# **Words used here** (see also step 00, Section 4): apoB (apolipoprotein B: one molecule on each LDL particle, so it counts particles), non-HDL-C (all cholesterol outside HDL), Mendelian randomization (using inherited gene variants as a natural experiment).
#
# **Python used here** (step 00, Section 3 has the basics): `table.pivot(...)` turns a long table into a wide one (days down, lipids across).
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

THIS_STEP = "05"  # this step's number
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
# ## Step 05. Lipid worth
#
# **The question.** Does each mg/dL of LDL-C that obicetrapib removes count as much as a mg/dL removed by a statin?

# %% [markdown]
# ## Section 1. What lipid worth means
#
# **Why it matters.** The statin trials (CTT) link risk to LDL-C. A CETP inhibitor changes the lipids in a different
# pattern: it lowers LDL-C a lot, non-HDL-C a little more, and apoB (one protein per atherogenic particle) much less.
# If the benefit follows apoB, each point of obicetrapib's LDL-C lowering is worth less than a statin's point.
#
# **What we do.** The **lipid worth** m multiplies the LDL-C fall before it enters the CTT relation: effective fall =
# m × LDL-C fall. The base case sets m = 1.0. We compute the m that each other reading of the lipid evidence implies.
#
# **Toy example.** A 0.97 mmol/L LDL-C fall with m = 0.78 counts as 0.76 mmol/L.

# %%
print(f"Toy: 0.78 x 0.97 = {0.78 * 0.97:.2f} mmol/L")  # toy result

# %% [markdown]
# **What Section 1 showed.** Lipid worth turns obicetrapib's LDL-C fall into a statin-equivalent fall. The base case uses
# 1.0: LDL-C at face value.

# %% [markdown]
# ## Section 2. The case for 1.0
#
# **Where it comes from.** A working assumption of 3 December 2026 (assumed).
#
# **The case for it.**
#
# 1. **LDL-C is the measure behind the evidence.** The CTT relation and the regulators' labels use LDL-C. Management
#    argues that LDL-C has the most outcome data, and that for a CETP inhibitor non-HDL-C tracked REVEAL's benefit
#    best (fireside chat after the AHA 2026 meeting; company statement).
# 2. **Non-HDL-C falls more than LDL-C.** In BROADWAY, non-HDL-C fell 1.15 to 1.22 times as many mg/dL as LDL-C
#    (computed below from Table 2 and the baselines). A non-HDL-C reading gives a worth above 1.0.
# 3. **Achieved lipids predicted events.** In the pooled analysis of BROADWAY and BROOKLYN, achieved LDL-C, apoB,
#    non-HDL-C and Lp(a) were each associated with event rates (Nicholls et al., JACC 2025; step 04 shows the abstract).
# 4. **The company sees more than LDL-C.** The company attributes BROADWAY's 21% MACE cut to LDL-C (9%), LDL particle
#    number (6-7%) and Lp(a) (5%) (investor presentation 4 Nov 2026, slide 23). In that view the worth is above 1.0.

# %%
display(Image(filename="sources/src_deck_explaining_21pct.png", width=620))  # company decomposition

# %% [markdown]
# *Source.* NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 23 ("Explaining BROADWAY's
# observed 21% MACE reduction"). Company statement; hypothetical calculation.

# %%
BW = pd.read_csv(io.StringIO("""lipid,day,diff_pp
LDL-C,84,-32.6
LDL-C,180,-32.7
LDL-C,365,-24.0
apoB,84,-18.9
apoB,180,-18.3
apoB,365,-13.8
non-HDL-C,84,-29.4
non-HDL-C,180,-28.3
non-HDL-C,365,-23.0
"""))  # BROADWAY NEJM 2025 Table 2: placebo-adjusted % change, everyone randomized (observed)
BASE = {"LDL-C": 98, "non-HDL-C": 125, "apoB": 92}  # BROADWAY baseline means, mg/dL (topline 10 Dec 2024, slide 5)
pct = BW.pivot(index="day", columns="lipid", values="diff_pp")  # percent change: one row per day, one column per lipid
mgdl = pct * pd.Series(BASE)  # change in mg/dL = percent x baseline
NONHDL_RATIO = (mgdl["non-HDL-C"] / mgdl["LDL-C"])  # mg/dL of non-HDL-C fall per mg/dL of LDL-C fall, by day
print("Non-HDL-C fall / LDL-C fall (mg/dL):", NONHDL_RATIO.round(3).to_dict())  # 1.150, 1.106, 1.222
POOLED_NONHDL_RATIO = (36.0 - 4.0) / (34.0 - 4.0)  # pooled analysis: non-HDL-C over LDL-C, placebo-adjusted mg/dL (JACC 2025)
print(f"Pooled analysis: non-HDL-C / LDL-C = {POOLED_NONHDL_RATIO:.2f}")  # 1.07
if CHECK:  # stop if a quoted number moves
    assert abs(NONHDL_RATIO[84] - 1.15) < 0.005 and abs(NONHDL_RATIO[365] - 1.22) < 0.005  # quoted as 1.15 to 1.22
    assert abs(ALT["nonhdl_over_ldl_mgdl"][0] - NONHDL_RATIO[84]) < 0.001  # the same values as v03 computed

# %% [markdown]
# **What Section 2 showed.** Read through LDL-C or non-HDL-C, obicetrapib's lipid change is worth at least as much as
# a statin's: the non-HDL-C reading gives 1.07 to 1.22. The base case's 1.0 sits at the low end of these readings.

# %% [markdown]
# ## Section 3. The counter-evidence: apoB and genetics
#
# **The question.** What if the benefit follows apoB, not LDL-C?
#
# **What we do.** We compare the apoB fall with the LDL-C fall for obicetrapib and for evolocumab, a drug whose
# outcome benefit matches its LDL-C fall. Then we use a genetic study.
#
# **The evidence.**
#
# 1. **ApoB falls less.** In BROADWAY, apoB fell 0.57 times as much as LDL-C (in percent). For evolocumab the ratio
#    was 0.80 (VESALIUS-CV). If apoB carries the benefit, obicetrapib's LDL-C points are worth 0.57 / 0.80 = 0.71 of
#    evolocumab's. The pooled analysis gives the same picture: apoB fell 18.1 points against 33.2 for LDL-C (0.55).
# 2. **Genetics.** Variants in the CETP gene, on a statin-like background, lowered risk in line with apoB: per 10 mg/dL
#    of apoB, 1.09 times as much as ordinary LDL-C-lowering variants; per 10 mg/dL of LDL-C, only 0.47 times as much
#    (Ference et al., JAMA 2017).
# 3. **The measured-inputs scenario** combines the two: worth = 0.71 × 1.09 = 0.78, with a spread of 0.15.

# %%
display(Image(filename="sources/src_ference2017_fig4.png", width=620))  # Ference 2017

# %% [markdown]
# *Source.* Ference BA et al. Association of genetic variants related to CETP inhibitors and statins with lipoprotein
# levels and cardiovascular risk. JAMA 2017;318:947-56, Figure 4, page 954. Peer-reviewed.

# %%
APOB_RATIO_OBI = float(np.mean([pct.loc[d, "apoB"] / pct.loc[d, "LDL-C"] for d in (84, 180, 365)]))  # apoB fall / LDL-C fall, obicetrapib
APOB_RATIO_REF = 44 / 55  # apoB fall / LDL-C fall, evolocumab at 48 weeks (VESALIUS-CV, page 120; observed)
APOB_READING = APOB_RATIO_OBI / APOB_RATIO_REF  # worth if apoB carries the benefit
FERENCE_APOB, FERENCE_LDL = 1.09, 0.47  # CETP variants against LDL-C variants: per 10 mg/dL apoB, per 10 mg/dL LDL-C (JAMA 2017, Figure 4)
POOLED_APOB_RATIO = (21.7 - 3.6) / (37.8 - 4.6)  # pooled analysis: apoB points over LDL-C points (JACC 2025)
WORTH_ALT = APOB_READING * FERENCE_APOB  # the measured-inputs scenario's central worth
print(f"apoB / LDL-C: obicetrapib {APOB_RATIO_OBI:.2f}, evolocumab {APOB_RATIO_REF:.2f}; apoB reading {APOB_READING:.2f}; pooled {POOLED_APOB_RATIO:.2f}")  # print
print(f"Worth: apoB reading x Ference ratio = {WORTH_ALT:.2f} (v03: {ALT['lipid_worth'][0]:.2f} +/- {ALT['lipid_worth'][1]:.2f})")  # 0.78
if CHECK:  # stop if a quoted number moves
    assert abs(APOB_RATIO_OBI - 0.57) < 0.005 and abs(APOB_READING - 0.71) < 0.005  # quoted as 0.57 and 0.71
    assert abs(POOLED_APOB_RATIO - 0.55) < 0.005  # quoted as 0.55
    assert abs(WORTH_ALT - 0.78) < 0.005 and abs(ALT["lipid_worth"][0] - 0.78) < 0.005  # quoted as 0.78

# %%
READINGS = pd.DataFrame({  # the worth each reading implies, lowest to highest
    "reading": ["Genetics per LDL-C point (Ference)", "apoB reading (BROADWAY vs evolocumab)", "Measured-inputs scenario (apoB x Ference)",
                "Base case: LDL-C at face value", "Non-HDL-C, pooled analysis", "Non-HDL-C, BROADWAY days 84-365"],
    "low": [FERENCE_LDL, APOB_READING, WORTH_ALT - ALT["lipid_worth"][1], 1.0, POOLED_NONHDL_RATIO, NONHDL_RATIO.min()],
    "mid": [FERENCE_LDL, APOB_READING, WORTH_ALT, 1.0, POOLED_NONHDL_RATIO, NONHDL_RATIO.mean()],
    "high": [FERENCE_LDL, APOB_READING, WORTH_ALT + ALT["lipid_worth"][1], 1.0, POOLED_NONHDL_RATIO, NONHDL_RATIO.max()]})
fig, ax = plt.subplots()  # one chart
y = np.arange(len(READINGS))  # one row per reading
STYLE = [dict(c=INK, mfc=INK), dict(c=INK, mfc=INK), dict(c=NOTE, mfc="white"), dict(c=GOLD, mfc=GOLD), dict(c=INK, mfc=INK), dict(c=INK, mfc=INK)]  # alternative open dark grey, the base case gold, evidence black
for yy, r, st in zip(y, READINGS.itertuples(), STYLE):  # one row per reading
    ax.hlines(yy, r.low, r.high, color=st["c"], lw=2.0, ls="--" if st["mfc"] == "white" else "-")  # range (dashed for the scenario)
    ax.plot(r.mid, yy, "o", color=st["c"], mfc=st["mfc"], mew=1.5, ms=7)  # central value
ax.axvline(1.0, color=GOLD, lw=1.0)  # the base case
ax.axvspan(0.3, 0.9, color=GREY, alpha=0.18, lw=0)  # readings through apoB or genetics
ax.text(0.32, 5.45, "Particle number (apoB) and genetics", fontsize=8, color=NOTE)  # group label
ax.text(1.015, 5.45, "Cholesterol content (LDL-C, non-HDL-C)", fontsize=8, color=NOTE)  # group label, right of the base case line
ax.set_yticks(y)  # one tick per reading
ax.set_yticklabels([f"{r.reading}: {r.mid:.2f}" for r in READINGS.itertuples()])  # reading names with their value
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.set_xlim(0.3, 1.4)  # x range
ax.set_ylim(-0.6, len(READINGS) - 0.1)  # y range
ax.set_xlabel("Lipid worth: statin-equivalent mmol/L per mmol/L of LDL-C lowered")  # x axis
ax.set_title("Cholesterol readings give obicetrapib a worth of 1.0 or more; apoB and genetics give 0.47-0.78")  # takeaway
fig.savefig(FIG_DIR / "fig01_worth_readings.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_worth_readings.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Read through LDL-C or non-HDL-C, obicetrapib's lipid change is worth 1.0 or more; read through apoB,
# 0.71 to 0.78. Dots: the lipid worth that each reading implies; lines: ranges (BROADWAY days 84-365 for non-HDL-C;
# ± 1 SD for the scenario). Gold: the base case (1.0); open dark grey with a dashed range: the measured-inputs scenario
# (0.78 ± 0.15); black: other readings. Grey shading: readings through particle number or genetics. Observed ratios;
# worth modelled. Source: BROADWAY NEJM 2025 Table 2; topline 10 Dec 2024, slide 5; JACC 2025 abstract; VESALIUS-CV
# NEJM 2026; Ference BA et al. JAMA 2017.
#
# **What it shows.** The readings split by lipid. Those based on cholesterol content (LDL-C, non-HDL-C) give 1.0 to
# 1.22; those based on particle number (apoB) give 0.71 to 0.78, and the genetic per-LDL-C reading gives 0.47. The base case
# takes the cholesterol view; the measured-inputs scenario takes the apoB view.
#
# **The alternative scenario's value, and the evidence for it.** For the CETP class, the genetic evidence favours apoB. A CETP inhibitor lowers the
# cholesterol carried per particle, not only the number of particles, so LDL-C overstates the particle change. Step
# 14 shows what this is worth: the apoB-centred worth alone lowers the base case's stop chance by about 20 points.
#
# **Why the base case does not use it.** The statin evidence that the forecast rests on is written in LDL-C, so a
# worth of 1.0 uses that evidence as it stands. Non-HDL-C, which fell more than LDL-C, gives a worth above 1.0. And in
# the pooled obicetrapib trials the achieved LDL-C predicted events.
#
# **How strong this argument is: moderate.** There is measured evidence on both sides: two readings at or above 1.0
# (LDL-C, non-HDL-C) and two below (apoB, genetics). Neither side has outcome data for obicetrapib.
#
# **What Section 3 showed.** ApoB fell only 0.57 times as much as LDL-C, and CETP genetics follow apoB. On that view,
# obicetrapib's LDL-C points are worth about 0.78, not 1.0.

# %% [markdown]
# ### Check yourself
#
# 1. With a lipid worth of 0.78, how many statin-equivalent mmol/L is a 0.97 mmol/L fall?
#
# <details><summary>Answer</summary>
#
# 0.78 × 0.97 = 0.76 mmol/L.
#
# </details>
#
# 2. In BROADWAY apoB fell 0.57 times as much as LDL-C (in percent). Why would that matter?
#
# <details><summary>Answer</summary>
#
# If risk follows the number of particles (apoB) and not the cholesterol they carry (LDL-C), obicetrapib's LDL-C fall overstates its benefit. The genetic evidence for the CETP class points that way.
#
# </details>
#
# ### Try one change
#
# **Predict:** which reading in Figure 1 gives the smallest statin-equivalent fall? The next cell applies each reading to the base case's 0.97 mmol/L.

# %%
for row in READINGS.itertuples():  # each reading of the lipid worth
    print(f"{row.reading:<45} worth {row.mid:.2f}: {row.mid * VALUE['ldl_fall_mmol']:.2f} statin-equivalent mmol/L")  # worth x LDL-C fall

# %% [markdown]
# **Answer.** The genetic reading per LDL-C point (0.47) gives less than half of the base case's fall. The non-HDL-C readings give slightly more than the base case.

# %% [markdown]
# ### What step 05 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("lipid_worth", [1.0, 0.0], "mean and SD of the multiplier on the LDL-C fall", "assumed", "working assumption of 3 Dec 2026", ALT["lipid_worth"]),
    ("nonhdl_over_ldl_mgdl", NONHDL_RATIO.round(4).tolist(), "non-HDL-C fall / LDL-C fall, mg/dL, days 84, 180, 365", "observed", "BROADWAY NEJM 2025, Table 2; topline slide 5", "same"),
    ("apob_over_ldl_obicetrapib", round(APOB_RATIO_OBI, 4), "apoB fall / LDL-C fall, percent", "observed", "BROADWAY NEJM 2025, Table 2", "same"),
    ("worth_apob_reading", round(APOB_READING, 4), "worth if apoB carries the benefit", "observed ratio of ratios", "BROADWAY; VESALIUS-CV", "same"),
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
# **What Step 05 showed.** The base case counts obicetrapib's LDL-C fall at face value (worth 1.0); non-HDL-C readings give
# 1.07-1.22. The apoB and genetic evidence gives 0.71-0.78, which the measured-inputs scenario uses.
