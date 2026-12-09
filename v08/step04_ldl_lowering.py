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
# # PREVAIL step 04: LDL-C lowering in PREVAIL
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case numbers 1 and 17: a placebo-adjusted LDL-C fall of 36.5% for the whole trial, on a
# baseline of 103 mg/dL.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** Obicetrapib is expected to prevent events because it lowers LDL cholesterol. So the forecast needs one number: how much lower LDL-C is on obicetrapib than on placebo, in all patients, for the whole trial. This is the most disputed input.
#
# **Words used here** (see also step 00, Section 4): placebo-adjusted (the fall on the drug minus the fall on placebo), on treatment (only patients still taking the drug), everyone randomized (all patients, including those who stopped; also called intention-to-treat), mg/dL and mmol/L (two units of LDL-C; 1 mmol/L = 38.67 mg/dL).
#
# **Python used here** (step 00, Section 3 has the basics): `np.trapezoid(y, x)` gives the area under a line through points, used here for an average over a year; a dictionary `{84: 37.0, 365: 35.0}` stores a value for each day.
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

THIS_STEP = "04"  # this step's number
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
# ## Step 04. LDL-C lowering in PREVAIL
#
# **The question.** How much lower is LDL-C on obicetrapib than on placebo in PREVAIL, over the whole trial?

# %% [markdown]
# ## Section 1. Base case: 36.5% for the whole trial, on 103 mg/dL
#
# **Why it matters.** The benefit in the base case is proportional to the absolute LDL-C fall in mmol/L (step 06). This is
# the largest single input of the forecast (step 14).
#
# **Where it comes from.** A broker note of 18 May 2026 put LDL-C lowering across the obicetrapib trials at 36.5%
# (secondary). The company's own figure is "35-40%" for obicetrapib alone, pooled over BROOKLYN, TANDEM and BROADWAY
# (investor presentation 4 Nov 2026, slide 3; company statement). PREVAIL's blinded mean baseline LDL-C is 103 mg/dL
# (slide 25; company statement).
#
# **Toy example: one patient's LDL-C difference.** A patient starts at 103 mg/dL. A 36.5% placebo-adjusted fall is
# 37.6 mg/dL. Divided by 38.67 mg/dL per mmol/L, that is 0.97 mmol/L.

# %%
MGDL_PER_MMOL = 38.67  # unit conversion for cholesterol, mg/dL per mmol/L
BASELINE_LDL = 103  # PREVAIL blinded mean baseline LDL-C, mg/dL (company statement)
LDL_FALL = 36.5  # the base case: placebo-adjusted LDL-C fall, percent, for the whole trial
LDL_FALL_MGDL = BASELINE_LDL * LDL_FALL / 100  # absolute fall, mg/dL
LDL_FALL_MMOL = LDL_FALL_MGDL / MGDL_PER_MMOL  # absolute fall, mmol/L
print(f"{BASELINE_LDL} mg/dL x {LDL_FALL}% = {LDL_FALL_MGDL:.1f} mg/dL = {LDL_FALL_MMOL:.2f} mmol/L")  # 37.6 mg/dL = 0.97 mmol/L
if CHECK:  # stop if a quoted number moves
    assert abs(LDL_FALL_MGDL - 37.6) < 0.05 and abs(LDL_FALL_MMOL - 0.97) < 0.005  # quoted above

# %%
display(Image(filename="sources/src_deck_ldl_35_40.png", width=620))  # company 35-40%

# %% [markdown]
# *Source.* NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 3 (LDL-C lowering of obicetrapib
# monotherapy, pooled BROOKLYN, TANDEM and BROADWAY; box and footnote joined). Company statement.
#
# **What Section 1 showed.** The base case uses 36.5% on 103 mg/dL: 0.97 mmol/L lower LDL-C for every year of the trial.

# %% [markdown]
# ## Section 2. The case for 36.5%
#
# **The question.** Does the evidence support an LDL-C fall near 36.5% that holds for years?
#
# **What we do.** We type in four pieces of evidence and check each against 36.5%.
#
# 1. **The company's range.** 35-40% for obicetrapib alone, pooled over three phase 3 trials (above).
# 2. **Patients who keep taking the drug keep the effect.** In BROADWAY, the placebo-adjusted fall in patients on
#    treatment was 37% at day 84 and 35% at day 365 (topline presentation, 10 December 2024, slide 9). The mean change
#    from baseline (Martin/Hopkins method) was −39%, −35%, −34%, −33% and −33% at days 30 to 365, against −1% to −3% on
#    placebo: the effect does not fade in those who take the drug.
# 3. **A peer-reviewed pooled analysis.** In BROADWAY and BROOKLYN together (2,884 patients), obicetrapib lowered
#    LDL-C by 37.8% against 4.6% on placebo (Nicholls et al., JACC 2025, abstract).
# 4. **Few patients stop.** In BROADWAY, 11.1% of obicetrapib patients stopped the drug within a year (slide 6).
#    Management reports "low dropouts, low drop-ins" in PREVAIL (update call, 7 May 2026) and "very low single-digit
#    drop-ins" to other lipid drugs (Goldman Sachs conference, 9 June 2026).
#
# PREVAIL's patients also start higher than BROADWAY's (103 against 98 mg/dL), so each percentage point is worth more
# mmol/L.

# %%
display(Image(filename="sources/src_broadway_topline_ldl_ontreatment.png", width=620))  # on-treatment LDL-C

# %% [markdown]
# *Source.* NewAmsterdam Pharma, BROADWAY topline results, 10 December 2024, slide 9 (left: LDL-C at days 84 and 365,
# placebo-adjusted, by four methods; right: mean change from baseline over time, Martin/Hopkins method). Company
# statement.

# %%
display(Image(filename="sources/src_nicholls2025_results.png", width=582))  # pooled analysis

# %% [markdown]
# *Source.* Nicholls SJ et al. Impact of obicetrapib on major adverse cardiovascular events in high-risk patients: a
# pooled analysis. JACC 2025;86:1046-56, abstract (Results). Peer-reviewed.

# %%
display(Image(filename="sources/src_broadway_topline_disposition.png", width=620))  # disposition

# %% [markdown]
# *Source.* NewAmsterdam Pharma, BROADWAY topline results, 10 December 2024, slide 6 (disposition of all randomized
# participants). Company statement.

# %%
ON_TREATMENT = {84: 37.0, 365: 35.0}  # BROADWAY placebo-adjusted LDL-C fall in patients on treatment, % (slide 9)
MH_OBI = np.array([39, 35, 34, 33, 33])  # BROADWAY obicetrapib mean fall from baseline, %, days 30, 84, 180, 270, 365 (Martin/Hopkins, slide 9)
MH_PBO = np.array([1, 1, -1, 1, 3])  # placebo mean fall from baseline, % (slide 9: -1, -1, +1, -1, -3)
MH_DAYS = np.array([30, 84, 180, 270, 365])  # visit days
MH_DIFF = MH_OBI - MH_PBO  # placebo-adjusted mean fall, % (everyone with a measurement)
POOLED_DIFF = 37.8 - 4.6  # pooled BROADWAY and BROOKLYN: obicetrapib minus placebo fall, percentage points (JACC 2025)
STOPPED = 187 / 1686  # BROADWAY obicetrapib patients who stopped the drug within the year (slide 6)
print(f"On treatment: {ON_TREATMENT[84]:.0f}% at day 84, {ON_TREATMENT[365]:.0f}% at day 365")  # print
print(f"Martin/Hopkins placebo-adjusted mean fall by visit: {dict(zip(MH_DAYS, MH_DIFF))}")  # print
print(f"Pooled analysis: {POOLED_DIFF:.1f} points; stopped the drug in BROADWAY: {STOPPED:.1%}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(STOPPED - 0.111) < 0.0005  # quoted as 11.1%
    assert abs(POOLED_DIFF - 33.2) < 1e-9  # quoted below
    assert abs(np.mean(list(ON_TREATMENT.values())) - 36.0) < 1e-9  # on-treatment average of the two visits

# %% [markdown]
# **What it shows.** In patients who keep taking obicetrapib, LDL-C stays 35-37% lower for the whole year, close to
# the base case's 36.5%. The company's pooled range (35-40%) and the peer-reviewed pooled analysis (37.8% against 4.6%, a
# 33.2-point difference) point the same way. If PREVAIL's patients mostly keep taking the drug, as management says,
# the base case's number describes what they get.
#
# **What Section 2 showed.** The on-treatment evidence supports an LDL-C fall of about 35-37% that does not fade
# within a year.

# %% [markdown]
# ## Section 3. The counter-evidence: everyone randomized
#
# **The question.** What does PREVAIL's own analysis measure?
#
# **Why it matters.** PREVAIL's primary analysis counts every randomized patient, including those who stop the drug.
# The relevant LDL-C fall is the one in everyone randomized, not only in those on treatment.
#
# **What we do.** We type in BROADWAY's Table 2: the placebo-adjusted fall in everyone randomized, with missing values
# imputed. We then link the on-treatment and the everyone-randomized numbers with one line of arithmetic.
#
# **Toy example: dilution.** If 10% of patients stop the drug and lose the whole effect, a 35% on-treatment fall
# becomes 0.9 × 35% = 31.5% in everyone randomized.

# %%
print(f"Toy: 0.9 x 35% = {0.9 * 35:.1f}%")  # toy dilution
display(Image(filename="sources/src_broadway_tab2.png", width=620))  # BROADWAY Table 2

# %% [markdown]
# *Source.* Nicholls SJ et al. Safety and efficacy of obicetrapib in patients at high cardiovascular risk (BROADWAY).
# N Engl J Med 2025;393:51-62, Table 2, page 57. Peer-reviewed.

# %%
BW_ITT = pd.read_csv(io.StringIO("""day,diff_pp,low95,high95
30,-36.6,-39.1,-34.2
84,-32.6,-35.8,-29.5
180,-32.7,-36.0,-29.4
270,-30.2,-33.6,-26.8
365,-24.0,-27.9,-20.1
"""))  # BROADWAY Table 2: placebo-adjusted least-squares mean % change in LDL-C, everyone randomized (observed)
days = np.r_[0, BW_ITT.day]  # visit days with day 0 added
fall = -np.r_[BW_ITT.diff_pp.iloc[0], BW_ITT.diff_pp]  # fall by day; day 0 set to the day-30 value (full effect within 30 days)
ITT_YEAR1 = float(np.trapezoid(fall, days) / 365)  # time-averaged fall over year 1, percent
DILUTED = ON_TREATMENT[365] * (1 - STOPPED)  # on-treatment fall at day 365 diluted by the patients who stopped
print(f"Everyone randomized: day 365 {-BW_ITT.diff_pp.iloc[-1]:.1f}%, year-1 average {ITT_YEAR1:.1f}%")  # 24.0% and 31.5%
print(f"On-treatment 35% x (1 - {STOPPED:.3f}) = {DILUTED:.1f}% (company: mean in everyone randomized at day 365: 29%)")  # 31.1%
ON_DRUG = np.array([1.0, 0.9, 0.8, 0.7])  # average share of patients on the drug over the trial (what-if values)
print("What-if: 36.5% on treatment, diluted:", dict(zip(ON_DRUG, (LDL_FALL * ON_DRUG).round(1))))  # 36.5, 32.9, 29.2, 25.6
if CHECK:  # stop if a quoted number moves
    assert abs(ITT_YEAR1 - 31.5) < 0.1, ITT_YEAR1  # quoted below
    assert abs(DILUTED - 31.1) < 0.05, DILUTED  # quoted below
    assert abs(ALT["ldl_fall_year1_pct"] - ITT_YEAR1) < 1e-4  # the scenario uses the same 31.5%

# %%
fig, ax = plt.subplots()  # one chart
ax.fill_between([0, 400], 35, 40, color=GOLD, alpha=0.15, lw=0)  # company range 35-40%
ax.text(395, 39.0, "Company: 35-40% (pooled trials)", color=NOTE, fontsize=8, ha="right")  # label
ax.axhline(LDL_FALL, color=GOLD, lw=2.0)  # the base case
ax.text(395, LDL_FALL + 0.45, "Base case: 36.5% for the whole trial", color=INK, fontsize=8, ha="right")  # label in text ink
ax.vlines(BW_ITT.day, -BW_ITT.high95, -BW_ITT.low95, color=TEAL, lw=0.9)  # 95% CI, everyone randomized
ax.plot(BW_ITT.day, -BW_ITT.diff_pp, "o-", color=TEAL, ms=6, lw=1.2, mec="white", mew=1.0)  # everyone randomized (LS mean, imputed)
ax.plot(MH_DAYS + 6, MH_DIFF, "s", color=TEAL, mfc="white", mew=1.3, ms=6)  # placebo-adjusted mean, patients with a value
ax.plot(list(ON_TREATMENT), list(ON_TREATMENT.values()), "D", color=TEAL, ms=7, mec="white", mew=1.0)  # on treatment
ax.text(372, 35.0, "On treatment", color=INK, fontsize=8, va="center")  # label next to the diamonds
ax.text(372, 30.6, "Mean, patients\nwith a value", color=INK, fontsize=8, va="center")  # label next to the squares
ax.text(372, 23.0, "Everyone\nrandomized\n(imputed)", color=INK, fontsize=8, va="center")  # label next to the dots
ax.set_xlim(0, 440)  # x range with room for labels
ax.set_ylim(15, 42)  # y range
ax.set_xlabel("Day after randomization in BROADWAY")  # x axis
ax.set_ylabel("Placebo-adjusted LDL-C fall (%)")  # y axis
ax.set_title("Patients who stay on obicetrapib keep a 35-37% LDL-C fall; across everyone it fades to 24%")  # takeaway
fig.savefig(FIG_DIR / "fig01_ldl_paths.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_ldl_paths.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Patients who keep taking obicetrapib keep a 35-37% LDL-C fall; in everyone randomized the fall fades
# to 24% by day 365. All teal marks are BROADWAY (obicetrapib against placebo): diamonds, the fall in patients on
# treatment (days 84 and 365); open squares, the mean fall in patients with a measurement (Martin/Hopkins); dots and
# thin lines, the least-squares mean fall in everyone randomized with missing values imputed, with 95% confidence
# intervals (n = 2,530). Gold line: the base case; light gold band: the company's 35-40%. Observed (BROADWAY); company statements. Source:
# BROADWAY topline results 10 Dec 2024, slide 9; Nicholls SJ et al. N Engl J Med 2025;393:51-62, Table 2; investor
# presentation 4 Nov 2026, slide 3.
#
# **What it shows.** The two kinds of evidence differ by who is counted. In everyone randomized, BROADWAY's fall
# averaged 31.5% over year 1 and was 24.0% at day 365. One line of arithmetic links the two: 35% on treatment × (1 −
# 0.111 who stopped) = 31.1%, close to the 29% mean in everyone randomized at day 365. So most of the fade comes from
# patients who stop the drug, not from the drug losing its effect.
#
# **The alternative scenario's value, and the evidence for it.** PREVAIL runs about four years, not one, so more patients will stop. If on average
# 90% of patients take the drug over the trial, 36.5% on treatment becomes 32.9% in everyone randomized; at 80%,
# 29.2%; at 70%, 25.6%. The base case in effect assumes that almost every patient keeps taking the drug, or that the patients
# who stop are replaced by the effect being larger in those who stay. The measured-inputs scenario (v03) uses BROADWAY's
# path in everyone randomized: 31.5% in year 1, then 24.0-30.2%, losing 0-4% a year. Step 14 shows what the
# difference is worth: replacing 36.5% with BROADWAY's fade lowers the stop chance by about 30 points.
#
# **Why the base case does not use it.** Three arguments. First, BROADWAY's 24% at day 365 is an estimate for everyone
# randomized with missing values imputed; the patients who stayed on the drug kept 35-37%. Second, the patients who
# stopped explain a fall only to about 31% (35% × 88.9% still on the drug), not to 24%. Third, the company's own pooled
# figure is 35-40%.
#
# **How strong this argument is: weak.** The base case needs at least 91% of patients on the drug for the whole trial
# (Section 3); BROADWAY had 88.9% after one year. BROADWAY's patients with a baseline of 100 mg/dL or more had a fall of
# 24.7% (Section 4). The evidence in this project points to a value between the two, near 31%, more than to 36.5%. The
# base case keeps 36.5% as its working assumption (user decision). PREVAIL's own lipid data would settle it.
#

# %% [markdown]
# **How much adherence the base case needs.** If patients who stop the drug lose its effect, the fall in everyone randomized
# is (share of patients on the drug) × (fall on treatment). The chart below draws this line for the on-treatment fall
# of 35% (BROADWAY, day 365) and 40% (top of the company's range), and asks where it meets the base case's 36.5%.

# %%
share = np.linspace(0.6, 1.0, 81)  # average share of patients taking the drug over the trial
NEEDED_40 = LDL_FALL / 40.0  # share needed for 36.5% if the on-treatment fall is 40%
NEEDED_37 = LDL_FALL / ON_TREATMENT[84]  # share needed if the on-treatment fall is 37% (BROADWAY day 84)
print(f"Share on the drug that the base case needs: {NEEDED_40:.0%} (on-treatment 40%), {NEEDED_37:.0%} (37%), more than 100% (35%)")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(NEEDED_40 - 0.91) < 0.005 and abs(NEEDED_37 - 0.99) < 0.005  # quoted below
fig, ax = plt.subplots()  # one chart
ax.fill_between(100 * share, 35 * share, 40 * share, color=TEAL, alpha=0.15, lw=0)  # fall in everyone, on-treatment 35-40%
ax.plot(100 * share, 35 * share, color=TEAL, lw=1.2)  # on-treatment 35%
ax.plot(100 * share, 40 * share, color=TEAL, lw=1.2)  # on-treatment 40%
ax.text(99.5, 31.3, "On-treatment fall 35%", fontsize=8, color=INK, ha="right", va="center")  # label below the line
ax.text(90.5, 38.6, "On-treatment fall 40%", fontsize=8, color=INK, ha="right")  # label above the line, left of the dashed line
ax.axhline(LDL_FALL, color=GOLD, lw=2.0)  # the base case
ax.text(60.5, LDL_FALL + 0.5, "Base case: 36.5% in everyone randomized", fontsize=8, color=INK)  # label
ax.axhspan(24.0, 30.2, color=NOTE, alpha=0.12, lw=0)  # the measured-inputs scenario's later range
ax.text(60.5, 29.6, "Scenario: 24.0-30.2%", fontsize=8, color=NOTE, va="center")  # label in the band's free corner
ax.plot(100 * (1 - STOPPED), 29, "o", color=TEAL, ms=7, mec="white", mew=1.0)  # BROADWAY day 365: mean in everyone, share on drug
ax.annotate("BROADWAY day 365\n(88.9% on drug; mean 29%)", xy=(100 * (1 - STOPPED), 29), xytext=(76.5, 19.0), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=NOTE, lw=0.7))  # label with a thin leader
ax.axvline(100 * NEEDED_40, color=INK, ls="--", lw=0.8)  # share needed at 40% on treatment
ax.text(100 * NEEDED_40 - 0.6, 17.3, f"{NEEDED_40:.0%}", fontsize=8, color=INK, ha="right")  # value
ax.set_xlim(60, 101)  # x range
ax.set_ylim(16, 41)  # y range
ax.set_xlabel("Average share of patients taking obicetrapib over the trial (%)")  # x axis
ax.set_ylabel("Placebo-adjusted LDL-C fall,\neveryone randomized (%)")  # y axis
ax.set_title("The base case's 36.5% needs at least 91% of patients on the drug for the whole trial")  # takeaway
fig.savefig(FIG_DIR / "fig02_adherence_needed.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_adherence_needed.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** The base case's 36.5% LDL-C fall in everyone randomized needs at least 91% of patients on the drug over the
# whole trial, and all of them if the on-treatment fall is 35-37%. Teal band: fall in everyone randomized = share on
# the drug × on-treatment fall, for an on-treatment fall of 35-40%, if patients who stop lose the effect (no
# drop-in). Gold line: the base case. Grey band: the measured-inputs scenario's LDL-C fall after year 1. Teal dot: BROADWAY at day 365
# (88.9% still on the drug; mean fall in everyone randomized 29%). Modelled from observed values. Source: BROADWAY
# topline 10 Dec 2024, slides 6 and 9; investor presentation 4 Nov 2026, slide 3.
#
# **What Section 3 showed.** The base case's 36.5% matches what patients on treatment get. In everyone randomized, it
# requires that very few PREVAIL patients stop the drug; BROADWAY lost 11% in its first year.

# %% [markdown]
# ## Section 4. More counter-evidence (added in v06): the fall by baseline LDL-C
#
# **The question.** Is the percentage fall the same for patients who start with a high LDL-C?
#
# **Why it matters.** The base case applies 36.5% to PREVAIL's mean baseline of 103 mg/dL. BROADWAY's appendix reports the
# fall by baseline LDL-C. We found this figure while preparing step 17; earlier versions did not use it.
#
# **What we do.** We type in the placebo-adjusted LDL-C change of each baseline group from BROADWAY's supplementary
# Figure S3B (least-squares mean and 95% CI; the trial's primary lipid analysis). The appendix states that these
# intervals are not adjusted for multiple comparisons and should not be used to infer effects, so this is a pattern to
# note, not a result.
#
# **Toy example.** A 24.7% fall on 103 mg/dL is 25.4 mg/dL, or 0.66 mmol/L, against the base case's 0.97 mmol/L.

# %%
print(f"Toy: 103 x 24.7% = {103 * 0.247:.1f} mg/dL = {103 * 0.247 / MGDL_PER_MMOL:.2f} mmol/L")  # the toy line
display(Image(filename="sources/src_broadway_s3b_ldl_subgroups.png", width=560))  # the source figure

# %% [markdown]
# *Source.* Nicholls SJ et al. BROADWAY. N Engl J Med 2025;393:51-62, supplementary appendix, Figure S3B (LDL-C percent
# change in subgroups by baseline lipid level), page 19. Peer-reviewed; exploratory subgroups.

# %%
BY_BASELINE = pd.read_csv(io.StringIO("""baseline_ldl,diff_pp,low95,high95
below 70 mg/dL,-44.5,-51.4,-37.7
70 to below 100 mg/dL,-35.5,-40.2,-30.8
100 mg/dL or more,-24.7,-29.7,-19.8
"""))  # BROADWAY supplementary Figure S3B: placebo-adjusted LDL-C change (%), by baseline LDL-C
display(BY_BASELINE)  # show the three groups
HIGH_GROUP = -float(BY_BASELINE.diff_pp.iloc[2])  # the fall in patients who started at 100 mg/dL or more
print(f"Baseline 100 mg/dL or more: {HIGH_GROUP:.1f}% (the base case: {LDL_FALL}%); applied to 103 mg/dL: {103 * HIGH_GROUP / 100 / MGDL_PER_MMOL:.2f} mmol/L against {LDL_FALL_MMOL:.2f}")  # what the pattern would mean
if CHECK:  # stop if a quoted number moves
    assert abs(HIGH_GROUP - 24.7) < 1e-9 and abs(103 * HIGH_GROUP / 100 / MGDL_PER_MMOL - 0.66) < 0.005, "24.7% and 0.66 mmol/L"  # quoted in the text

# %% [markdown]
# **What it shows.** In BROADWAY the percentage fall was largest in patients who started low (44.5% below 70 mg/dL) and
# smallest in patients who started high (24.7% at 100 mg/dL or more). PREVAIL's mean baseline is 103 mg/dL, so many of
# its patients are in the highest group. If PREVAIL's fall were 24.7% and not 36.5%, the LDL-C difference would be
# 0.66 mmol/L, not 0.97. That is near the measured-inputs scenario's values (24.0-30.2% after year 1).
#
# **How far to trust it.** These are exploratory subgroups of one trial, with wide and unadjusted intervals. A smaller
# percentage at a higher baseline can also be an artefact: patients selected for a high value tend to have a lower
# value at the next visit in both arms (regression to the mean), which the placebo adjustment only partly removes. So
# the base case stays at 36.5% (user decision of 8 December 2026). The pattern is one more reason to watch for PREVAIL's own
# lipid data.
#
# **What Section 4 showed.** BROADWAY's own subgroups show a smaller percentage fall (24.7%) in patients with a
# baseline LDL-C of 100 mg/dL or more, the group that PREVAIL's mean baseline falls in. It is exploratory, and it points
# against the base case's 36.5%.

# %% [markdown]
# ### Check yourself
#
# 1. Convert the base case's fall to mmol/L: 36.5% of 103 mg/dL.
#
# <details><summary>Answer</summary>
#
# 103 × 0.365 = 37.6 mg/dL. 37.6 / 38.67 = 0.97 mmol/L.
#
# </details>
#
# 2. BROADWAY shows 35-37% on treatment and 24% in everyone randomized at day 365. Can both be right?
#
# <details><summary>Answer</summary>
#
# Yes. They count different people. Patients who stop the drug lose its effect and pull the all-patient average down; missing values were also filled in conservatively.
#
# </details>
#
# 3. If patients on the drug get a 40% fall, what share must stay on it for the all-patient fall to be 36.5%?
#
# <details><summary>Answer</summary>
#
# 36.5 / 40 = 91%. If patients on the drug get 37%, it takes 99%.
#
# </details>
#
# ### Try one change
#
# BROADWAY's patients started at 98 mg/dL, PREVAIL's at 103. **Predict:** does the same 36.5% give more or fewer mmol/L in PREVAIL? The next cell computes both.

# %%
for baseline in (98, 103):  # BROADWAY's and PREVAIL's baseline LDL-C, mg/dL
    print(f"Baseline {baseline} mg/dL: 36.5% = {baseline * 0.365:.1f} mg/dL = {baseline * 0.365 / MGDL_PER_MMOL:.2f} mmol/L")  # the absolute fall

# %% [markdown]
# **Answer.** More. The benefit in the model follows the absolute fall in mmol/L, so the same percentage is worth about 5% more at the higher baseline.

# %% [markdown]
# ### What step 04 passes on
#
# The base case applies 36.5% to every half-year of the trial. Step 14 also needs BROADWAY's fade as a half-year path (from
# the 3 Dec model: 30.9% and 29.2% in the two halves of year 1, then 24.0%).

# %%
HALF_YEARS = 14  # half-years of follow-up covered by the model (0-7 years)
PATH_BASE_CASE = [LDL_FALL] * HALF_YEARS  # the base case: 36.5% in every half-year
PATH_FADE = [30.9, 29.2] + [24.0] * (HALF_YEARS - 2)  # BROADWAY's fade by half-year (3 Dec model, from BROADWAY Table 2)
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("ldl_fall_pct_by_half_year", PATH_BASE_CASE, "% placebo-adjusted, half-years 1-14", "secondary; company statement", "a broker note of 18 May 2026; investor presentation 4 Nov 2026, slide 3", "31.5% in year 1, then 24.0-30.2% losing 0-4% a year"),
    ("ldl_fall_pct_by_half_year_bw_fade", PATH_FADE, "% placebo-adjusted, half-years 1-14", "observed (BROADWAY Table 2, everyone randomized)", "3 Dec model from BROADWAY NEJM 2025, Table 2", "used in step 14 only"),
    ("baseline_ldl_mgdl", BASELINE_LDL, "mg/dL", "company statement", "investor presentation 4 Nov 2026, slide 25", BASELINE_LDL),
    ("mgdl_per_mmol", MGDL_PER_MMOL, "mg/dL per mmol/L", "unit conversion", "standard", MGDL_PER_MMOL),
    ("ldl_fall_mmol", round(LDL_FALL_MMOL, 4), "mmol/L", "the base case, computed", "Step 04", "0.84 mmol/L in year 1, then 0.64-0.80"),
    ("broadway_on_treatment_ldl_fall_pct", ON_TREATMENT, "% placebo-adjusted by day", "company statement", "BROADWAY topline 10 Dec 2024, slide 9", "not used"),
    ("broadway_stopped_drug_year1", round(STOPPED, 4), "share of obicetrapib patients", "company statement", "BROADWAY topline 10 Dec 2024, slide 6", "not used"),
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
# **What Step 04 showed.** The base case's 36.5% (0.97 mmol/L on 103 mg/dL) matches the LDL-C fall in patients who keep
# taking obicetrapib (35-37% in BROADWAY, 37.8% against 4.6% in the pooled analysis). In everyone randomized,
# BROADWAY's fall faded to 24% by day 365, mostly because 11% of patients stopped the drug; the base case assumes PREVAIL
# loses very few.
