# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PREVAIL step 04: The LDL-C path obicetrapib keeps
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How much LDL-C lowering obicetrapib keeps in year 1 and in later years.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("04", globals())  # run steps 01 to 03 silently, once per kernel
THIS_STEP = "04"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 04. The LDL-C path obicetrapib keeps
#
# **The question.** How much LDL-C lowering obicetrapib keeps in year 1 and in later years.

# %% [markdown]
# ## Section 5. The expected effect: from lipid lowering to a hazard ratio
#
# **The question.** What hazard ratio should we expect for MACE-4 and MACE-3, given how much obicetrapib lowers
# atherogenic lipids?
#
# **Why it matters.** The chance of a stop depends mostly on the true hazard ratio. This section builds its
# distribution from evidence, in four steps: (5.1) the lipid difference that obicetrapib keeps in PREVAIL; (5.2) the
# CTT relationship between LDL-C lowering and risk, with its lag; (5.3) how much of that relationship newer add-on
# drugs delivered; (5.4) a check against the CETP-inhibitor trials.
#
# ### 5.1 The lipid difference obicetrapib keeps
#
# **What we do.** We use BROADWAY, the 1-year trial of obicetrapib in 2,530 similar patients. Its Table 2 gives the
# placebo-adjusted change in LDL-C, apolipoprotein B (apoB, one protein per atherogenic particle) and non-HDL-C at
# each visit, in everyone randomized (so it already includes patients who stopped the drug).
#
# **Toy example: one patient's LDL-C difference.** A patient starts at 103 mg/dL. A 30% placebo-adjusted fall is
# 31 mg/dL. Divided by 38.67 mg/dL per mmol/L, that is 0.80 mmol/L.

# %%
toy_ldl, toy_fall = 103.0, 0.30  # toy: baseline LDL-C (mg/dL) and placebo-adjusted fall (fraction)
MGDL_PER_MMOL = 38.67  # unit conversion for cholesterol, mg/dL per mmol/L
print(f"Toy: {toy_ldl:.0f} mg/dL x {toy_fall:.0%} = {toy_ldl*toy_fall:.1f} mg/dL = {toy_ldl*toy_fall/MGDL_PER_MMOL:.2f} mmol/L")  # toy

# %%
show_source("src_broadway_tab2.png",
            "Nicholls SJ et al. Safety and efficacy of obicetrapib in patients at high cardiovascular risk (BROADWAY). "
            "N Engl J Med 2025;393:51-62, Table 2, page 57. Peer-reviewed.")  # BROADWAY Table 2 screenshot

# %%
BROADWAY = pd.read_csv(io.StringIO("""lipid,day,diff_pp,low95,high95
LDL-C,30,-36.6,-39.1,-34.2
LDL-C,84,-32.6,-35.8,-29.5
LDL-C,180,-32.7,-36.0,-29.4
LDL-C,270,-30.2,-33.6,-26.8
LDL-C,365,-24.0,-27.9,-20.1
apoB,84,-18.9,-20.8,-17.1
apoB,180,-18.3,-20.4,-16.2
apoB,365,-13.8,-16.2,-11.4
non-HDL-C,84,-29.4,-31.9,-27.0
non-HDL-C,180,-28.3,-30.9,-25.7
non-HDL-C,365,-23.0,-26.1,-20.0
"""))  # BROADWAY NEJM 2025 Table 2, p.57: placebo-adjusted least-squares mean % change, everyone randomized (observed)
ldl = BROADWAY[BROADWAY.lipid == "LDL-C"]  # LDL-C rows
days = np.r_[0, ldl.day.values]  # visit days with day 0 added
vals = -np.r_[ldl.diff_pp.values[0], ldl.diff_pp.values]  # day-0 value set to the day-30 value (modelling choice: full effect within 30 days)
LDL_YEAR1 = float(np.trapezoid(vals, days) / 365)  # time-averaged LDL-C fall over year 1, percent
apo = BROADWAY[BROADWAY.lipid == "apoB"].set_index("day").diff_pp  # apoB rows by day
APOB_RATIO_OBI = float(np.mean([apo[d] / ldl.set_index("day").diff_pp[d] for d in (84, 180, 365)]))  # apoB fall / LDL-C fall
APOB_RATIO_REF = 44 / 55  # apoB fall / LDL-C fall with evolocumab at 48 weeks (VESALIUS-CV, p.120; observed)
M_LOW = APOB_RATIO_OBI / APOB_RATIO_REF  # LDL-C worth, relative to the reference drugs, if apoB carries the benefit
BASE_LDL_MMOL = 103 / MGDL_PER_MMOL  # PREVAIL blinded mean baseline LDL-C, mmol/L (company statement)
L_LATE_LO, L_LATE_HI = 24.0, 30.2  # LDL-C fall after year 1 before extra attrition: BROADWAY day 365 and day 270 (modelling choice)
ATT_LO, ATT_HI = 0.0, 0.04  # extra yearly loss of effect after year 1 from stopping the drug or drop-in (modelling choice)
print(f"Year-1 time-averaged LDL-C fall: {LDL_YEAR1:.1f}% (placebo-adjusted)")  # print
print(f"apoB fall / LDL-C fall: obicetrapib {APOB_RATIO_OBI:.2f}, evolocumab {APOB_RATIO_REF:.2f}; ratio {M_LOW:.2f}")  # print
check("ldl_year1", LDL_YEAR1, 31.5, 0.1)  # quoted below
check("apob_ratio", APOB_RATIO_OBI, 0.57, 0.005)  # quoted below
check("m_low", M_LOW, 0.71, 0.005)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
offsets = {"LDL-C": -6, "non-HDL-C": 0, "apoB": 6}  # small day offsets so the marks do not overlap
colours = {"LDL-C": TEAL, "non-HDL-C": GOLD, "apoB": TEXT}  # one colour per lipid
for lipid, grp in BROADWAY.groupby("lipid", sort=False):  # one series per lipid
    x = grp.day + offsets[lipid]  # shifted days
    ax.vlines(x, -grp.high95, -grp.low95, color=colours[lipid], lw=0.9)  # thin line = 95% confidence interval
    ax.plot(x, -grp.diff_pp, "o", color=colours[lipid], ms=4.5)  # dot = estimate
    ax.plot(x, -grp.diff_pp, "-", color=colours[lipid], lw=0.8, alpha=0.6)  # connecting line
    nudge = {"LDL-C": 1.3, "non-HDL-C": -1.3, "apoB": 0}[lipid]  # keep end labels apart
    ax.text(x.iloc[-1] + 9, -grp.diff_pp.iloc[-1] + nudge, lipid, color=colours[lipid], va="center", fontsize=8.5)  # direct label
ax.axhline(LDL_YEAR1, color=NOTE, ls="--", lw=0.8)  # year-1 average reference
ax.text(415, LDL_YEAR1 + 0.6, f"LDL-C year-1 average {LDL_YEAR1:.1f}%", color=NOTE, fontsize=8, ha="right")  # its label
ax.set_xlim(0, 420)  # x range
ax.set_ylim(0, 42)  # y range
ax.set_xlabel("Day after randomization in BROADWAY")  # x axis
ax.set_ylabel("Placebo-adjusted fall (%)")  # y axis
show_plot("broadway_lipid_path",
          "Obicetrapib's placebo-adjusted fall in LDL-C fades from 37% at day 30 to 24% at day 365, and apoB falls "
          "about 0.57 times as much as LDL-C. Dots are least-squares mean differences (obicetrapib minus placebo) in "
          "BROADWAY, everyone randomized (n = 2,530; 1,686 obicetrapib, 844 placebo); thin vertical lines are 95% "
          "confidence intervals. Teal = LDL-C (measured by preparative ultracentrifugation), gold = non-HDL-C, "
          "black = apoB. The dashed line is the time-averaged LDL-C fall over year 1 used in the model. Observed.",
          "Nicholls SJ et al. N Engl J Med 2025;393:51-62, Table 2, page 57.")  # save and caption

# %% [markdown]
# **How the numbers here are made.** Year 1 uses BROADWAY's time-averaged LDL-C fall, 31.5% (observed; the day-30
# value is used from day 0, a modelling choice). After year 1, each world draws a fall between 24.0% (BROADWAY day 365)
# and 30.2% (day 270), then loses 0% to 4% of it each year (modelling choice for more stopping and drop-in over 4
# years). The difference in mmol/L is the fall times PREVAIL's blinded baseline, 103 mg/dL = 2.66 mmol/L.

# %% [markdown]
# ### What step 04 passes on
#
# The values below go to `outputs/step04.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("ldl_fall_year1_pct", LDL_YEAR1, "% placebo-adjusted, time-averaged over year 1", "observed", "BROADWAY NEJM 2025, Table 2"),
 ("ldl_fall_later_pct", [L_LATE_LO, L_LATE_HI], "% placebo-adjusted after year 1", "assumed from BROADWAY days 270-365", "BROADWAY NEJM 2025, Table 2"),
 ("ldl_loss_per_year", [ATT_LO, ATT_HI], "share of the effect lost each later year", "assumed", "Step 04"),
 ("baseline_ldl_mmol", BASE_LDL_MMOL, "mmol/L", "company statement", "investor presentation 4 Nov 2026, slide 25 (103 mg/dL)"),
 ("apob_over_ldl_obicetrapib", APOB_RATIO_OBI, "apoB fall / LDL-C fall", "observed", "BROADWAY NEJM 2025, Table 2")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 04 showed.** Obicetrapib lowers LDL-C by about 31.5% averaged over year 1 and by 24-30% later in everyone randomized, but apoB by only 0.57 times as much.
