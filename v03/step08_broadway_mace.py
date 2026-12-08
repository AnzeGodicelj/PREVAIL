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
# # PREVAIL step 08: BROADWAY's own MACE result as evidence
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How BROADWAY's exploratory MACE-4 result (HR 0.79) should weight the possible worlds.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("08", globals())  # run steps 01 to 07 silently, once per kernel
THIS_STEP = "08"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 08. BROADWAY's own MACE result as evidence
#
# **The question.** How BROADWAY's exploratory MACE-4 result (HR 0.79) should weight the possible worlds.

# %% [markdown]
# **What it shows.** For REVEAL, the model predicts HR 0.94 for a 17 mg/dL non-HDL-C fall over 4.1 years
# (modelled); REVEAL observed 0.93 (95% CI 0.88-0.99) for major vascular events. The check passes. For ACCELERATE, the
# model predicts 0.91 to 0.94 (LDL-C to apoB reading); the trial observed 1.01 (0.91-1.11) and stopped early for
# futility at 26 months. The prediction sits inside ACCELERATE's confidence interval, so the trial does not refute the
# model, but it is the one result that points toward a smaller class effect.
#
# For the other two trials, the same calculation predicts HR 1.00 for dal-OUTCOMES (no LDL-C change) and 0.94 for
# ILLUMINATE (22.4 mg/dL lower LDL-C over a median of 1.5 years). dal-OUTCOMES observed 1.04 (0.93-1.16) and was stopped
# for futility at 71% of its planned events: no lipid change, no benefit, as the model says. ILLUMINATE observed 1.25
# (1.09-1.44), a hazard 1.33 times the lipid prediction, with higher blood pressure and aldosterone on torcetrapib: an
# off-target harm that the lipid calculation cannot see. The model keeps a 10% chance that obicetrapib has no benefit
# at all (modelling choice for unknown off-target effects); it does not model a harm like torcetrapib's.
#
# ### 5.5 What BROADWAY's own MACE result adds
#
# **What we do.** BROADWAY counted MACE-4 events as an exploratory endpoint over one year: 70 of 1,686 patients on
# obicetrapib (4.2%) and 44 of 844 on placebo (5.2%), HR 0.79 (95% CI 0.54-1.15). This is evidence about obicetrapib
# itself, but it is noisy (114 events). We use it to **reweight** the simulated worlds: each world predicts BROADWAY's
# 1-year HR from its own inputs (k, lipid worth, BROADWAY's year-1 LDL-C fall and baseline of 98 mg/dL, the year-1 CTT
# values). Worlds whose prediction sits close to 0.79 get more weight. The weight is the Normal likelihood of the
# observed log HR, with its standard error of 0.19.
#
# **Toy example: updating on one noisy result.** Two worlds are equally likely before the data: A has HR 0.95, B has
# HR 0.85. A trial observes 0.79 with a standard error of 0.19 on the log scale. The likelihood of the observation is
# 0.25 in world A and 0.37 in world B (Normal density at the distance in standard errors). After the data, world B
# has weight 0.37 / (0.25 + 0.37) = 60%. A noisy result moves the weights, but not far.

# %%
toy_like = {hr: stats.norm.pdf((np.log(0.79) - np.log(hr)) / 0.19) for hr in (0.95, 0.85)}  # toy: likelihood in each world
print(f"Toy: likelihood A {toy_like[0.95]:.2f}, B {toy_like[0.85]:.2f}; weight of B after the data "
      f"{toy_like[0.85] / (toy_like[0.95] + toy_like[0.85]):.0%}")  # toy result
show_source("src_deck_broadway_components.png", "NewAmsterdam Pharma, investor presentation as of 4 November 2026, "
            "slide 21 (BROADWAY MACE components). Company statement; the 4.2%, 5.2% and HR 0.79 also appear in the "
            "NEJM paper, page 59 (Section 6 screenshot).")  # screenshot
LHR_BW_OBS = np.log(0.79)  # BROADWAY observed MACE-4 log HR (NEJM 2025, p.59; observed, exploratory)
SE_BW = (np.log(1.15) - np.log(0.54)) / (2 * 1.96)  # its standard error from the 95% CI
BW_BASE_MMOL = 98.2 / MGDL_PER_MMOL  # BROADWAY baseline LDL-C, mmol/L (Table 1: 98.1 and 98.4 mg/dL)
print(f"BROADWAY: log HR {LHR_BW_OBS:.3f}, standard error {SE_BW:.3f}")  # print
check("se_bw", SE_BW, 0.19, 0.005)  # quoted above
show_source("src_invday_slide89_landmark.png", "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 89 (BROADWAY "
            "MACE-4 Kaplan-Meier curve and landmark analysis at 6 months). Company statement; post hoc.")  # screenshot

# %% [markdown]
# **A check on the lag in BROADWAY itself.** The company split the same BROADWAY MACE-4 data at 6 months (Investor Day,
# slide 89): HR 0.98 (95% CI 0.55-1.72) in months 0-6 and 0.66 (0.40-1.10) in months 6-12 (company statement, post
# hoc). No early benefit and a later one is the pattern the CTT lag predicts. Both intervals are wide, so the model does
# not use the split; it uses only the 1-year HR.

# %% [markdown]
# ### What step 08 passes on
#
# The values below go to `outputs/step08.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("broadway_log_hr", LHR_BW_OBS, "log hazard ratio, MACE-4, 1 year", "observed (exploratory)", "BROADWAY NEJM 2025, p.59"),
 ("broadway_log_hr_se", SE_BW, "standard error", "observed", "BROADWAY NEJM 2025, p.59"),
 ("broadway_baseline_ldl_mmol", BW_BASE_MMOL, "mmol/L", "observed", "BROADWAY NEJM 2025, Table 1")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 08 showed.** BROADWAY's MACE-4 HR of 0.79 (standard error 0.19 on the log scale) reweights the worlds a little toward a working drug; the company's landmark split fits the CTT lag.
