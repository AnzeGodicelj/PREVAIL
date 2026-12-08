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
# # PREVAIL step 05: Lipid worth: apoB against LDL-C
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How much each point of obicetrapib's LDL-C lowering is worth, compared with the drugs behind the CTT and k calibrations.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("05", globals())  # run steps 01 to 04 silently, once per kernel
THIS_STEP = "05"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 05. Lipid worth: apoB against LDL-C
#
# **The question.** How much each point of obicetrapib's LDL-C lowering is worth, compared with the drugs behind the CTT and k calibrations.

# %% [markdown]
# **Which lipid number carries the benefit?** In BROADWAY, apoB fell 0.57 times as much as LDL-C (observed). For
# evolocumab, apoB fell 0.80 times as much (44% against 55%, VESALIUS-CV). If apoB, not LDL-C, carries the benefit,
# each point of obicetrapib's LDL-C fall is worth 0.57 / 0.80 = 0.71 of a point of a PCSK9 inhibitor's (the
# **lipid worth**). Ference et al. (JAMA 2017) tested this with genetics. People who inherit CETP variants together with
# statin-like HMGCR variants have the same LDL-C fall but a smaller apoB fall, like a CETP inhibitor added to a statin;
# their lower risk matched the apoB fall, not the LDL-C fall. In a second test, variants with discordant LDL-C and apoB
# effects gave the same risk cut per 10 mg/dL of apoB as ordinary LDL-C variants (odds ratio 0.772 against 0.788), but
# only about half the risk cut per 10 mg/dL of LDL-C (0.916 against 0.831). We therefore centre the lipid worth on the
# apoB reading and keep Ference's uncertainty: worth = 0.71 × (per-apoB benefit of discordant variants / per-apoB
# benefit of LDL-C variants), with that ratio drawn from its estimate and standard error (cut at 1.0, LDL-C at face
# value). Lp(a) lowering (34% in BROADWAY) is left out: at PREVAIL's median Lp(a) of 38 nmol/L the absolute fall is
# small, and the size of its benefit is not established.

# %%
show_source("src_vesalius_ldl.png",
            "Bohula EA et al. Evolocumab in patients without a previous myocardial infarction or stroke (VESALIUS-CV). "
            "N Engl J Med 2026;394:117-28, Results (Lipid Data), page 120. Peer-reviewed. The same paragraph gives "
            "-55% for LDL-C and -44% for apoB at 48 weeks.")  # VESALIUS LDL screenshot
show_source("src_ference2017_fig4.png",
            "Ference BA et al. Association of genetic variants related to CETP inhibitors and statins with lipoprotein "
            "levels and cardiovascular risk. JAMA 2017;318:947-56, Figure 4, page 954. Peer-reviewed.")  # Ference screenshot
FERENCE = pd.read_csv(io.StringIO("""score,per,odds_ratio,low95,high95
discordant variants (21),10 mg/dL lower LDL-C,0.916,0.890,0.943
LDL-C variants (36),10 mg/dL lower LDL-C,0.831,0.816,0.847
discordant variants (21),10 mg/dL lower apoB,0.772,0.701,0.844
LDL-C variants (36),10 mg/dL lower apoB,0.788,0.769,0.807
"""))  # Ference 2017 JAMA, Figure 4 p.954: odds ratio of coronary heart disease (observed, genetic)
display(FERENCE)  # show the table
se = lambda lo, hi: (np.log(hi) - np.log(lo)) / (2 * 1.96)  # standard error of a log odds ratio from its 95% CI
b_disc, b_ldl = np.log(FERENCE.odds_ratio[2]), np.log(FERENCE.odds_ratio[3])  # log odds ratios per 10 mg/dL apoB
s_disc, s_ldl = se(FERENCE.low95[2], FERENCE.high95[2]), se(FERENCE.low95[3], FERENCE.high95[3])  # their standard errors
APOB_RATIO_FER = float(b_disc / b_ldl)  # per-apoB benefit of discordant variants relative to LDL-C variants
APOB_RATIO_FER_SE = float(APOB_RATIO_FER * np.sqrt((s_disc / b_disc) ** 2 + (s_ldl / b_ldl) ** 2))  # its standard error (delta method)
LDL_RATIO_FER = float(np.log(FERENCE.odds_ratio[0]) / np.log(FERENCE.odds_ratio[1]))  # per-LDL-C benefit, discordant / LDL-C variants
WORTH_MEAN = M_LOW * APOB_RATIO_FER  # centre of the lipid worth
WORTH_SD = M_LOW * APOB_RATIO_FER_SE  # spread of the lipid worth
print(f"Per-apoB benefit ratio {APOB_RATIO_FER:.2f} (SE {APOB_RATIO_FER_SE:.2f}); per-LDL-C ratio {LDL_RATIO_FER:.2f}")  # print
print(f"Lipid worth: mean {WORTH_MEAN:.2f}, SD {WORTH_SD:.2f}, cut at 1.0")  # print
check("fer_apob_ratio", APOB_RATIO_FER, 1.09, 0.005)  # quoted below
check("fer_apob_se", APOB_RATIO_FER_SE, 0.21, 0.005)  # quoted below
check("fer_ldl_ratio", LDL_RATIO_FER, 0.47, 0.005)  # quoted below
check("worth_mean", WORTH_MEAN, 0.78, 0.005)  # quoted below
check("worth_sd", WORTH_SD, 0.15, 0.005)  # quoted below

# %% [markdown]
# **What it shows.** Per 10 mg/dL of apoB, the discordant variants cut risk 1.09 times as much (in log terms) as
# ordinary LDL-C variants (standard error 0.21): the same, within error. Per 10 mg/dL of LDL-C they cut it only 0.47
# times as much. So risk follows apoB. The lipid worth in each world is drawn from a Normal distribution with mean
# 0.71 × 1.09 = 0.78 and standard deviation 0.71 × 0.21 = 0.15, cut at 1.0 (observed inputs; the formula is a
# modelling choice). In v01 the worth ran evenly from 0.71 to 1.00 (mean 0.86).
#
# **The company's view.** Management argues that non-HDL-C, not apoB, best predicts a CETP inhibitor's benefit,
# because REVEAL's result tracked its non-HDL-C fall (fireside chat after the AHA 2026 meeting; company statement). The
# code below shows that in BROADWAY non-HDL-C fell 1.15 to 1.22 times as many mg/dL as LDL-C. We have no matching
# non-HDL-C figures for the five add-on trials, so the non-HDL-C reading cannot be put on the same scale as k. It would
# sit near or above LDL-C at face value (worth 1.0), which Section 11 shows. Ference's genetic data favour apoB, so the
# main forecast keeps the apoB centre.

# %%
BW_NONHDL_BASE, BW_LDL_BASE = 125.0, 98.0  # BROADWAY blinded baseline means, mg/dL (Investor Day 5 Aug 2026, slide 93; company statement)
bw = BROADWAY.set_index(["lipid", "day"]).diff_pp  # placebo-adjusted % change by lipid and day
NONHDL_RATIO = {day: float(bw["non-HDL-C", day] * BW_NONHDL_BASE / (bw["LDL-C", day] * BW_LDL_BASE)) for day in (84, 365)}  # mg/dL fall, non-HDL-C over LDL-C
print(f"Non-HDL-C fall / LDL-C fall in mg/dL: day 84 {NONHDL_RATIO[84]:.2f}, day 365 {NONHDL_RATIO[365]:.2f}")  # print
check("nonhdl_84", NONHDL_RATIO[84], 1.15, 0.005)  # quoted above
check("nonhdl_365", NONHDL_RATIO[365], 1.22, 0.005)  # quoted above
# %% [markdown]
# ### What step 05 passes on
#
# The values below go to `outputs/step05.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("apob_over_ldl_evolocumab", APOB_RATIO_REF, "apoB fall / LDL-C fall", "observed", "VESALIUS-CV NEJM 2026, p.120"),
 ("worth_apob_reading", M_LOW, "worth relative to the reference drugs", "observed ratio of ratios", "Step 05"),
 ("ference_apob_ratio", [APOB_RATIO_FER, APOB_RATIO_FER_SE], "per-apoB benefit, discordant / LDL-C variants (estimate, SE)", "observed (genetic)", "Ference JAMA 2017, Figure 4"),
 ("lipid_worth", [WORTH_MEAN, WORTH_SD], "mean and SD, cut at 0 and 1", "assumed formula on observed inputs", "Step 05"),
 ("nonhdl_over_ldl_mgdl", [NONHDL_RATIO[84], NONHDL_RATIO[365]], "non-HDL-C fall / LDL-C fall in mg/dL, days 84 and 365", "observed", "BROADWAY Table 2; Investor Day slide 93")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 05 showed.** Genetic evidence says the benefit follows apoB, so each point of obicetrapib's LDL-C lowering counts about 0.78 (SD 0.15) of a point for the reference drugs.
