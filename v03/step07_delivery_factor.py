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
# # PREVAIL step 07: How much of the CTT benefit add-on drugs deliver (k)
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** The share of the CTT-predicted benefit per mmol/L that a new non-statin drug delivers, and a check against the CETP-inhibitor trials.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("07", globals())  # run steps 01 to 06 silently, once per kernel
THIS_STEP = "07"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 07. How much of the CTT benefit add-on drugs deliver (k)
#
# **The question.** The share of the CTT-predicted benefit per mmol/L that a new non-statin drug delivers, and a check against the CETP-inhibitor trials.

# %% [markdown]
# ### 5.3 How much of the CTT benefit do newer add-on drugs deliver?
#
# **What we do.** CTT comes from statins. We check five newer drugs added to statins: ezetimibe (IMPROVE-IT),
# evolocumab (FOURIER, VESALIUS-CV), alirocumab (ODYSSEY OUTCOMES) and bempedoic acid (CLEAR Outcomes). For each, we
# predict the hazard ratio from its LDL-C difference, its follow-up and the CTT values with the lag. We then compare
# with the observed hazard ratio. The **delivery factor** k is observed log HR divided by predicted log HR: k = 1 means
# the drug delivered the full statin-based benefit per mmol/L.
#
# **Toy example: a delivery factor.** CTT predicts HR 0.80 (log −0.223). The trial observes 0.85 (log −0.163).
# k = −0.163 / −0.223 = 0.73: the drug delivered 73% of the predicted log benefit.

# %%
print(f"Toy: k = ln(0.85) / ln(0.80) = {np.log(0.85) / np.log(0.80):.2f}")  # toy delivery factor

# %%
ADDON = pd.read_csv(io.StringIO("""trial|drug|ldl_diff_mgdl|ldl_note|fu_years|hr|low95|high95|endpoint|source
IMPROVE-IT|ezetimibe|15.8|time-weighted average over the trial|6.0|0.928|0.88|0.98|CHD death, MI, stroke or coronary revascularization >=30 days|Cannon CP et al. NEJM 2015;372:2387-97, abstract p.2387 and Table 2 p.2393
FOURIER|evolocumab|56|at 48 weeks|2.2|0.83|0.77|0.90|CTTC composite: coronary death, MI, stroke or coronary revascularization|Sabatine MS et al. NEJM 2017;376:1713-22, abstract p.1713 and Table 2 p.1718
ODYSSEY OUTCOMES|alirocumab|46|time average of 53 (4 months), 48 (12 months), 37 (48 months)|2.8|0.85|0.78|0.93|CHD death, MI, ischaemic stroke or unstable angina|Schwartz GG et al. NEJM 2018;379:2097-107, p.2102 and Table 2 p.2103
CLEAR Outcomes|bempedoic acid|22.0|time-averaged over the trial|3.38|0.87|0.79|0.96|CV death, MI, stroke or coronary revascularization|Nissen SE et al. NEJM 2023;388:1353-64, abstract p.1353 and Results
VESALIUS-CV|evolocumab|63|at 48 weeks (lipid substudy)|4.6|0.81|0.73|0.89|CHD death, MI, ischaemic stroke or ischaemia-driven arterial revascularization|Bohula EA et al. NEJM 2026;394:117-28, abstract p.117 and p.120
"""), sep="|")  # observed inputs; ODYSSEY's 46 mg/dL is the time average computed below
ody_t, ody_d = np.array([0, 1 / 3, 1, 2.8]), np.array([53, 53, 48, 48 - (48 - 37) * (1.8 / 3)])  # ODYSSEY ITT differences, linear between visits
ADDON.loc[ADDON.trial == "ODYSSEY OUTCOMES", "ldl_diff_mgdl"] = round(float(np.trapezoid(ody_d, ody_t) / 2.8))  # time average, mg/dL
ADDON["ldl_diff_mmol"] = ADDON.ldl_diff_mgdl / MGDL_PER_MMOL  # LDL-C difference, mmol/L


def predict_lhr(dmmol, T, kind="mve", lag=True, table="by_year"):
    """CTT-predicted log HR for a steady LDL-C lowering dmmol (mmol/L) in a trial with median follow-up T years."""
    return dmmol * np.sum(event_year_weights(T) * ctt_beta(kind, lag, table))  # event-weighted sum over the years


def calibrate_k(lag=True, table="by_year"):
    """Delivery factor k from the five add-on trials, for a given CTT table and lag.

    Returns per-trial predictions and k, the random-effects mean, its standard error, the plain spread (SD), Q and tau^2."""
    pred = np.array([predict_lhr(d, T, "mve", lag, table) for d, T in zip(ADDON.ldl_diff_mmol, ADDON.fu_years)])  # predicted log HRs
    obs = np.log(ADDON.hr.values)  # observed log HRs
    se = (np.log(ADDON.high95.values) - np.log(ADDON.low95.values)) / (2 * 1.96)  # their standard errors, from the 95% CIs
    k, se_k = obs / pred, se / np.abs(pred)  # delivery factor of each trial and its standard error
    w = 1 / se_k ** 2  # inverse-variance weights
    k_fixed = np.sum(w * k) / np.sum(w)  # pooled delivery factor (fixed effect)
    q = np.sum(w * (k - k_fixed) ** 2)  # heterogeneity statistic
    tau2 = max(0.0, (q - (len(k) - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))  # between-trial variance (DerSimonian-Laird)
    w_re = 1 / (se_k ** 2 + tau2)  # random-effects weights
    return dict(pred=pred, k=k, mean=float(np.sum(w_re * k) / np.sum(w_re)), se=float(np.sqrt(1 / np.sum(w_re))),
                sd=float(np.std(k, ddof=1)), q=float(q), tau2=float(tau2))  # results


CAL = calibrate_k()  # main calibration: CTT values by year, with the lag
ADDON["pred_lhr"], ADDON["k"] = CAL["pred"], CAL["k"]  # per-trial prediction and delivery factor
K_MEAN, K_SE, K_SD, Q, TAU2 = CAL["mean"], CAL["se"], CAL["sd"], CAL["q"], CAL["tau2"]  # random-effects mean, its SE, plain SD, Q, tau^2
CAL_V01 = calibrate_k(table="v01")  # the same calibration with v01's CTT shortcut, for comparison
K_V01 = CAL_V01["mean"]  # its mean k
print(f"k with v01's CTT shortcut (later years = year 1-2): {K_V01:.2f}")  # print
show_cols = ["trial", "ldl_diff_mgdl", "fu_years", "hr", "low95", "high95", "pred_lhr", "k"]  # columns to show
display(ADDON[show_cols].assign(pred_hr=np.exp(ADDON.pred_lhr)).round(3))  # show the table
print(f"Delivery factor k: mean {K_MEAN:.2f} (standard error {K_SE:.2f}), spread of the five trials (SD) {K_SD:.2f}; "
      f"heterogeneity Q = {Q:.1f} on 4 degrees of freedom, between-trial variance {TAU2:.3f}")  # print
check("k_mean", K_MEAN, 0.59, 0.01)  # quoted below
check("k_sd", K_SD, 0.20, 0.01)  # quoted below
check("k_min", ADDON.k.min(), 0.51, 0.005)  # quoted below
check("k_max", ADDON.k.max(), 1.01, 0.005)  # quoted below
check("k_se", K_SE, 0.07, 0.005)  # quoted below
check("k_v01", K_V01, 0.64, 0.005)  # quoted below
check("Q", Q, 2.0, 0.05)  # quoted below

# %%
show_source("src_improveit_ldl.png", "Cannon CP et al. Ezetimibe added to statin therapy after acute coronary syndromes "
            "(IMPROVE-IT). N Engl J Med 2015;372:2387-97, abstract (Results), page 2387. Peer-reviewed.")  # screenshot
show_source("src_fourier_ldl.png", "Sabatine MS et al. FOURIER. N Engl J Med 2017;376:1713-22, abstract (Results), "
            "page 1713. Peer-reviewed.")  # screenshot
show_source("src_odyssey_ldl.png", "Schwartz GG et al. Alirocumab and cardiovascular outcomes after acute coronary "
            "syndrome (ODYSSEY OUTCOMES). N Engl J Med 2018;379:2097-107, Results, page 2102. Peer-reviewed.")  # screenshot
show_source("src_clear_abstract.png", "Nissen SE et al. Bempedoic acid and cardiovascular outcomes in statin-intolerant "
            "patients (CLEAR Outcomes). N Engl J Med 2023;388:1353-64, abstract (Results), page 1353. Peer-reviewed. "
            "The time-averaged difference of 22.0 mg/dL is in the Results section.")  # screenshot
show_source("src_vesalius_abstract.png", "Bohula EA et al. VESALIUS-CV. N Engl J Med 2026;394:117-28, abstract "
            "(Results), page 117. Peer-reviewed.")  # screenshot

# %%
fig, ax = plt.subplots()  # one chart
ypos = np.arange(len(ADDON))[::-1]  # one row per trial, top to bottom
ax.hlines(ypos, ADDON.low95, ADDON.high95, color=TEXT, lw=0.9)  # thin line = observed 95% CI
ax.plot(ADDON.hr, ypos, "o", color=TEXT, ms=5)  # dot = observed HR
ax.plot(np.exp(ADDON.pred_lhr), ypos, "D", mfc="white", mec=GOLD, mew=1.5, ms=5.5)  # open diamond = CTT prediction
for y, row in zip(ypos, ADDON.itertuples()):  # labels
    ax.text(1.005, y, f"{row.trial} ({row.ldl_diff_mgdl:.0f} mg/dL, {row.fu_years} y): k = {row.k:.2f}", va="center", fontsize=8)  # direct label
ax.axvline(1.0, color=NOTE, ls="--", lw=0.8)  # no-effect line
ax.text(1.0, len(ADDON) - 0.35, "No effect", color=NOTE, fontsize=7.5, ha="center")  # its label
ax.set_yticks([])  # no y ticks
ax.set_xlim(0.6, 1.25)  # x range with room for labels
ax.set_ylim(-0.7, len(ADDON) - 0.2)  # y range
ax.set_xlabel("Hazard ratio (drug against placebo or control)")  # x axis
show_plot("addon_calibration",
          f"Newer add-on drugs delivered about {K_MEAN:.0%} of the statin-based benefit predicted for their LDL-C lowering. "
          "Black dots are observed hazard ratios with 95% confidence intervals (thin lines). Open gold diamonds are the "
          "CTT predictions from each trial's LDL-C difference, follow-up and the year-1 lag. k is observed log HR over "
          "predicted log HR. n = five trials (18,144 + 27,564 + 18,924 + 13,970 + 12,257 patients). Observed HRs; "
          "predictions modelled. FOURIER's and VESALIUS-CV's LDL-C differences are at 48 weeks and overstate the "
          "average over the trial, which pulls their k down.",
          "IMPROVE-IT, FOURIER, ODYSSEY OUTCOMES, CLEAR Outcomes and VESALIUS-CV papers (pages in the table above); "
          "CTT 2010 web appendix, Webfigure 1.")  # save and caption

# %% [markdown]
# **What it shows.** The five drugs delivered on average k = 0.59 of the CTT-predicted log benefit (modelled;
# standard error 0.07). The five values (0.51 to 1.01) differ no more than chance alone would make them (heterogeneity
# Q = 2.0 on 4 degrees of freedom), so the formal between-drug variance is zero. Obicetrapib is a new drug class, so we
# use the plain spread of the five values, 0.20, as the spread for a new drug (modelling choice). Part of the
# shortfall is measurement: two trials report LDL-C at 48 weeks, which is larger than the average over the trial.
# Each world draws k from a Normal distribution with mean 0.59 and standard deviation 0.20, cut at 0. With v01's
# shortcut (all later years at the year 1-2 value), the same calibration gives 0.64: the full table predicts more
# benefit in years 2 to 5, so the trials delivered a smaller share of it. Because k and the forecast use the same
# table, most of the table change cancels out.
#
# ### 5.4 The check against the CETP-inhibitor trials
#
# **What we do.** We run the same calculation for the two CETP inhibitors that lowered LDL-C in outcome trials,
# anacetrapib (REVEAL) and evacetrapib (ACCELERATE). We then run it for the other two: torcetrapib (ILLUMINATE) lowered
# LDL-C but raised blood pressure and aldosterone, an off-target harm; dalcetrapib (dal-OUTCOMES) hardly lowered LDL-C.
# For these two the lipid calculation is a check of the model's "no lipid benefit" and "off-target harm" logic.

# %%
show_source("src_reveal_fig2.png", "HPS3/TIMI55-REVEAL Collaborative Group. Effects of anacetrapib in patients with "
            "atherosclerotic vascular disease (REVEAL). N Engl J Med 2017;377:1217-27, Figure 2, page 1224. Peer-reviewed.")  # screenshot
show_source("src_reveal_abstract.png", "REVEAL. N Engl J Med 2017;377:1217-27, abstract (Results), page 1217. Peer-reviewed.")  # screenshot
show_source("src_accelerate_tab2.png", "Lincoff AM et al. Evacetrapib and cardiovascular outcomes in high-risk vascular "
            "disease (ACCELERATE). N Engl J Med 2017;376:1933-42, Table 2, page 1939. Peer-reviewed.")  # screenshot
show_source("src_deck_cetp_trials.png", "NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 15 "
            "(prior CETP inhibitor outcome trials). Company statement.")  # screenshot

# %%
CETP = pd.read_csv(io.StringIO("""trial|drug|lipid_fall_mgdl_low|lipid_fall_mgdl_high|fu_years|hr|low95|high95|status
REVEAL|anacetrapib|17|17|4.1|0.93|0.88|0.99|peer-reviewed: non-HDL-C 17 mg/dL lower at the midpoint; HR for major vascular events (Figure 2)
ACCELERATE|evacetrapib|15.6|30.1|2.17|1.01|0.91|1.11|peer-reviewed: LDL-C -31.1% vs +6.0% and apoB -15.5% vs +3.8% at 3 months (Table 2) on a baseline of 81.1 mg/dL
"""), sep="|")  # REVEAL and ACCELERATE (observed); ACCELERATE low end = apoB reading, high end = LDL-C (direct assay) at face value
acc_ldl_pp = 31.1 + 6.0  # ACCELERATE placebo-adjusted LDL-C fall, percentage points (Table 2)
acc_apob_pp = 15.5 + 3.8  # ACCELERATE placebo-adjusted apoB fall, percentage points (Table 2)
check("acc_ldl_mgdl", 81.1 * acc_ldl_pp / 100, 30.1, 0.05)  # high end, mg/dL
check("acc_apob_equiv", 81.1 * acc_ldl_pp / 100 * (acc_apob_pp / acc_ldl_pp) / APOB_RATIO_REF, 19.6, 0.1)  # apoB-equivalent, mg/dL
CETP.loc[CETP.trial == "ACCELERATE", "lipid_fall_mgdl_low"] = round(81.1 * acc_apob_pp / 100 / APOB_RATIO_REF, 1)  # apoB reading in LDL-C-equivalent mg/dL
for col in ("low", "high"):  # predicted HR at both ends of the lipid reading
    dm = CETP[f"lipid_fall_mgdl_{col}"] / MGDL_PER_MMOL  # mmol/L
    CETP[f"pred_hr_{col}"] = [np.exp(K_MEAN * predict_lhr(d, T)) for d, T in zip(dm, CETP.fu_years)]  # prediction with k
display(CETP[["trial", "lipid_fall_mgdl_low", "lipid_fall_mgdl_high", "fu_years", "hr", "low95", "high95",
              "pred_hr_low", "pred_hr_high"]].round(3))  # show the check
REVEAL_PRED = float(CETP.pred_hr_low[0])  # REVEAL predicted HR
check("reveal_pred", REVEAL_PRED, 0.94, 0.005)  # quoted below
check("accelerate_pred_low", CETP.pred_hr_high[1], 0.91, 0.005)  # quoted below (LDL-C reading, larger fall)
check("accelerate_pred_high", CETP.pred_hr_low[1], 0.94, 0.005)  # quoted below (apoB reading, smaller fall)

# %%
show_source("src_illuminate_abstract.png", "Barter PJ et al. Effects of torcetrapib in patients at high risk for "
            "coronary events (ILLUMINATE). N Engl J Med 2007;357:2109-22, abstract (Results), page 2109. Peer-reviewed.")  # screenshot
show_source("src_illuminate_tab3.png", "ILLUMINATE. N Engl J Med 2007;357:2109-22, Table 3 (top rows), page 2117. Peer-reviewed.")  # screenshot
show_source("src_dal_abstract.png", "Schwartz GG et al. Effects of dalcetrapib in patients with a recent acute coronary "
            "syndrome (dal-OUTCOMES). N Engl J Med 2012;367:2089-99, abstract (Results), page 2089. Peer-reviewed.")  # screenshot
CETP_OTHER = pd.read_csv(io.StringIO("""trial|drug|ldl_fall_mgdl|fu_years|hr|low95|high95|off_target|source
ILLUMINATE|torcetrapib|22.4|1.51|1.25|1.09|1.44|systolic BP +5.4 mm Hg (placebo +0.9), aldosterone up|NEJM 2007;357:2109-22: LDL-C -21.5 vs +0.9 mg/dL at 12 months (Table 2 p.2114); median follow-up 550 days (p.2116); HR Table 3 p.2117
dal-OUTCOMES|dalcetrapib|0.0|2.58|1.04|0.93|1.16|systolic BP +0.6 mm Hg; CRP +18%|NEJM 2012;367:2089-99: 'minimal effect on LDL cholesterol' (abstract; Figure 1B p.2094); median follow-up 31 months; HR abstract p.2089
"""), sep="|")  # the other two CETP-inhibitor outcome trials (observed)
CETP_OTHER["pred_hr"] = [np.exp(K_MEAN * predict_lhr(d / MGDL_PER_MMOL, T)) for d, T in zip(CETP_OTHER.ldl_fall_mgdl, CETP_OTHER.fu_years)]  # lipid-only prediction
CETP_OTHER["gap_log"] = np.log(CETP_OTHER.hr) - np.log(CETP_OTHER.pred_hr)  # observed minus predicted, log scale
display(CETP_OTHER[["trial", "ldl_fall_mgdl", "fu_years", "hr", "low95", "high95", "pred_hr", "off_target"]].round(3))  # show it
check("illum_pred", CETP_OTHER.pred_hr[0], 0.94, 0.005)  # quoted below
check("illum_excess", np.exp(CETP_OTHER.gap_log[0]), 1.33, 0.005)  # quoted below
check("dal_pred", CETP_OTHER.pred_hr[1], 1.00, 0.005)  # quoted below

# %% [markdown]
# ### What step 07 passes on
#
# The values below go to `outputs/step07.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("k", [K_MEAN, K_SD], "mean and SD of the delivered share (cut at 0)", "computed from five trials; SD assumed", "Step 07"),
 ("k_by_trial", dict(zip(ADDON.trial, ADDON.k.round(4))), "delivered share", "modelled from observed HRs", "IMPROVE-IT, FOURIER, ODYSSEY, CLEAR, VESALIUS-CV"),
 ("k_standard_error", K_SE, "standard error of the mean", "modelled", "Step 07"),
 ("reveal_predicted_hr", REVEAL_PRED, "hazard ratio", "modelled (check: observed 0.93)", "REVEAL NEJM 2017"),
 ("cetp_other_predicted_hr", dict(zip(CETP_OTHER.trial, CETP_OTHER.pred_hr.round(4))), "hazard ratio", "modelled (observed 1.25 and 1.04)", "ILLUMINATE 2007; dal-OUTCOMES 2012")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 07 showed.** Newer add-on drugs delivered on average 59% of the CTT-predicted benefit (spread 0.20). The same method predicts REVEAL well and dal-OUTCOMES' null result; ILLUMINATE's harm was off-target.
