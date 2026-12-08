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
# # PREVAIL step 10: Event rates and the MACE-3 share
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How placebo event rates relate to baseline LDL-C in recent outcome trials, what share of MACE-4 events are MACE-3 events, and what the blinded rate can tell.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("10", globals())  # run steps 01 to 09 silently, once per kernel
THIS_STEP = "10"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 10. Event rates and the MACE-3 share
#
# **The question.** How placebo event rates relate to baseline LDL-C in recent outcome trials, what share of MACE-4 events are MACE-3 events, and what the blinded rate can tell.

# %% [markdown]
# ## Section 6. Event rates: PREVAIL against other outcome trials
#
# **The question.** How do placebo event rates in recent outcome trials relate to their baseline LDL-C, and what can
# PREVAIL's blinded (pooled) rate tell us?
#
# **Why it matters.** The company says PREVAIL's blinded rates are lower than in other trials and suggests a drug
# effect. This section puts the numbers side by side and shows what the blinded rate can and cannot tell.
#
# **What we do.** We type in, from each paper, the control arm's baseline LDL-C, follow-up and event counts for a
# 3-point and a 4-point composite. We convert counts to events per 100 patient-years: where the paper gives a
# Kaplan-Meier percentage at a fixed time t, rate = −ln(1 − percentage) / t; otherwise rate = events / (patients ×
# median follow-up). The second formula is approximate because patients do not all have the median follow-up.
#
# **Toy example: converting a count to a rate.** 1,000 placebo patients, median follow-up 3 years, 120 events:
# 120 / (1,000 × 3) = 4.0 events per 100 patient-years.

# %%
print(f"Toy: 120 / (1000 x 3) = {120 / (1000 * 3) * 100:.1f} events per 100 patient-years")  # toy rate

# %%
CVOT = pd.read_csv(io.StringIO("""trial|year|drug|control_n|baseline_ldl_mgdl|ldl_stat|fu_years|mace3_def|mace3_n|mace3_pct|mace3_km_years|mace4_def|mace4_n|mace4_pct|mace4_km_years|primary_hr|source
IMPROVE-IT|2015|ezetimibe|9077|93.8|mean|6.0|CV death, MI or stroke|1704|22.2|7|CHD death, MI, stroke or coronary revascularization >=30 days|2685|34.0|7|0.936|NEJM 2015;372:2387-97, Table 1 p.2390, Table 2 p.2393
FOURIER|2017|evolocumab|13780|92|median|2.2|CV death, MI or stroke|1013|7.4||coronary death, MI, stroke or coronary revascularization (CTTC)|1512|11.0||0.85|NEJM 2017;376:1713-22, abstract p.1713, Table 2 p.1718
REVEAL|2017|anacetrapib|15224|61|mean|4.1|coronary death, MI or presumed ischaemic stroke|1483|9.7||major coronary event or presumed ischaemic stroke|2214|14.5||0.91|NEJM 2017;377:1217-27, abstract p.1217, Figure 2 p.1224
ACCELERATE|2017|evacetrapib|6054|81.1|mean|2.17|CV death, MI or stroke|453|7.5||CV death, MI, stroke, unstable angina or coronary revascularization|776|12.8||1.01|NEJM 2017;376:1933-42, Table 1 p.1937, Table 2 p.1939
ODYSSEY OUTCOMES|2018|alirocumab|9462|92|mean|2.8|CHD death, MI, ischaemic stroke or unstable angina (primary)|1052|11.1||not reported||||0.85|NEJM 2018;379:2097-107, p.2102, Table 2 p.2103
REDUCE-IT|2019|icosapent ethyl|4090|76.0|median|4.9|CV death, non-fatal MI or non-fatal stroke||14.8||CV death, MI, stroke, coronary revascularization or unstable angina||22.0||0.75|NEJM 2019;380:11-22, abstract p.11, Table 1
CLEAR Outcomes|2023|bempedoic acid|6978|139.0|mean|3.38|CV death, non-fatal MI or non-fatal stroke|663|9.5||CV death, MI, stroke or coronary revascularization (primary)|927|13.3||0.87|NEJM 2023;388:1353-64, abstract p.1353
VESALIUS-CV|2026|evolocumab|6128|122|median|4.6|CHD death, MI or ischaemic stroke|443|8.0|5|3-point plus ischaemia-driven arterial revascularization|907|16.2|5|0.75|NEJM 2026;394:117-28, abstract p.117, Results p.120
BROADWAY|2025|obicetrapib|844|98.4|mean|1.0|not reported in the paper||||CHD death, MI, stroke or coronary revascularization (exploratory)|44|5.2|1|0.79|NEJM 2025;393:51-62, Table 1 p.55, Results p.59
"""), sep="|")  # control (placebo) arm values; observed. VESALIUS-CV's primary-endpoint HR is for 3-point MACE.


def rate_per_100py(n, pct, km_years, patients, fu):
    """Events per 100 patient-years: from a Kaplan-Meier percentage at km_years if given, else from counts."""
    if pd.notna(km_years):  # Kaplan-Meier percentage at a fixed time
        return -np.log(1 - pct / 100) / km_years * 100  # constant-rate conversion
    if pd.notna(pct):  # crude percentage over the median follow-up
        return pct / fu  # same as events / (patients x follow-up)
    return np.nan  # nothing reported


CVOT["mace3_rate"] = [rate_per_100py(r.mace3_n, r.mace3_pct, r.mace3_km_years, r.control_n, r.fu_years) for r in CVOT.itertuples()]  # 3-point rate
CVOT["mace4_rate"] = [rate_per_100py(r.mace4_n, r.mace4_pct, r.mace4_km_years, r.control_n, r.fu_years) for r in CVOT.itertuples()]  # 4-point rate
CVOT["mace3_share"] = CVOT.mace3_n / CVOT.mace4_n  # share of 4-point events that are 3-point events
TABLE6 = CVOT[["trial", "year", "drug", "control_n", "baseline_ldl_mgdl", "ldl_stat", "fu_years", "mace3_rate",
               "mace4_rate", "mace3_share", "primary_hr"]].copy()  # the table to show
TABLE6.columns = ["Trial", "Year", "Drug", "Control patients (n)", "Baseline LDL-C (mg/dL)", "LDL-C statistic",
                  "Median follow-up (years)", "Control 3-point rate (per 100 PY)", "Control 4-point rate (per 100 PY)",
                  "3-point share of 4-point events", "Primary HR"]  # headers with units
display(TABLE6.round(2))  # show the table
TABLE6.to_csv(OUT_DIR / "table_cvot_baseline_ldl_vs_placebo_rates.csv", index=False)  # save for the reader
check("fourier_mace3", float(CVOT.loc[CVOT.trial == "FOURIER", "mace3_rate"].iloc[0]), 3.36, 0.01)  # quoted below
check("cvot_patients", CVOT.control_n.sum(), 72000, 500)  # quoted in the Figure 1 legend (about 72,000)
check("vesalius_mace3", float(CVOT.loc[CVOT.trial == "VESALIUS-CV", "mace3_rate"].iloc[0]), 1.67, 0.01)  # quoted below
check("clear_mace3", float(CVOT.loc[CVOT.trial == "CLEAR Outcomes", "mace3_rate"].iloc[0]), 2.81, 0.01)  # quoted below
check("odyssey_rate", float(CVOT.loc[CVOT.trial == "ODYSSEY OUTCOMES", "mace3_rate"].iloc[0]), 4.0, 0.05)  # quoted below
check("broadway_rate", float(CVOT.loc[CVOT.trial == "BROADWAY", "mace4_rate"].iloc[0]), 5.3, 0.05)  # quoted below
check("share_min", CVOT.mace3_share.min(), 0.49, 0.005)  # quoted below
check("share_max", CVOT.mace3_share.max(), 0.72, 0.005)  # quoted below
r_ldl = CVOT.dropna(subset=["mace3_rate"])  # trials with a 3-point rate
CORR_LDL_RATE = float(np.corrcoef(r_ldl.baseline_ldl_mgdl, r_ldl.mace3_rate)[0, 1])  # correlation across trials
print(f"Correlation of baseline LDL-C with the control 3-point rate across {len(r_ldl)} trials: {CORR_LDL_RATE:.2f}")  # print
check("corr_ldl_rate", CORR_LDL_RATE, -0.26, 0.01)  # quoted below

# %% [markdown]
# The table lists, for nine recent lipid-lowering outcome trials, the control arm's baseline LDL-C and its event rates.
# Definitions differ: most 3-point composites count cardiovascular (CV) death and all strokes; PREVAIL's counts only
# CHD death and ischaemic stroke, as VESALIUS-CV and REVEAL do. Rates are per 100 patient-years (PY).

# %%
show_source("src_improveit_tab.png", "IMPROVE-IT. N Engl J Med 2015;372:2387-97, Table 2, page 2393. Peer-reviewed.")  # screenshot
show_source("src_improveit_baseline.png", "IMPROVE-IT. N Engl J Med 2015;372:2387-97, Table 1 (first row and LDL-C row), page 2390. Peer-reviewed.")  # screenshot
show_source("src_accelerate_baseline.png", "ACCELERATE. N Engl J Med 2017;376:1933-42, Table 1 (header and LDL-C row), page 1937. Peer-reviewed.")  # screenshot
show_source("src_odyssey_tab2.png", "ODYSSEY OUTCOMES. N Engl J Med 2018;379:2097-107, Table 2, page 2103. Peer-reviewed.")  # screenshot
show_source("src_reduceit_abstract.png", "Bhatt DL et al. Cardiovascular risk reduction with icosapent ethyl for "
            "hypertriglyceridemia (REDUCE-IT). N Engl J Med 2019;380:11-22, abstract (Results), page 11. Peer-reviewed. "
            "Median baseline LDL-C 76.0 mg/dL (placebo) is in Table 1.")  # screenshot
show_source("src_broadway_baseline.png", "BROADWAY. N Engl J Med 2025;393:51-62, Table 1 (header and lipid rows), page 55. Peer-reviewed.")  # screenshot
show_source("src_broadway_mace.png", "BROADWAY. N Engl J Med 2025;393:51-62, Results, page 59. Peer-reviewed.")  # screenshot

# %%
fig, ax = plt.subplots()  # one chart
LABEL_AT = {"IMPROVE-IT": (95.5, 6.2, "left"), "ACCELERATE": (79.5, 6.2, "right"), "FOURIER": (90.5, 5.0, "right"),
            "BROADWAY": (100.0, 5.6, "left"), "ODYSSEY OUTCOMES": (90.5, 3.96, "right"), "REVEAL": (63.0, 3.54, "left"),
            "REDUCE-IT": (78.0, 4.49, "left"), "CLEAR Outcomes": (141.0, 3.93, "left"), "VESALIUS-CV": (124.0, 3.53, "left")}  # label positions (x, y, alignment)
for r in CVOT.itertuples():  # one or two marks per trial
    if pd.notna(r.mace3_rate) and pd.notna(r.mace4_rate):  # both rates: join them
        ax.plot([r.baseline_ldl_mgdl] * 2, [r.mace3_rate, r.mace4_rate], color=PLUM, lw=0.6, alpha=0.6)  # thin joining line
    if pd.notna(r.mace3_rate):  # 3-point rate
        ax.plot(r.baseline_ldl_mgdl, r.mace3_rate, "o", color=PLUM, ms=6)  # filled plum = control 3-point rate
    if pd.notna(r.mace4_rate):  # 4-point rate
        ax.plot(r.baseline_ldl_mgdl, r.mace4_rate, "o", mfc="white", mec=PLUM, mew=1.3, ms=6)  # open plum = control 4-point rate
    lx, ly, ha = LABEL_AT[r.trial]  # label position
    ax.text(lx, ly, r.trial, fontsize=7.5, va="center", ha=ha, color=TEXT)  # direct label
ax.plot(103, LAMBDA1 * 100, "D", color=GOLD, ms=7)  # PREVAIL blinded year-1 MACE-4 rate, both arms pooled
ax.text(104.5, LAMBDA1 * 100 - 0.35, "PREVAIL year 1,\nblinded (both arms)", color=TEXT, fontsize=7.5)  # its label
ax.axvline(103, color=NOTE, ls="--", lw=0.8)  # PREVAIL baseline LDL-C
ax.text(103.5, 0.35, "PREVAIL baseline\n103 mg/dL", color=NOTE, fontsize=7.5)  # its label
ax.text(163, 0.35, "Filled dot: 3-point MACE\nOpen dot: 4-point MACE\n(one trial joined by a line)", color=NOTE, fontsize=7.5, ha="right")  # key
ax.set_xlim(55, 165)  # x range
ax.set_ylim(0, 6.6)  # y range
ax.set_xlabel("Baseline LDL-C in the trial (mg/dL; mean or median)")  # x axis
ax.set_ylabel("Control-arm event rate (per 100 patient-years)")  # y axis
show_plot("cvot_ldl_vs_rate",
          f"Across nine recent outcome trials, baseline LDL-C does not predict the control-arm event rate (correlation "
          f"{CORR_LDL_RATE:.2f} for 3-point rates). Filled plum dots: control-arm 3-point MACE rate; open plum dots: "
          "control-arm 4-point MACE rate (definitions differ by trial; see the table). The gold diamond is PREVAIL's "
          "blinded year-1 MACE-4 rate, both arms pooled (4.5 per 100 patient-years, read off a company chart). The "
          "dashed line is PREVAIL's blinded mean baseline LDL-C. Rates are computed from published counts or "
          "Kaplan-Meier percentages (approximate). n = 9 trials, 72,000 control patients in total.",
          "Trial papers listed in the table above; PREVAIL values from investor presentation 4 Nov 2026, slides 25-26.")  # save and caption

# %% [markdown]
# **What it shows (the table and Figure 1).** Control-arm 3-point rates range from 1.7 (VESALIUS-CV, patients without
# a prior MI or stroke) to 4.0 per 100 patient-years (ODYSSEY OUTCOMES, after an acute coronary syndrome; its composite
# includes unstable angina); FOURIER is 3.36 and
# CLEAR Outcomes 2.81 (computed from published counts). Across these trials, baseline LDL-C does not predict the event
# rate (correlation −0.26 across 8 trials). Population risk (recent heart attack, diabetes, prior events) matters more.
# The 3-point share of 4-point events runs from 0.49 (VESALIUS-CV) to 0.72 (CLEAR Outcomes); the model's 0.50-0.65
# reflects PREVAIL's narrower 3-point definition. PREVAIL's blinded year-1 MACE-4 rate, 4.5, sits below BROADWAY's
# placebo rate (5.3) and inside the range of 4-point rates of other trials.
#
# **Toy example: one blinded rate, two stories.** The pooled rate is the average of the two arms (1:1). If the pooled
# year-2 rate is 3.6, it could be placebo 3.6 and obicetrapib 3.6 (no effect), or placebo 4.5 and obicetrapib 2.7
# (HR 0.60). Both give (3.6 + 3.6) / 2 = (4.5 + 2.7) / 2 = 3.6. The blinded data cannot tell them apart.

# %%
print(f"Toy: (3.6 + 3.6)/2 = {(3.6 + 3.6) / 2:.1f}; (4.5 + 2.7)/2 = {(4.5 + 2.7) / 2:.1f}; HR = 2.7/4.5 = {2.7 / 4.5:.2f}")  # toy

# %% [markdown]
# **How the numbers here are made.** For a pooled rate R and a placebo rate P, the obicetrapib rate is 2R − P, so the
# hazard ratio implied by a pure drug-effect reading is (2R − P) / P. Figure 2 plots this for P equal to the year-1
# pooled rate (4.5) and for P = 4.0. The company did not give the year-2 pooled rate, only that it was "lower than
# expected".

# %%
fig, ax = plt.subplots()  # one chart
R = np.linspace(2.8, 4.6, 50)  # hypothetical pooled year-2 rates, per 100 patient-years
for P, style, label in [(4.5, "-", "Placebo stays at 4.5"), (4.0, "--", "Placebo falls to 4.0")]:  # two placebo rates
    hr_implied = (2 * R - P) / P  # hazard ratio needed if the whole drop were the drug
    ax.plot(R, hr_implied, style, color=TEAL, lw=1.5)  # line
    ax.text(R[0] - 0.02, hr_implied[0], label, color=TEAL, ha="right", va="center", fontsize=8)  # direct label
ax.axhline(0.79, color=NOTE, ls="--", lw=0.8)  # BROADWAY's exploratory HR
ax.text(4.62, 0.79, "BROADWAY HR 0.79", color=NOTE, va="center", fontsize=7.5)  # label
ax.axhline(0.90, color=NOTE, ls=":", lw=0.8)  # a typical model HR
ax.text(4.62, 0.90, "HR 0.90", color=NOTE, va="center", fontsize=7.5)  # label
ax.set_xlim(2.0, 5.2)  # x range with room for labels
ax.set_ylim(0.2, 1.1)  # y range
ax.set_xlabel("Pooled (blinded) year-2 MACE-4 rate (per 100 patient-years)")  # x axis
ax.set_ylabel("Hazard ratio if the drug explained the drop")  # y axis
show_plot("blinded_two_readings",
          "A drop in the blinded rate to 3.6 would need an HR near 0.60 if the drug alone explained it; a small fall in "
          "the placebo rate explains it just as well. Teal lines show the hazard ratio that a pure drug-effect reading "
          "needs for each pooled year-2 rate, if the placebo rate stays at 4.5 (solid) or falls to 4.0 (dashed) per 100 "
          "patient-years. Dashed and dotted grey lines mark BROADWAY's exploratory HR (0.79) and HR 0.90. "
          "Calculation, not data: the year-2 pooled rate is not public. Modelled.",
          "Calculation in Section 6; year-1 rate from investor presentation 4 Nov 2026, slide 26; 'lower than expected' "
          "from press release 7 May 2026.")  # save and caption

# %% [markdown]
# **A cross-check with the company's own table.** On Investor Day (slide 95) the company compared PREVAIL with five
# trials. Its placebo rates for FOURIER, 5.14 (4-point) and 3.36 (3-point) per 100 patient-years, are close to the
# 5.00 and 3.36 in the table above (company statement; different methods, so small gaps are expected). The slide also
# gives PREVAIL's median follow-up as 2.78 years at an unstated data cut, and 49% diabetes and 50% prior MI at baseline.

# %%
show_source("src_invday_slide95_cvot_rates.png", "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 95 (PREVAIL "
            "blinded rates against placebo rates of contemporary secondary-prevention trials). Company statement.")  # screenshot
check("fourier_mace4", float(CVOT.loc[CVOT.trial == "FOURIER", "mace4_rate"].iloc[0]), 5.00, 0.01)  # quoted above

# %% [markdown]
# **What it shows.** A pure drug-effect reading of a "lower than expected" year-2 rate soon needs a hazard ratio
# below BROADWAY's 0.79, which no LDL-lowering drug has shown in a large trial. A small fall in the placebo rate
# explains the same number. The blinded data cannot separate the two readings. In an event-driven trial, the reading
# does not matter much for power: a lower placebo rate only delays the analysis (Section 2). The model therefore takes
# the hazard ratio from Section 5, not from the blinded rate.
#
# **What would change this view.** Blinded rates by event type and by year, or an unblinded result.
#
# **What Section 6 showed.** In nine recent trials, baseline LDL-C does not predict the control-arm event rate;
# population risk does. PREVAIL's blinded year-1 rate (4.5) is ordinary. A lower year-2 pooled rate fits a lower
# placebo rate as well as a drug effect; the blinded data cannot tell which.

# %% [markdown]
# ### What step 10 passes on
#
# The values below go to `outputs/step10.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("mace3_share_range_trials", [CVOT.mace3_share.min(), CVOT.mace3_share.max()], "MACE-3 events / MACE-4 events", "observed", "Step 10 table"),
 ("corr_baseline_ldl_vs_rate", CORR_LDL_RATE, "correlation across trials", "observed", "Step 10 table")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 10 showed.** In nine recent trials baseline LDL-C does not predict the control-arm event rate; 49-72% of 4-point events are 3-point events. The blinded rate cannot separate a drug effect from a lower placebo rate.
