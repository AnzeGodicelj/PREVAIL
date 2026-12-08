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
# # PREVAIL step 15: The frozen forecast and how to score it
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** What exactly is forecast, frozen with its date, and how each readout will be scored.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("15", globals())  # run steps 01 to 14 silently, once per kernel
THIS_STEP = "15"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 15. The frozen forecast and how to score it
#
# **The question.** What exactly is forecast, frozen with its date, and how each readout will be scored.

# %% [markdown]
# ## Section 12. The frozen forecast and how to score it
#
# **The question.** What exactly do we forecast, and how will we score the forecast against the readouts?
#
# **Why it matters.** A forecast that can change after the readout cannot be tested. We freeze it here, with its date.
#
# **What we do.** We store the headline numbers, the distributions and a checklist written before the interim
# readout. The checklist uses the **Brier score**: (outcome − forecast chance)², where the outcome is 1 or 0. Lower is
# better; always saying 50% scores 0.25.
#
# **Toy example: a Brier score.** We say 12% for a stop. If the trial stops, the score is (1 − 0.12)² = 0.77. If it
# continues, (0 − 0.12)² = 0.01.

# %%
print(f"Toy: stop -> {(1 - 0.12) ** 2:.2f}; continue -> {(0 - 0.12) ** 2:.2f}")  # toy Brier scores
FROZEN = {"version": VERSION, "frozen_on": AS_OF, "n_worlds": N_WORLDS, "seed": SEED,
          "p_stop_interim": round(float(P_STOP), 4), "p_mace4_cross_interim": round(float(P_CROSS4), 4),
          "p_mace3_cross_interim": round(float(P_CROSS3), 4), "p_win_by_full_analysis": round(float(P_SUCCESS), 4),
          "p_win_at_final_if_continued": round(float(P_WIN_IF_CONT), 4),
          "true_hr4_interim_all_worlds_pct": dict(zip(["2.5", "10", "50", "90", "97.5"], np.round(HR_TABLE.iloc[0].values, 4).tolist())),
          "true_hr3_interim_all_worlds_pct": dict(zip(["2.5", "10", "50", "90", "97.5"], np.round(HR_TABLE.iloc[1].values, 4).tolist())),
          "true_hr4_final_all_worlds_pct": dict(zip(["2.5", "10", "50", "90", "97.5"], np.round(HR_TABLE.iloc[2].values, 4).tolist())),
          "true_hr3_final_all_worlds_pct": dict(zip(["2.5", "10", "50", "90", "97.5"], np.round(HR_TABLE.iloc[3].values, 4).tolist())),
          "observed_hr4_if_stopped_pct": dict(zip(["10", "50", "90"], np.round(wq(np.exp(-2 * W["z4i"][sel_s] / np.sqrt(W["d4i"][sel_s])), WT[sel_s], [10, 50, 90]), 4).tolist())),
          "observed_hr4_final_if_continued_pct": dict(zip(["10", "50", "90"], np.round(wq(np.exp(-2 * W["z4f"][cont] / np.sqrt(W["d4f"][cont])), WT[cont], [10, 50, 90]), 4).tolist())),
          "mace4_events_interim_pct": dict(zip(["2.5", "50", "97.5"], np.round(wq(W["d4i"], WT, [2.5, 50, 97.5])).tolist())),
          "mace4_events_final_pct": dict(zip(["2.5", "50", "97.5"], np.round(wq(W["d4f"], WT, [2.5, 50, 97.5])).tolist())),
          "p_drug_works_after_broadway": round(P_WORKS_POST, 4), "effective_worlds": round(ESS),
          "if_dal_outcomes_type_futility_rule": {"p_futility_stop": round(P_FUT, 4), "p_continue": round(P_CONT_FUT, 4),
                                                 "p_win_by_full_analysis": round(P_WIN_FUT, 4), "p_win_at_final_if_continued": round(P_WIN_IF_CONT_FUT, 4)},
          "settings": {k_: (v if not isinstance(v, (np.floating, float)) else round(float(v), 4)) for k_, v in BASE.items()}}  # the frozen forecast
(OUT_DIR / "results_main.json").write_text(json.dumps(FROZEN, indent=2), encoding="utf-8")  # save for the appendix and preview
pd.DataFrame([{k_: v for k_, v in FROZEN.items() if not isinstance(v, dict)}]).to_csv(OUT_DIR / f"frozen_forecast_{VERSION}.csv", index=False)  # flat copy
OBS_STOP_10, OBS_STOP_90 = FROZEN["observed_hr4_if_stopped_pct"]["10"], FROZEN["observed_hr4_if_stopped_pct"]["90"]  # range for the checklist
OBS_FIN_10, OBS_FIN_90 = FROZEN["observed_hr4_final_if_continued_pct"]["10"], FROZEN["observed_hr4_final_if_continued_pct"]["90"]  # range
print(json.dumps({k_: v for k_, v in FROZEN.items() if k_ != "settings"}, indent=1))  # print the frozen forecast
check("obs_stop_10", OBS_STOP_10, 0.790, 0.001)  # quoted below
V01_SET = {"mace3": "components", "ctt_table": "v01", "k_mean": CAL_V01["mean"], "k_sd": CAL_V01["sd"], "worth": "uniform"}  # v01's settings
V01_STEPS = [("v01 (frozen earlier on 8 Dec 2026)", V01_SET),
             ("+ MACE-3 from six outcome trials (5.6)", {k_: v for k_, v in V01_SET.items() if k_ != "mace3"}),
             ("+ CTT values for each year, k recalibrated (5.2, 5.3)", {"worth": "uniform"}),
             ("+ lipid worth centred on apoB (5.1) = v02", {})]  # one change at a time, in the order of the opening note
v01_rows = []  # results
for label, change in V01_STEPS:  # each step
    res = forecast({**BASE, **change})  # same draws
    keep = ~res["stop"]  # worlds that continue
    v01_rows.append({"step": label, "stop at interim (%)": 100 * wmean(res["stop"], res["wt"]),
                     "MACE-3 crosses at interim (%)": 100 * wmean(res["cross3"], res["wt"]),
                     "win by full analysis (%)": 100 * wmean(res["success"], res["wt"]),
                     "win at final if continued (%)": 100 * wmean(res["win_final"][keep], res["wt"][keep])})  # row
V01_BRIDGE = pd.DataFrame(v01_rows)  # the bridge from v01 to v02
display(V01_BRIDGE.round(1))  # show it
vb = V01_BRIDGE.iloc[:, 1:].values  # the numbers only
check("v01_stop", vb[0, 0], 10.5, 0.1)  # v01's published stop chance is reproduced
check("v01_cross3", vb[0, 1], 15.4, 0.1)  # quoted below
check("v01_win", vb[0, 2], 42.6, 0.1)  # v01's published win chance is reproduced
check("v01_win_cont", vb[0, 3], 35.8, 0.1)  # quoted below
check("step1_stop", vb[1, 0], 13.6, 0.1)  # quoted in the opening note
check("step1_win", vb[1, 2], 42.6, 0.1)  # quoted in the opening note
check("step1_cross3", vb[1, 1], 24.1, 0.1)  # quoted below
check("step2_stop", vb[2, 0], 14.8, 0.1)  # quoted in the opening note
check("step2_win", vb[2, 2], 45.2, 0.1)  # quoted in the opening note
check("step3_is_main", vb[3, 0], 100 * P_STOP, 1e-9)  # the last step is the main forecast
check("obs_stop_90", OBS_STOP_90, 0.857, 0.001)  # quoted below
check("obs_fin_10", OBS_FIN_10, 0.870, 0.001)  # quoted below
check("obs_fin_50", FROZEN["observed_hr4_final_if_continued_pct"]["50"], 0.930, 0.001)  # quoted below
check("obs_fin_90", OBS_FIN_90, 1.006, 0.001)  # quoted below
check("ev_int_lo", FROZEN["mace4_events_interim_pct"]["2.5"], 1087, 1)  # quoted below
check("ev_int_hi", FROZEN["mace4_events_interim_pct"]["97.5"], 1337, 1)  # quoted below
check("ev_fin_lo", FROZEN["mace4_events_final_pct"]["2.5"], 1381, 1)  # quoted below
check("ev_fin_med", FROZEN["mace4_events_final_pct"]["50"], 1544, 1)  # quoted below
check("ev_fin_hi", FROZEN["mace4_events_final_pct"]["97.5"], 1711, 1)  # quoted below

# %% [markdown]
# **The frozen forecast (8 December 2026, version v02).** All values are modelled.
#
# | Quantity | Forecast | Range |
# |---|---|---|
# | Chance of a stop for efficacy at the interim | **12%** (11.9%) | 5% to 36% across Section 11's single changes; Monte Carlo ±0.2 points |
# | Chance MACE-4 crosses at the interim (alone) | 16% (16.0%) | |
# | Chance MACE-3 crosses at the interim (alone) | 22% (21.7%) | |
# | Chance of a MACE-4 win by the full analysis | **39%** (39.3%) | 28% to 74% across Section 11's single changes |
# | Chance of a final win if the trial continues | 31% (31.1%) | 24% to 59% across k = 0.5 to k = 1 |
# | True MACE-4 HR at the interim, drug works | median 0.920 | 80% range 0.879-0.955 |
# | True MACE-3 HR at the interim, drug works | median 0.904 | 80% range 0.851-0.947 |
# | Observed MACE-4 HR if the trial stops | median 0.833 | 80% range 0.790-0.857 |
# | Observed MACE-4 HR at the final if it continues | median 0.930 | 80% range 0.870-1.006 |
# | If the DSMB has a dal-OUTCOMES-type futility rule: futility stop at the interim | 38% (37.7%) | not part of the main forecast; appendix A7b shows other rules |
# | If the DSMB has that rule: final win after a continue | 53% (53.5%) | |
# | MACE-4 events at the interim | median 1,210 | 95% range 1,087-1,337 |
# | MACE-4 events at the final | median 1,544 | 95% range 1,381-1,711 |
#
# **Compared with version v01 (frozen earlier on 8 December 2026).** The table above runs v01's settings in this code
# and adds the three model changes one at a time, with the same draws. It reproduces v01 (10.5% stop, 42.6% win). The
# six-trial MACE-3 ratio raises the stop chance to 13.6%, because MACE-3 crosses more often (24.1% against 15.4%). The
# CTT values for each year, with k recalibrated, add about 1 point (14.8%). Centring the lipid worth on apoB takes
# 3 points off (11.9%). The chance of a MACE-4 win by the full analysis moves from 42.6% to 39.3%, and the chance of a
# final win if the trial continues from 35.8% to 31.1%.
#
# **Compared with the company's own lipid math.** Management says the lipid changes seen in BROADWAY predict an 18% to
# 22% risk reduction in PREVAIL (HR 0.78 to 0.82), whether one uses LDL-C, non-HDL-C or apoB (fireside chat after the
# AHA 2026 meeting; company statement). The code below runs this model with the company's implicit choices: the full
# statin-based benefit per mmol/L (k = 1), LDL-C at face value and no year-1 lag.

# %%
CO_SET = {"k_mean": 1.0, "k_sd": 0.0, "worth_mean": 1.0, "worth_sd": 0.0, "lag": False}  # the company's implicit choices
co = forecast({**BASE, **CO_SET})  # same draws
CO_HR4 = float(np.exp(wq(co["lhr4_int"][co["works"]], co["wt"][co["works"]], [50])[0]))  # median true MACE-4 HR at the interim, drug works
CO_STOP, CO_WIN = 100 * wmean(co["stop"], co["wt"]), 100 * wmean(co["success"], co["wt"])  # stop and win chances
print(f"Company-style choices: median true MACE-4 HR {CO_HR4:.3f}; stop {CO_STOP:.1f}%; win by the full analysis {CO_WIN:.1f}%")  # print
check("co_hr4", CO_HR4, 0.801, 0.001)  # quoted below
check("co_stop", CO_STOP, 79.2, 0.1)  # quoted below
check("co_win", CO_WIN, 94.0, 0.1)  # quoted below

# %% [markdown]
# **What it shows.** With these three choices, the model's median true MACE-4 HR at the interim is 0.801, inside the
# company's range, and the chances become 79.2% for a stop and 94.0% for a win by the full analysis (modelled). So the
# model reproduces the company's math. The gap to the main forecast (11.9% and 39.3%) comes from the three choices,
# which the main forecast measures instead: newer add-on drugs delivered 59% of the CTT benefit (Section 5.3), the
# benefit follows apoB (5.1), and the CTT benefit builds up over the first year (5.2).
#
# **Compared with the forecast of 3 December 2026.** The earlier work gave stop chances of 67% and 18% and win chances
# of 87% and 52% in two cases. This version gives one forecast: 12% and 39%. The appendix (Section A10) runs both earlier
# cases through this model and reproduces them within about 2 points. It shows that three assumptions explain the gap:
# the full statin-based benefit per mmol/L (instead of the 59% that newer add-on drugs delivered), LDL-C lowering of
# 36.5% held for the whole trial (instead of BROADWAY's measured fade to 24%), and, for the second case, LDL-C at face
# value without an apoB discount.
#
# **How to score at the interim readout (written before the readout).**
#
# 1. Record the outcome: stop for efficacy (1) or continue (0). Brier score = (outcome − 0.119)².
# 2. If stopped: record the observed MACE-4 and MACE-3 HRs. Score whether the MACE-4 HR falls in the frozen 80% range
#    for a stop (0.790-0.857). Record the event counts against 1,087-1,337.
# 3. If stopped: note that the observed HR likely overstates the truth by about 0.06 (Section 10).
# 4. If continued: no HR is disclosed. Update the chance of a final win to the frozen 31% (53% if the company later
#    confirms a futility rule like dal-OUTCOMES'). Do not change the frozen file.
# 5. If the trial stops for futility: score it against the conditional 37.7% of Section 10 and record that the main
#    forecast left futility out. A stop for harm is not modelled; record it as a model failure.
# 6. Score v01 (0.105) and the two cases of 3 December (appendix A10) the same way, for the record.
#
# **How to score at the full-analysis readout (written before the readout).**
#
# 1. Record the MACE-4 result: win (p below the final bar) or not. Brier score against 0.311 (the chance given a
#    continue).
# 2. Score the observed MACE-4 HR against the frozen 80% range for the final if the trial continued (0.870-1.006).
# 3. Score the observed MACE-3 HR and the event counts in the same way.
# 4. Compare the observed HR with the true-HR forecast and note the lipid data (LDL-C and apoB over time), which test
#    Section 5 directly.
#
# **Assumptions table.**
#
# | Assumption | Value | What it changes | Source |
# |---|---|---|---|
# | Year-1 pooled MACE-4 rate | 4.5 per 100 PY | event timing | investor presentation 4 Nov 2026, slide 26 (read off a chart) |
# | Later MACE-4 rate | 3.0-4.2 per 100 PY | event counts and timing | modelling choice ("lower than expected", press release 7 May 2026) |
# | Other exits | 2% a year | event counts | modelling choice |
# | Enrolment | even, March 2022 to April 2024 | follow-up mix of events | modelling choice; dates from press release 7 May 2026 |
# | Interim date | 1 Nov to 31 Dec 2026 | event counts | company statement (4Q 2026) |
# | Final/interim events | 1.25-1.30 | final power | company statement (transcript 30 Nov 2026) |
# | Year-1 LDL-C fall | 31.5% | year-1 effect | BROADWAY Table 2 (observed); day-30 value used from day 0 (modelling choice) |
# | LDL-C fall after year 1 | 24.0-30.2%, losing 0-4% a year | later effect | modelling choice from BROADWAY days 270-365 |
# | Lipid worth | 0.78 ± 0.15, cut at 1.0 | effect size | apoB/LDL-C ratios from BROADWAY and VESALIUS-CV; per-apoB benefit ratio from Ference 2017 (observed); the formula is a modelling choice |
# | CTT rate ratios by year | Section 5.2 table | effect size and lag | CTT 2010 web appendix, Webfigure 1 (observed) |
# | Delivery factor k | 0.59 ± 0.20 | effect size | computed from five add-on trials with the same CTT table; spread is a modelling choice |
# | BROADWAY MACE-4 result | HR 0.79, log standard error 0.19 | weights of the worlds | BROADWAY NEJM 2025, p.59 (observed, exploratory) |
# | Chance of no benefit | 10% | effect size | modelling choice |
# | MACE-3 share of MACE-4 | 0.50-0.65 | MACE-3 power, correlation | modelling choice from Section 6 table |
# | MACE-3 log ratio to MACE-4 | 1.23 ± 0.16 | MACE-3 effect | six outcome trials, Section 5.6 (observed HRs; spread a modelling choice) |
# | Stroke share of the hard events | 0.32 | MACE-4 effect | REVEAL Figure 2 (observed) |
# | MACE-4 interim bar | p < 0.01 two-sided | stop chance | company statement (p < 0.01); sidedness a modelling choice |
# | MACE-3 interim bar | O'Brien-Fleming-type at t | stop chance | modelling choice; the company says it is lower than MACE-4's (transcript 9 Jun 2026) |
# | Final bar | keeps 2.5% one-sided overall | win chance | modelling choice |
#
# **Honesty about limits.** The data cannot tell us: the real event target; the MACE-3 threshold; whether apoB or
# LDL-C measures obicetrapib's benefit; whether the year-2 drop in the blinded rate is the drug; whether the DSMB will
# use its discretion. The main model leaves out a futility stop (appendix A7 tries a dal-OUTCOMES-type rule), a DSMB
# that continues despite crossing (also A7), and any Lp(a) benefit.
#
# **What would change this view.** Any disclosed boundary detail; the PREVAIL design paper or analysis plan; apoB and
# LDL-C data beyond one year; an outcome result for another CETP inhibitor; a numeric blinded rate by year and event type.
#
# **What Section 12 showed.** The frozen forecast (v02) is a 12% chance of a stop at the interim and a 39% chance of a
# MACE-4 win by the full analysis (31% if the trial continues). v01 and the two cases of 3 December stay on record. The checklists above say how to score it at each readout.

# %% [markdown]
# ## Section 13. Sources
#
# **Primary sources used (with status).**
#
# | Source | Status | Used for | Link |
# |---|---|---|---|
# | ClinicalTrials.gov NCT05202509 | registry entry (status UNKNOWN; last-verified date not retrieved) | design, enrolment | https://clinicaltrials.gov/study/NCT05202509 |
# | NewAmsterdam press release, 7 May 2026 (Q1 results) | company statement | enrolment dates, year-2 rate "lower than expected", timing | https://finviz.com/news/351832/newamsterdam-pharma-provides-corporate-update-and-reports-first-quarter-financial-results |
# | NewAmsterdam press release, 4 Nov 2026 (Q3 results) | company statement | interim trigger in 4Q 2026, EU approval | https://finviz.com/news/415306/newamsterdam-pharma-provides-corporate-update-and-reports-third-quarter-financial-results |
# | NewAmsterdam investor presentation, 4 Nov 2026, slides 15, 21, 25, 26 | company statement; slide 26 read off a chart | baseline lipids, blinded rate, CETP trials | https://ir.newamsterdampharma.com/ (project file e391b584) |
# | NewAmsterdam Investor Day, 5 Aug 2026, slides 87, 88, 89, 95 | company statement | endpoint change, event numbers, follow-up, BROADWAY landmark split, comparator rates | https://ir.newamsterdampharma.com/ |
# | Transcript, Evercore ISI HealthCONx, 30 Nov 2026 | company statement | p < 0.01, 25-30% more events, follow-up | https://www.investing.com/news/transcripts/newamsterdam-pharma-at-healthconx-interim-data-could-speed-launch-93CH-5056720 |
# | PREVAIL update call, 7 May 2026 (FactSet CallStreet transcript, filed as "Q1 2026 Earnings Call") | company statement | interim plan, DSMB discretion, only "continue" disclosed, power for 15% | supplied file |
# | Goldman Sachs Global Healthcare Conference, 9 Jun 2026 (FactSet CallStreet transcript) | company statement | MACE-3 must also hit, with a lower bar; about 20% more events; original 20% design | supplied file |
# | Fireside chat after the AHA 2026 meeting (AlphaSense transcript, undated) | company statement | only "continue" disclosed; the company's lipid math (18-22%); non-HDL-C view | supplied file |
# | NewAmsterdam Form 10-Q for the quarter ended 30 Sep 2026 | company filing | DSMB criteria for efficacy or futility; completion end 2027; MACE wording | https://www.sec.gov/ (SEC accession 0001193125-26-446228) |
# | Nicholls SJ et al. BROADWAY. NEJM 2025;393:51-62 | peer-reviewed | lipid path, baseline, exploratory MACE | https://doi.org/10.1056/NEJMoa2415820 |
# | Nicholls SJ et al. Pooled MACE analysis. JACC 2025;86:1046-56 | peer-reviewed | context | https://doi.org/10.1016/j.jacc.2025.07.056 |
# | CTT Collaboration. Lancet 2010;376:1670-81, and its web appendix (Webfigure 1) | peer-reviewed | benefit per mmol/L by event type and year | https://doi.org/10.1016/S0140-6736(10)61350-5 |
# | Ference BA et al. JAMA 2017;318:947-56, and its supplement | peer-reviewed | lipid worth (apoB against LDL-C) | https://doi.org/10.1001/jama.2017.11467 |
# | HPS3/TIMI55-REVEAL. NEJM 2017;377:1217-27 | peer-reviewed | CETP check, event table | https://doi.org/10.1056/NEJMoa1706444 |
# | Lincoff AM et al. ACCELERATE. NEJM 2017;376:1933-42 | peer-reviewed | CETP check, event table | https://doi.org/10.1056/NEJMoa1609581 |
# | Barter PJ et al. ILLUMINATE. NEJM 2007;357:2109-22, and its supplement | peer-reviewed | CETP check (off-target harm) | https://doi.org/10.1056/NEJMoa0706628 |
# | Schwartz GG et al. dal-OUTCOMES. NEJM 2012;367:2089-99, and its supplementary appendix | peer-reviewed | CETP check (no lipid change); DSMB futility rule (appendix A7) | https://doi.org/10.1056/NEJMoa1206797 |
# | Sabatine MS et al. FOURIER. NEJM 2017;376:1713-22 | peer-reviewed | calibration, endpoint change, event table | https://doi.org/10.1056/NEJMoa1615664 |
# | Schwartz GG et al. ODYSSEY OUTCOMES. NEJM 2018;379:2097-107 | peer-reviewed | calibration, event table | https://doi.org/10.1056/NEJMoa1801174 |
# | Cannon CP et al. IMPROVE-IT. NEJM 2015;372:2387-97 | peer-reviewed | calibration, event table | https://doi.org/10.1056/NEJMoa1410489 |
# | Nissen SE et al. CLEAR Outcomes. NEJM 2023;388:1353-64 | peer-reviewed | calibration, event table | https://doi.org/10.1056/NEJMoa2215024 |
# | Bhatt DL et al. REDUCE-IT. NEJM 2019;380:11-22 | peer-reviewed | event table | https://doi.org/10.1056/NEJMoa1812792 |
# | Bohula EA et al. VESALIUS-CV. NEJM 2026;394:117-28 | peer-reviewed | calibration, apoB ratio, event table | https://doi.org/10.1056/NEJMoa2514428 |
# | Nicholls SJ et al. BROADWAY/BROOKLYN design. Am Heart J 2024;274:32-45 | peer-reviewed (not in hand) | - | https://doi.org/10.1016/j.ahj.2024.05.002 |
# | EMA, Ubeslo (obicetrapib) | regulator | EU approval context | https://www.ema.europa.eu/en/medicines/human/EPAR/ubeslo |
#
# All DOIs above were checked: the NEJM, Lancet and JACC DOIs appear in the PDFs in hand; the Am Heart J and JACC DOIs
# were resolved on Crossref on 8 December 2026.
#
# **Missing sources (please supply).** The report uses a weaker source, or none, for these:
#
# 1. A PDF print of the ClinicalTrials.gov record (with its last-verified date) and of the EU CTR/EudraCT 2021-005092-39 record.
# 2. Optional, for the event table: SPIRE-1/2, ORION-4 results when published.
#
# Supplied on 8 December 2026 and now used: the CTT 2010 web appendix, the Investor Day deck as a PDF, Ference et al.
# 2017 with its supplement, ILLUMINATE and dal-OUTCOMES with their supplements, the transcripts of 7 May 2026, 9 June 2026 and the post-AHA fireside chat, and the Q3 2026
# 10-Q. There was no Q3 2026 call; the Q3 update was the press release of 4 November 2026 and the 10-Q.

# %%
print(f"Main report {VERSION} finished. Figures: {FIG_NO}. Results saved to {OUT_DIR / 'results_main.json'}.")  # end of run

# %% [markdown]
# ### What step 15 passes on
#
# The values below go to `outputs/step15.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("frozen_p_stop_interim", FROZEN["p_stop_interim"], "probability", "modelled, frozen 8 Dec 2026", "outputs/results_main.json"),
 ("frozen_p_win_by_full_analysis", FROZEN["p_win_by_full_analysis"], "probability", "modelled, frozen 8 Dec 2026", "outputs/results_main.json")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 15 showed.** The frozen forecast is a 12% chance of a stop at the interim and a 39% chance of a MACE-4 win by the full analysis (31% if the trial continues).
