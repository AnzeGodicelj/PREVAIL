# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PREVAIL: the broker scenario of 3 December 2026, assumption by assumption
#
# **Scenario report, version v03.** Written on 8 December 2026. No PREVAIL outcome data are public on this date.
#
# On 3 December 2026 an earlier analysis gave two cases. The first, here called **case A** or the broker scenario,
# took its LDL-C lowering from a broker note of 18 May 2026 and assumed that each mmol/L of LDL-C lowering buys the
# full benefit seen in statin trials. It gave a 67% chance of a stop for efficacy at the interim and an 87% chance of a
# MACE-4 win by the end. The main forecast (v02) gives 11.9% and 39.3%.
#
# This report takes case A seriously. It lists every number in it, says where each number comes from, makes the best
# case for it, gives the counter-evidence, and measures what each number is worth. It is a named scenario, not the
# forecast.
#
# **How to read this report.** Each number states its unit and its status: *observed* (measured in a trial),
# *company statement*, *secondary* (a broker note, cited only by its date), *meeting notes* (the user's notes of a
# management meeting), *assumed* (a modelling choice) or *modelled* (an output).

# %% [markdown]
# ## Section S0. Settings and the main model
#
# **The question.** How does this report get the same data and random draws as the main report?
#
# **Why it matters.** The scenario must differ from the main forecast only in its assumptions.
#
# **What we do.** We run the 16 step notebooks inside this notebook and hide their output, as the appendix does. Charts go to
# `figures_scenario/`.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read saved results
from IPython.utils.capture import capture_output  # hide the main report's output

with capture_output():  # hide everything the steps print or draw
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings and tools
    run_earlier_steps("99", globals())  # run steps 01 to 15, in order
CHECK_MODE = "assert"  # check mode for this report ("record" only prints values)
FIG_DIR = Path("figures_scenario")  # this report's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # restart figure numbers
MAIN_SAVED = json.loads((OUT_DIR / "results_main.json").read_text(encoding="utf-8"))  # the frozen main results
check("same_stop", P_STOP, MAIN_SAVED["p_stop_interim"], 1e-4)  # same stop chance as the main report
print(f"Main model loaded: stop {P_STOP:.1%}, win by full analysis {P_SUCCESS:.1%}")  # confirm

# %% [markdown]
# ## Section S1. The broker scenario in one table
#
# **The question.** Which numbers make up case A, and where does each come from?
#
# **Why it matters.** A scenario is only as good as its inputs. Each input should be traceable and labelled.
#
# **What we do.** We type in every numerical assumption of case A, with the value the main forecast (v02) uses instead,
# the source as recorded on 3 December 2026 (or a primary source, where one now exists) and its status. Broker material
# is cited only as "a broker note of [date]". "3 Dec model" means the patient-level model behind the 3 December work.
#
# **Toy example: why labels matter.** Two inputs can both read "36.5%". One measured in a trial and one taken from a
# summary are not equally strong. The status column says which is which.

# %%
SCEN_A = pd.read_csv(io.StringIO("""no|assumption|case_a|v02|source_case_a|status_case_a
1|LDL-C lowering, placebo-adjusted|36.5% for the whole trial|31.5% in year 1, then 24.0-30.2% losing 0-4% a year|a broker note of 18 May 2026 (pooled obicetrapib trials); company: 35-40% (investor presentation 4 Nov 2026, slide 3)|secondary; company statement
2|Benefit per mmol/L relative to statin trials (k)|1.00 +/- 0.25|0.59 +/- 0.20|3 Dec working assumption for the broker case; spread from the 3 Dec model|assumed
3|Lipid worth of each point of LDL-C lowering|1.00 (LDL-C at face value)|0.78 +/- 0.15 (apoB-centred)|3 Dec working assumption|assumed
4|Benefit in the first 6 months|none|CTT year 0-1 values from day 0|broker notes of 18 May and 13 Sep 2026 (curves separate at about day 200); company: Investor Day slide 89|secondary; company statement
5|Benefit per mmol/L by event type and year|five event types, years 1, 2, 3 on|CTT web appendix values for years 0-1 ... 5+|a broker note of 8 Sep 2026 reproducing CTT 2010 (years 1 and 2); 3 Dec model (split into five types; year 3 on)|secondary; assumed
6|Event mix and timing|3 Dec model shares by half-year and type|v02 accrual model by follow-up year|3 Dec model|assumed
7|MACE-3 effect against MACE-4|MACE-3 HR 0.01-0.07 below MACE-4's|log ratio 1.23 +/- 0.16 (six trials)|working rule of 2 Dec 2026; a broker note of 8 Sep 2026|secondary; assumed
8|MACE-4 events at the interim|1,200|median 1,210 (1,087-1,337)|moderator's arithmetic at the conference of 30 Nov 2026; company: more than 950|company statement (lower bound)
9|MACE-4 events at the final|1,530|1.25-1.30 times the interim|company: 25-30% more events (transcript 30 Nov 2026)|company statement
10|MACE-3 events at the interim|640 (53% of MACE-4)|50-65% of MACE-4|3 Dec model; BROADWAY: 63 hard of 114 MACE-4 events (55%)|assumed; observed check
11|MACE-4 interim bar|p < 0.01 two-sided|p < 0.01 two-sided|company (transcript 30 Nov 2026)|company statement
12|MACE-3 interim bar|p < 0.025 two-sided|O'Brien-Fleming-type at t (about p < 0.027)|user's notes of a management meeting (2 Dec 2026); CEO: lower than MACE-4's (9 Jun 2026)|meeting notes; company statement
13|Correlation of the two tests|0.71|square root of D3/D4 (about 0.77)|3 Dec model (simulated patients); appendix A4 also gives 0.71|modelled
14|Final MACE-4 bar|z 1.97 (keeps 2.5% one-sided overall)|same rule|calculated|modelled
15|Chance the drug does nothing|10%|10%|ACCELERATE (LDL-C fell, no benefit)|assumed
16|BROADWAY's MACE result as evidence|not used|used as a weight|3 Dec model did not use it|assumed
17|Baseline LDL-C|103 mg/dL|103 mg/dL|company (investor presentation 4 Nov 2026, slide 25)|company statement
"""), sep="|")  # every numerical assumption of case A (3 Dec 2026), with the v02 value and the source
display(SCEN_A[["no", "assumption", "case_a", "v02", "status_case_a"]])  # show the short table
check("n_assumptions", len(SCEN_A), 17, 0)  # quoted below

# %% [markdown]
# **What it shows.** Case A rests on 17 numbers. Six are the same as in the main forecast or nearly so (rows 8-11,
# 14, 15, 17). The differences that matter are the LDL-C path (row 1), the benefit per mmol/L (row 2), the lipid worth
# (row 3) and the way the effect is built over time (rows 4-6). Two inputs are secondary: the 36.5% and the by-year
# table both came from broker notes. The CTT 2010 web appendix is now in hand, so row 5 can be checked against it.
#
# **What Section S1 showed.** Case A has 17 numerical assumptions. Most of the difference from the main forecast
# comes from four of them: LDL-C lowering, benefit per mmol/L, lipid worth and the timing of the effect.

# %% [markdown]
# ## Section S2. Running the broker scenario
#
# **The question.** Does this model reproduce the 3 December numbers for case A?
#
# **Why it matters.** If the model reproduces the published numbers, any gap to the main forecast comes from the
# assumptions, not from the code.
#
# **What we do.** We copy the scenario engine of appendix Section A10 unchanged. It builds the MACE-4 hazard ratio
# half-year by half-year: LDL-C lowering (mmol/L) × the mixed CTT rate ratio per mmol/L for that period, with no
# benefit in the first 6 months, then weights the half-years by their share of events. It uses the main report's
# random draws, so the noise is the same.
#
# **Toy example: one half-year of case A.** In year 2, case A lowers LDL-C by 36.5% of 103 mg/dL = 37.6 mg/dL =
# 0.97 mmol/L. If the year-2 rate ratio is 0.77 per mmol/L and k = 1, events in that half-year fall by a factor
# 0.77^0.97 = 0.78, a 22% cut.

# %%
toy_mmol = 0.365 * 103 / MGDL_PER_MMOL  # toy: case A LDL-C lowering, mmol/L
print(f"Toy: {toy_mmol:.2f} mmol/L; year-2 rate ratio 0.77^{toy_mmol:.2f} = {0.77 ** toy_mmol:.2f}")  # toy result
check("toy_mmol", toy_mmol, 0.97, 0.005)  # quoted above
check("toy_rr", 0.77 ** toy_mmol, 0.78, 0.005)  # quoted above

# %%
DEC3_TIME = pd.read_csv(io.StringIO("""half_year,period,ldl_case_a,ldl_case_b,share_interim,share_final
1,year 1,36.5,30.9,0.1802,0.1413
2,year 1,36.5,29.2,0.1658,0.1300
3,year 2,36.5,24.0,0.1227,0.0962
4,year 2,36.5,24.0,0.1192,0.0935
5,year 3 on,36.5,24.0,0.1136,0.0891
6,year 3 on,36.5,24.0,0.1103,0.0866
7,year 3 on,36.5,24.0,0.0902,0.0842
8,year 3 on,36.5,24.0,0.0558,0.0819
9,year 3 on,36.5,24.0,0.0295,0.0781
10,year 3 on,36.5,24.0,0.0114,0.0592
11,year 3 on,36.5,24.0,0.0013,0.0354
12,year 3 on,36.5,24.0,0.0000,0.0178
13,year 3 on,36.5,24.0,0.0000,0.0060
14,year 3 on,36.5,24.0,0.0000,0.0007
"""))  # 3 Dec 2026 inputs: LDL-C fall by half-year (case A: broker note of 18 May 2026; case B: from BROADWAY Table 2) and event timing (3 Dec model)
DEC3_CTT = pd.read_csv(io.StringIO("""event_type,share_year1,share_later,rr_year1,rr_year2,rr_year3on
CHD death,0.102,0.128,0.868,0.818,0.758
non-fatal MI,0.251,0.268,0.826,0.761,0.686
ischaemic stroke,0.111,0.140,0.960,0.770,0.830
urgent coronary revascularization,0.317,0.299,0.847,0.688,0.617
other coronary revascularization,0.219,0.165,0.932,0.854,0.815
"""))  # 3 Dec 2026 inputs: event mix (3 Dec model) and rate ratio per mmol/L by year (broker note of 8 Sep 2026 reproducing CTT 2010; secondary)
display(DEC3_CTT)  # show the event-type table
u_rule = np.random.default_rng(SEED + 9).random(N_WORLDS)  # draw for the MACE-3 working rule


def bridge_run(o):
    """Stop and win chances (percent) and the median MACE-4 HR for one set of bridge options `o`."""
    d, n = DRAWS, N_WORLDS  # the main model's draws
    lam2 = LAM2_LO + (LAM2_HI - LAM2_LO) * d["lam2"]  # later event rate
    j = np.clip(np.rint((lam2 - LAM2_GRID[0]) / LAM2_STEP).astype(int), 0, len(LAM2_GRID) - 1)  # grid row
    i_int = np.rint(I_WIN0 + d["date"] * (I_WIN1 - I_WIN0)).astype(int)  # interim day
    d4i = COUNT_GRID[j, i_int]  # interim events
    target = d4i * (1.25 + 0.05 * d["ratio"])  # final events
    i_fin = np.empty(n, dtype=int)  # final day
    for jj in np.unique(j):  # one later rate at a time
        sel = j == jj  # worlds with this rate
        i_fin[sel] = np.searchsorted(COUNT_GRID[jj], target[sel])  # day the target is reached
    d4f = COUNT_GRID[j, i_fin]  # final events
    y_int, y_fin = YEAR_GRID[j, i_int], YEAR_GRID[j, i_fin]  # events by follow-up year
    w_int = y_int / y_int.sum(1, keepdims=True)  # interim weights
    w_inc = (y_fin - y_int) / (y_fin - y_int).sum(1, keepdims=True)  # weights of the added events
    s3 = S3_LO + (S3_HI - S3_LO) * d["s3"]  # MACE-3 share
    if o.get("dec3_counts"):  # 3 Dec event counts
        d4i, d4f, s3 = np.full(n, 1200.0), np.full(n, 1530.0), np.full(n, 640 / 1200)  # fixed counts
    k = np.clip(o["k_mean"] + o["k_sd"] * d["k"], 0, None)  # benefit per unit, relative to CTT
    worth = np.clip(o["worth_mean"] + o["worth_sd"] * stats.norm.ppf(d["m"]), 0.0, 1.0)  # lipid worth, as in the main model
    works = d["null"] >= 0.10  # 10% no-benefit worlds, as in both models
    if o["engine"] == "v02":  # this model's effect calculation
        l_late = o["late_lo"] + (o["late_hi"] - o["late_lo"]) * d["l_late"]  # later LDL-C fall
        att = o["att_hi"] * d["att"]  # yearly loss
        pct = np.column_stack([np.full(n, o["year1"])] + [l_late * (1 - att) ** (y - 1) for y in range(1, 6)])  # fall by year
        dm = BASE_LDL_MMOL * pct / 100 * worth[:, None]  # effective lowering, mmol/L
        beta = {kind: ctt_beta(kind) for kind in ("mce", "rev", "stroke")}  # log RR per mmol/L by year (CTT web appendix)
        l4 = {}  # MACE-4 log HR
        for tag, w in [("int", w_int), ("inc", w_inc)]:  # interim and added events
            hard = STROKE_SHARE * k * np.sum(w * dm * beta["stroke"], 1) + (1 - STROKE_SHARE) * k * np.sum(w * dm * beta["mce"], 1)  # hard events
            l4[tag] = s3 * hard + (1 - s3) * k * np.sum(w * dm * beta["rev"], 1)  # MACE-4
        b1 = {kind: beta[kind][0] for kind in beta}  # year-1 values
        lbw = k * BW_BASE_MMOL * o["year1"] / 100 * worth * (s3 * (STROKE_SHARE * b1["stroke"] + (1 - STROKE_SHARE) * b1["mce"]) + (1 - s3) * b1["rev"])  # BROADWAY prediction
    else:  # the 3 Dec effect calculation
        col = "ldl_case_a" if o["case"] == "A" else "ldl_case_b"  # LDL-C path of the case
        rr_col = {"year 1": "rr_year1", "year 2": "rr_year2", "year 3 on": "rr_year3on"}  # rate-ratio column by period
        per_mmol = []  # log HR per half-year at k = 1, worth = 1
        for r in DEC3_TIME.itertuples():  # each half-year
            mix = DEC3_CTT.share_year1 if r.period == "year 1" else DEC3_CTT.share_later  # event mix
            b = np.sum(mix / mix.sum() * np.log(DEC3_CTT[rr_col[r.period]]))  # mixed log rate ratio per mmol/L
            per_mmol.append(0.0 if r.half_year == 1 else BASE_LDL_MMOL * getattr(r, col) / 100 * b)  # no benefit in months 0-6
        per_mmol = np.array(per_mmol)  # as an array
        inc = (DEC3_TIME.share_final * 1530 - DEC3_TIME.share_interim * 1200) / 330  # timing of the added events
        l4 = {"int": k * worth * np.sum(DEC3_TIME.share_interim * per_mmol), "inc": k * worth * np.sum(inc * per_mmol)}  # MACE-4 log HR
        lbw = np.zeros(n)  # no BROADWAY weighting in the 3 Dec model
    l3 = {}  # MACE-3 log HR
    for tag in ("int", "inc"):  # interim and added events
        if o["mace3"] == "rule":  # 3 Dec working rule
            l3[tag] = np.log(np.clip(np.exp(l4[tag]) - (0.01 + 0.06 * u_rule), 0.3, None))  # HR 0.01-0.07 below MACE-4's
        else:  # six-trial log ratio (v02)
            l3[tag] = (R3_MEAN + R3_SD * d["r3"]) * l4[tag]  # r x MACE-4 log HR
        l4[tag], l3[tag] = np.where(works, l4[tag], 0.0), np.where(works, l3[tag], 0.0)  # null worlds
    lbw = np.where(works, lbw, 0.0)  # null worlds
    wt = np.exp(-0.5 * ((LHR_BW_OBS - lbw) / SE_BW) ** 2) if o["broadway"] else np.ones(n)  # BROADWAY weight
    rho = np.full(n, 0.71) if o.get("dec3_bars") else np.sqrt(s3)  # correlation of the two tests
    z4i = -l4["int"] * np.sqrt(d4i) / 2 + d["e4"]  # interim MACE-4 z
    z3i = -l3["int"] * np.sqrt(s3 * d4i) / 2 + rho * d["e4"] + np.sqrt(1 - rho ** 2) * d["e3"]  # interim MACE-3 z
    t = d4i / d4f  # information fraction
    c3 = stats.norm.isf(0.0125) if o.get("dec3_bars") else interim_z("obrien_fleming", t)  # MACE-3 bar
    stop = (z4i > interim_z("p01_two_sided", t)) & (z3i > c3)  # stop
    z4inc = -l4["inc"] * np.sqrt(d4f - d4i) / 2 + d["e4_inc"]  # added-events z
    z4f = (np.sqrt(d4i) * z4i + np.sqrt(d4f - d4i) * z4inc) / np.sqrt(d4f)  # final z
    win = stop | (~stop & (z4f > np.interp(t, T_GRID, FINAL_Z["p01_two_sided"])))  # win at either look
    return 100 * wmean(stop, wt), 100 * wmean(win, wt), float(np.exp(np.median(l4["int"][works])))  # results


V02_OPTIONS = dict(engine="v02", year1=LDL_YEAR1, late_lo=L_LATE_LO, late_hi=L_LATE_HI, att_hi=ATT_HI,
                   worth_mean=WORTH_MEAN, worth_sd=WORTH_SD,
                   k_mean=K_MEAN, k_sd=K_SD, broadway=True, mace3="ratio")  # the v02 main forecast

OPT_A = dict(V02_OPTIONS, dec3_counts=True, dec3_bars=True, broadway=False, worth_mean=1.0, worth_sd=0.0,
             year1=36.5, late_lo=36.5, late_hi=36.5, att_hi=0.0, k_mean=1.0, k_sd=0.25, mace3="rule",
             engine="dec3", case="A")  # case A: every 3 Dec assumption switched in
A_STOP, A_WIN, A_HR = bridge_run(OPT_A)  # run case A
print(f"Case A in this model: stop {A_STOP:.1f}%, win by the end {A_WIN:.1f}%, median true MACE-4 HR at the interim {A_HR:.3f}")  # print
check("a_stop", A_STOP, 68.9, 0.1)  # quoted below
check("a_win", A_WIN, 87.2, 0.1)  # quoted below
check("a_hr", A_HR, 0.800, 0.001)  # quoted below
check("co_hr4_main", CO_HR4, 0.801, 0.001)  # company-style run of the main report, Section 12; quoted below
appx_file = OUT_DIR / "results_appendix.json"  # the appendix's saved bridge results, if the appendix has run
if appx_file.exists():  # compare with the appendix, when available
    appx = json.loads(appx_file.read_text(encoding="utf-8"))  # read it
    check("same_as_appendix", A_STOP, appx["case_a_stop"], 0.01)  # same number as appendix A10

# %% [markdown]
# **What it shows.** Run through this model, case A gives a 68.9% chance of a stop for efficacy at the interim and an
# 87.2% chance of a MACE-4 win by the end (modelled; published on 3 December: 67% and 87%). Its median true MACE-4 HR
# at the interim is 0.800, a 20% risk reduction. That is the company's own estimate (18-22%, fireside chat after the
# AHA 2026 meeting): the main report's company-style run gives a median of 0.801 (Section 12). So case A is, in
# numbers, the company's view.
#
# **What Section S2 showed.** The model reproduces case A within 2 points of the published numbers. Case A expects a
# true MACE-4 HR of about 0.80 at the interim, the same as the company's own lipid math.

# %% [markdown]
# ## Section S3. What each assumption is worth
#
# **The question.** If we replace one case-A assumption with the main forecast's value and keep all others, how far
# does the answer move?
#
# **Why it matters.** It shows which assumptions carry case A. An assumption that moves little needs little debate.
#
# **What we do.** Starting from case A, we switch one assumption (or one group) at a time to its v02 value, with the
# same random draws. This is the reverse of appendix A10, which starts from v02. The order does not matter here,
# because each row changes only one thing.
#
# **Toy example: one at a time.** A forecast of 70% falls to 30% when input A is replaced and to 65% when input B is
# replaced. Input A is the one to argue about.

# %%
print("Toy: replacing A moves 70% to 30% (40 points); replacing B moves it to 65% (5 points).")  # toy result
LOO = [("Case A (3 Dec 2026)", {}),
       ("LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)", {"case": "B"}),
       ("Benefit per mmol/L as add-on drugs delivered (k 0.59 +/- 0.20)", {"k_mean": K_MEAN, "k_sd": K_SD}),
       ("Lipid worth centred on apoB (0.78 +/- 0.15)", {"worth_mean": WORTH_MEAN, "worth_sd": WORTH_SD}),
       ("Effect built as in v02 (CTT web appendix, benefit from day 0)", {"engine": "v02"}),
       ("Same, plus BROADWAY's MACE result as a weight", {"engine": "v02", "broadway": True}),
       ("MACE-3 from the six-trial ratio", {"mace3": "ratio"}),
       ("Event counts from the v02 accrual model", {"dec3_counts": False}),
       ("Bars and correlation as in v02", {"dec3_bars": False}),
       ("LDL-C fade and k 0.59 together", {"case": "B", "k_mean": K_MEAN, "k_sd": K_SD})]  # one change from case A at a time
loo_rows = []  # results
for label, change in LOO:  # each row
    st_, wn_, hr_ = bridge_run({**OPT_A, **change})  # run with one change
    loo_rows.append({"change from case A": label, "stop (%)": st_, "win by the end (%)": wn_, "median true MACE-4 HR": hr_})  # row
LOO_TABLE = pd.DataFrame(loo_rows)  # table
LOO_TABLE["stop change (points)"] = LOO_TABLE["stop (%)"] - A_STOP  # change from case A
display(LOO_TABLE.round(3))  # show it
LOO_TABLE.to_csv(OUT_DIR / "table_scenario_a_one_at_a_time.csv", index=False)  # save it
lt = LOO_TABLE.set_index("change from case A")  # index by label
QUOTED_S3 = {"LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)": (38.7, 75.5, 0.861),
             "Benefit per mmol/L as add-on drugs delivered (k 0.59 +/- 0.20)": (30.7, 66.8, 0.877),
             "Lipid worth centred on apoB (0.78 +/- 0.15)": (48.5, 79.1, 0.845),
             "Effect built as in v02 (CTT web appendix, benefit from day 0)": (73.9, 87.7, 0.784),
             "Same, plus BROADWAY's MACE result as a weight": (78.8, 92.0, 0.784),
             "MACE-3 from the six-trial ratio": (67.4, 87.2, 0.800),
             "Event counts from the v02 accrual model": (70.0, 87.2, 0.800),
             "Bars and correlation as in v02": (69.3, 87.2, 0.800),
             "LDL-C fade and k 0.59 together": (12.3, 43.2, 0.915)}  # (stop %, win %, median HR) quoted below
for label, (q_stop, q_win, q_hr) in QUOTED_S3.items():  # check each quoted row
    check(f"loo {label}", lt.loc[label, "stop (%)"], q_stop, 0.1)  # stop chance
    check(f"loo win {label}", lt.loc[label, "win by the end (%)"], q_win, 0.1)  # win chance
    check(f"loo hr {label}", lt.loc[label, "median true MACE-4 HR"], q_hr, 0.001)  # median true HR

# %%
fig, ax = plt.subplots()  # one chart
rows_plot = LOO_TABLE.iloc[1:]  # the changes only
ypos = np.arange(len(rows_plot))[::-1]  # rows, first change at the top
ax.hlines(ypos, A_STOP, rows_plot["stop (%)"], color=TEAL, lw=1.0)  # line from case A's stop chance
ax.plot(rows_plot["stop (%)"], ypos, "o", color=TEAL, ms=4.5)  # stop chance
ax.hlines(ypos, A_WIN, rows_plot["win by the end (%)"], color=GOLD, lw=1.0)  # line from case A's win chance
ax.plot(rows_plot["win by the end (%)"], ypos, "D", color=GOLD, ms=4.5)  # win chance
ax.axvline(A_STOP, color=TEAL, ls="--", lw=0.8)  # case A stop chance
ax.axvline(A_WIN, color=GOLD, ls="--", lw=0.8)  # case A win chance
ax.axvline(100 * P_STOP, color=NOTE, ls=":", lw=0.8)  # main forecast stop chance
ax.text(A_STOP, len(rows_plot) - 0.25, f"Case A stop {A_STOP:.0f}%", color=TEAL, ha="center", fontsize=7.5)  # label
ax.text(A_WIN, len(rows_plot) + 0.25, f"Case A win {A_WIN:.0f}%", color=GOLD, ha="center", fontsize=7.5)  # label
ax.text(100 * P_STOP, len(rows_plot) + 0.25, f"v02 stop {100 * P_STOP:.0f}%", color=NOTE, ha="center", fontsize=7.5)  # label
for y, label in zip(ypos, rows_plot["change from case A"]):  # row labels
    ax.text(101, y, label, va="center", fontsize=7)  # label at the right
ax.set_yticks([])  # no y ticks
ax.set_xlim(0, 100)  # x range
ax.set_ylim(-0.7, len(rows_plot) + 0.8)  # y range
ax.set_xlabel("Chance (%)")  # x axis
show_plot("scenario_a_one_at_a_time",
          "Two assumptions carry case A: LDL-C lowering held at 36.5% and the full statin-trial benefit per mmol/L. "
          "Each row replaces one case-A assumption with the main forecast's value and keeps the rest. Teal dots: chance "
          "of a stop for efficacy at the interim; gold diamonds: chance of a MACE-4 win by the end; dashed lines: case A; "
          "dotted grey line: the main forecast's stop chance (v02). The last row replaces the two largest together. "
          "Same 200,000 simulated worlds in every row. Modelled.",
          "Scenario engine of appendix A10; inputs in Section S1.")  # save and caption

# %% [markdown]
# **What it shows.** Two assumptions carry case A. Replacing the full statin-trial benefit with the benefit that newer
# add-on drugs delivered (k = 0.59) cuts the stop chance from 68.9% to 30.7%. Replacing 36.5% LDL-C lowering for the
# whole trial with BROADWAY's fade cuts it to 38.7%. Together they give 12.3% and 43.2%, close to the main forecast
# (11.9% and 39.3%). The apoB-centred lipid worth alone gives 48.5%. Three choices hardly matter: the MACE-3 relation
# (67.4%), the event counts (70.0%) and the bars and correlation (69.3%); the chance of no benefit is 10% in both. Two
# choices in case A are *more cautious* than the main forecast: building the effect as in v02 (CTT values for every
# year, benefit from day 0) raises the stop chance to 73.9%, and adding BROADWAY's MACE result as a weight raises it
# to 78.8%.
#
# **What Section S3 showed.** The gap between case A and the main forecast is almost all in two numbers: how long
# LDL-C lowering holds, and how much benefit each mmol/L buys. Section S4 makes the case for each.

# %% [markdown]
# ## Section S4. The case for each assumption, and the counter-evidence
#
# **The question.** For each number in case A: where does it come from, what is the best argument for it, and what
# does the evidence used in the main forecast say against it?
#
# **Why it matters.** A scenario should be judged on its strongest form. The reader can then decide which numbers to
# believe.
#
# **What we do.** One subsection per assumption, largest first (Section S3). Each has four parts: where it comes from,
# the case for it, the counter-evidence, and what it is worth.
#
# **Toy example: the case and the counter-case.** "LDL-C lowering holds at 36.5%" is true for a patient who keeps
# taking the drug. An intention-to-treat trial also counts patients who stop it. Both statements can be true; the
# question is which one the trial measures.
#
# ### S4.1 Benefit per mmol/L: the full statin-trial benefit (k = 1.0 ± 0.25)
#
# **Where it comes from.** A working assumption of 3 December 2026 for the broker case (assumed). The spread of 0.25
# came from the 3 December model.
#
# **The case for it.** The Cholesterol Treatment Trialists (CTT) found that the risk cut is proportional to the
# absolute LDL-C reduction, about a fifth per mmol/L, and that this held in every type of patient studied (Lancet 2010,
# Interpretation; observed). The company applies the same rule and gets an 18-22% reduction for PREVAIL (company
# statement). Among the five add-on trials, the one with a time-averaged LDL-C difference and the cleanest comparison,
# CLEAR Outcomes, delivered k = 1.01. The two trials with the lowest k (FOURIER 0.61, VESALIUS-CV 0.51) report their
# LDL-C difference at 48 weeks, which overstates the difference over the whole trial and so understates k.
#
# **Counter-evidence.** Calibrated with the same CTT values for each year, the five add-on drugs delivered on average
# k = 0.59 (standard error 0.07); four of the five sit between 0.51 and 0.70 (Figure 2; main report Section 5.3).
# IMPROVE-IT and ODYSSEY OUTCOMES also used averages over the trial and still gave 0.70 and 0.58.
#
# **What it is worth.** Replacing k = 1.0 with 0.59 alone cuts the stop chance from 68.9% to 30.7% (Section S3).

# %%
show_source("src_ctt2010_interpretation.png", "CTT Collaboration. Efficacy and safety of more intensive lowering of LDL "
            "cholesterol. Lancet 2010;376:1670-81, Summary (Interpretation), page 1670. Peer-reviewed.")  # screenshot
k_lo = (np.log(ADDON.high95) / ADDON.pred_lhr).values  # k at the upper HR limit (smaller benefit)
k_hi = (np.log(ADDON.low95) / ADDON.pred_lhr).values  # k at the lower HR limit (larger benefit)
fig, ax = plt.subplots()  # one chart
ypos = np.arange(len(ADDON))[::-1]  # one row per trial
ax.hlines(ypos, k_lo, k_hi, color=TEXT, lw=0.9)  # thin line: k range from the HR's 95% CI
ax.plot(ADDON.k, ypos, "o", color=TEXT, ms=5)  # dot: k of each trial
ax.axvline(1.0, color=GOLD, lw=1.4)  # case A
ax.axvline(K_MEAN, color=TEAL, ls="--", lw=1.0)  # main forecast
ax.text(1.02, len(ADDON) - 0.45, "Case A: k = 1.0", color=GOLD, fontsize=7.5)  # label
ax.text(K_MEAN - 0.02, len(ADDON) - 0.45, f"v02: k = {K_MEAN:.2f}", color=TEAL, fontsize=7.5, ha="right")  # label
LDL_MEASURE = {"IMPROVE-IT": "average over the trial", "FOURIER": "LDL-C at 48 weeks", "ODYSSEY OUTCOMES": "average over the trial",
               "CLEAR Outcomes": "average over the trial", "VESALIUS-CV": "LDL-C at 48 weeks"}  # how each trial's LDL-C difference was measured
for y, row in zip(ypos, ADDON.itertuples()):  # trial labels
    ax.text(1.95, y, f"{row.trial}: k = {row.k:.2f}\n({LDL_MEASURE[row.trial]})", va="center", fontsize=7)  # label at the right
ax.set_yticks([])  # no y ticks
ax.set_xlim(-0.2, 1.9)  # x range
ax.set_ylim(-0.7, len(ADDON) - 0.1)  # y range
ax.set_xlabel("Delivered share of the CTT-predicted log benefit (k)")  # x axis
show_plot("scenario_a_k_evidence",
          "Four of five add-on drugs delivered well under the full statin-trial benefit per mmol/L; CLEAR Outcomes "
          "delivered all of it. Dots: k = observed log HR over the log HR predicted from each trial's LDL-C difference, "
          "follow-up and the CTT 2010 values for each year; thin lines: k at the ends of each trial's 95% confidence "
          "interval for the HR. Gold line: case A (k = 1.0); dashed teal line: main forecast (random-effects mean). "
          "Observed HRs; k modelled.",
          "IMPROVE-IT, FOURIER, ODYSSEY OUTCOMES, CLEAR Outcomes and VESALIUS-CV papers; CTT 2010 web appendix; main report Section 5.3.")  # save and caption
k_by = dict(zip(ADDON.trial, ADDON.k))  # k by trial
for name, quoted in [("CLEAR Outcomes", 1.01), ("FOURIER", 0.61), ("VESALIUS-CV", 0.51), ("IMPROVE-IT", 0.70), ("ODYSSEY OUTCOMES", 0.58)]:  # quoted above
    check(f"k {name}", k_by[name], quoted, 0.005)  # stop if a quoted k moves
check("k_mean_s", K_MEAN, 0.59, 0.005)  # quoted above
check("k_se_s", K_SE, 0.07, 0.005)  # quoted above

# %% [markdown]
# ### S4.2 LDL-C lowering: 36.5% for the whole trial
#
# **Where it comes from.** A broker note of 18 May 2026, which put LDL-C lowering across the obicetrapib trials at
# 36.5% (secondary). The company's own figure is "35-40%" for obicetrapib alone, pooled over BROOKLYN, TANDEM and
# BROADWAY (investor presentation 4 Nov 2026, slide 3; company statement).
#
# **The case for it.** 36.5% sits inside the company's range. In BROADWAY the placebo-adjusted LDL-C fall was 36.6% at
# day 30 and stayed near 33% to day 180 (Table 2; observed). Much of the later fade in a trial comes from patients who
# stop the drug; management reports "low dropouts, low drop-ins" in PREVAIL (update call, 7 May 2026) and "very low
# single-digit drop-ins" to other lipid drugs (9 June 2026). PREVAIL's patients also start higher (103 mg/dL against
# 98 in BROADWAY), so each percentage point is worth more mmol/L.
#
# **Counter-evidence.** PREVAIL's primary analysis counts every randomized patient, as BROADWAY's Table 2 does, and
# there the fall was 30.2% at day 270 and 24.0% at day 365 (Figure 3). A 4-year trial gives more time to stop the drug
# than a 1-year trial. The main forecast uses BROADWAY's measured path: 31.5% averaged over year 1, then 24.0-30.2%,
# losing 0-4% a year.
#
# **What it is worth.** Replacing 36.5% with BROADWAY's fade alone cuts the stop chance from 68.9% to 38.7%.

# %%
show_source("src_deck_ldl_35_40.png", "NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 3 "
            "(LDL-C lowering of obicetrapib monotherapy; box and footnote joined). Company statement.")  # screenshot
show_source("src_broadway_tab2.png", "Nicholls SJ et al. BROADWAY. N Engl J Med 2025;393:51-62, Table 2, page 57. Peer-reviewed.")  # screenshot
fig, ax = plt.subplots()  # one chart
ldl_rows = BROADWAY[BROADWAY.lipid == "LDL-C"]  # BROADWAY LDL-C rows
ax.fill_between([0, 400], 35, 40, color=BACK, alpha=0.25, lw=0)  # company range 35-40%
ax.text(395, 39.2, "Company: 35-40%", color=NOTE, fontsize=7.5, ha="right")  # label
ax.axhline(36.5, color=GOLD, lw=1.6)  # case A
ax.text(60, 37.1, "Case A: 36.5% held for the whole trial", color=GOLD, fontsize=7.5)  # label
ax.vlines(ldl_rows.day, -ldl_rows.high95, -ldl_rows.low95, color=TEAL, lw=0.9)  # thin line: 95% CI
ax.plot(ldl_rows.day, -ldl_rows.diff_pp, "o-", color=TEAL, ms=5, lw=0.8)  # dot: BROADWAY placebo-adjusted fall
ax.text(340, 17.5, "BROADWAY, everyone randomized", color=TEAL, fontsize=7.5, ha="right")  # label
ax.set_xlim(0, 400)  # x range
ax.set_ylim(15, 42)  # y range
ax.set_xlabel("Day after randomization in BROADWAY")  # x axis
ax.set_ylabel("Placebo-adjusted LDL-C fall (%)")  # y axis
show_plot("scenario_a_ldl_path",
          "Case A keeps LDL-C lowering at 36.5%; BROADWAY measured a fade to 24% by day 365. Teal dots: BROADWAY "
          "placebo-adjusted LDL-C fall in everyone randomized (n = 2,530), with 95% confidence intervals (thin lines). "
          "Gold line: case A. Grey band: the company's 35-40% for obicetrapib alone. BROADWAY observed; case A assumed; "
          "company statement.",
          "Nicholls SJ et al. N Engl J Med 2025;393:51-62, Table 2, page 57; investor presentation 4 Nov 2026, slide 3; "
          "a broker note of 18 May 2026.")  # save and caption
bw_ldl = dict(zip(ldl_rows.day, -ldl_rows.diff_pp))  # LDL-C fall by day
for day, quoted in [(30, 36.6), (270, 30.2), (365, 24.0)]:  # quoted above
    check(f"bw_ldl_{day}", bw_ldl[day], quoted, 0.05)  # stop if a quoted value moves
check("ldl_year1_s", LDL_YEAR1, 31.5, 0.05)  # quoted above

# %% [markdown]
# ### S4.3 Lipid worth: LDL-C at face value (1.0)
#
# **Where it comes from.** A working assumption of 3 December 2026 (assumed).
#
# **The case for it.** LDL-C is the measure behind the CTT relation and the regulators' labels. Management argues that
# LDL-C has the most outcome data and that, for a CETP inhibitor, non-HDL-C tracked REVEAL's benefit best (fireside chat
# after the AHA 2026 meeting; company statement). In BROADWAY, non-HDL-C fell 1.15 to 1.22 times as many mg/dL as
# LDL-C (main report, Section 5.1), so a non-HDL-C reading would give a worth near or above 1.0.
#
# **Counter-evidence.** In BROADWAY, apoB fell only 0.57 times as much as LDL-C; for evolocumab the ratio was 0.80
# (observed). Genetic variants that mimic a CETP inhibitor on a statin-like background lowered risk in line with apoB,
# not LDL-C: per 10 mg/dL of apoB they cut risk 1.09 times as much as ordinary LDL-C variants, per 10 mg/dL of LDL-C
# only 0.47 times as much (Ference et al., JAMA 2017; observed). The main forecast centres the worth on 0.78.
#
# **What it is worth.** Replacing 1.0 with the apoB-centred worth alone cuts the stop chance from 68.9% to 48.5%.

# %%
show_source("src_ference2017_fig4.png", "Ference BA et al. JAMA 2017;318:947-56, Figure 4, page 954. Peer-reviewed.")  # screenshot
for name, value, quoted in [("nonhdl_84_s", NONHDL_RATIO[84], 1.15), ("nonhdl_365_s", NONHDL_RATIO[365], 1.22),
                            ("apob_obi_s", APOB_RATIO_OBI, 0.57), ("apob_ref_s", APOB_RATIO_REF, 0.80),
                            ("fer_apob_s", APOB_RATIO_FER, 1.09), ("fer_ldl_s", LDL_RATIO_FER, 0.47), ("worth_s", WORTH_MEAN, 0.78)]:  # quoted above
    check(name, value, quoted, 0.005)  # stop if a quoted value moves

# %% [markdown]
# ### S4.4 How the effect builds over time: no benefit for 6 months, then the broker table by year
#
# **Where it comes from.** The 6-month delay: broker notes of 18 May and 13 September 2026, which reported that
# BROADWAY's curves separate at about day 200 (secondary). The rate ratios per mmol/L for years 1 and 2: a broker note
# of 8 September 2026 that reproduces the CTT 2010 web appendix (secondary). The split into five event types, the
# "year 3 on" values and the share of events in each half-year: the 3 December model (assumed).
#
# **The case for it.** The company's landmark split of BROADWAY shows HR 0.98 (95% CI 0.55-1.72) in months 0-6 and
# 0.66 (0.40-1.10) in months 6-12 (Investor Day slide 89; company statement). The broker's year 1 and year 2 values
# match the CTT web appendix exactly (table below).
#
# **Counter-evidence.** CTT still shows a 12% cut per mmol/L in year 0-1 (rate ratio 0.88), so "no benefit" for 6
# months is stricter than CTT. The split into CHD death and MI, and into urgent and other revascularization, is not in
# CTT. The main forecast uses CTT's own values for every year from day 0.
#
# **What it is worth.** Here case A is *more cautious* than the main forecast: building the effect as in v02 raises
# the stop chance from 68.9% to 73.9%.

# %%
show_source("src_invday_slide89_landmark.png", "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 89. Company statement; post hoc.")  # screenshot
BROKER_CTT = pd.DataFrame({"event_type": ["major coronary event", "coronary revascularization", "stroke"],
                           "y0_1": [0.84, 0.88, 0.96], "y1_2": [0.78, 0.75, 0.77]})  # values in a broker note of 8 Sep 2026, as recorded on 3 Dec 2026 (secondary)
cmp = BROKER_CTT.assign(ctt_y0_1=CTT.y0_1.values[:3], ctt_y1_2=CTT.y1_2.values[:3])  # side by side with the CTT web appendix
display(cmp)  # show the comparison
check("broker_matches_ctt", float(np.abs(cmp[["y0_1", "y1_2"]].values - cmp[["ctt_y0_1", "ctt_y1_2"]].values).max()), 0.0, 1e-9)  # exact match

# %% [markdown]
# ### S4.5 to S4.8 The assumptions that hardly matter
#
# **S4.5 MACE-3 effect 0.01-0.07 below MACE-4's.** *Source:* a working rule of 2 December 2026, based on a broker note
# of 8 September 2026 (secondary; assumed). *Case for:* in six outcome trials the 3-point HR was 0 to 0.06 below the
# wider composite's, 0.03 on average (observed; main report Section 5.6); management says MACE-3 usually ends better
# than MACE-4 (fireside chat). *Counter:* an absolute gap gives a larger relative boost when effects are small; the main
# forecast uses a log ratio (1.23 ± 0.16). *Worth:* the six-trial ratio gives 67.4% instead of 68.9%.
#
# **S4.6 Event counts: 1,200 at the interim, 1,530 at the final, 640 MACE-3.** *Source:* 1,200 was a conference
# moderator's arithmetic (30 Nov 2026); the company says "more than 950" (Investor Day slide 88) and 25-30% more by the
# final; 640 came from the 3 December model (company statements; assumed). *Case for:* 640 / 1,200 = 53% hard events,
# close to BROADWAY's 63 of 114 MACE-4 events (55%; observed). *Counter:* none of substance: the main forecast's own
# accrual model gives a median of 1,210. *Worth:* 70.0% instead of 68.9%.
#
# **S4.7 Bars and correlation: MACE-4 p < 0.01, MACE-3 p < 0.025 (both two-sided), correlation 0.71.** *Source:*
# p < 0.01 from management (30 Nov 2026); p < 0.025 from the user's notes of a management meeting (2 Dec 2026; not
# public); 0.71 from simulated patients (3 December model). *Case for:* the CEO said MACE-3's bar is lower than MACE-4's
# but still "a very significant P-value" (9 June 2026), which fits p < 0.025; appendix A4 also finds 0.71 with simulated
# patients. *Counter:* the main forecast's O'Brien-Fleming-type bar is about the same (two-sided p about 0.027).
# *Worth:* 69.3% instead of 68.9%.
#
# **S4.8 No BROADWAY weighting, and a 10% chance of no benefit.** *Source:* the 3 December model did not use
# BROADWAY's MACE result; the 10% rests on ACCELERATE, where LDL-C fell and outcomes did not (assumed). *Case for:*
# BROADWAY's MACE result is exploratory and has only 114 events. *Counter:* it is the only outcome evidence for
# obicetrapib itself; the main forecast uses it as a weight. With case A's other numbers, the weight *raises* the stop
# chance (73.9% to 78.8%). The 10% is the same in both.

# %%
hard_bw = 5 + 8 + 11 + 20 + 5 + 14  # BROADWAY CHD death, non-fatal MI and stroke, both arms (Investor Day slide 90)
check("bw_hard_share", hard_bw / (44 + 70), 0.55, 0.005)  # quoted above
check("dec3_mace3_share", 640 / 1200, 0.53, 0.005)  # quoted above
check("gap_mean_s", GAP_MEAN, 0.03, 0.002)  # quoted above
p_obf = 2 * stats.norm.sf(interim_z("obrien_fleming", 1200 / 1530))  # two-sided p of the O'Brien-Fleming-type bar at t = 1,200 / 1,530
check("p_obf", p_obf, 0.027, 0.001)  # quoted above
print(f"Hard events in BROADWAY: {hard_bw} of 114 ({hard_bw / 114:.0%}); O'Brien-Fleming-type MACE-3 bar at t = 0.78: two-sided p {p_obf:.3f}")  # print

# %% [markdown]
# **What Section S4 showed.** Case A's two decisive numbers both have a real case: the company's 35-40% and the CTT
# rule of a fifth per mmol/L. Against them stand BROADWAY's measured fade to 24% in everyone randomized, and the
# benefit that newer add-on drugs actually delivered (k = 0.59, with one trial, CLEAR Outcomes, at 1.01). The lipid
# worth adds a third, smaller dispute (apoB against LDL-C). The other assumptions are close to the main forecast's, and
# two of them make case A more cautious, not less.

# %% [markdown]
# ## Section S5. What would settle it
#
# **The question.** Which future data would show whether case A or the main forecast is closer to the truth?
#
# **Why it matters.** A scenario is useful if the reader knows what to watch.
#
# **What we do.** We list the data that test each decisive number, and how the frozen record will be scored.
#
# **Toy example: a test.** If PREVAIL reports an LDL-C difference of 34% at year 3 in everyone randomized, case A's
# 36.5% looks right; if it reports 24%, BROADWAY's fade does.
#
# 1. **LDL-C and apoB over time in PREVAIL**, in everyone randomized: tests S4.2 and S4.3. The company has not shown
#    blinded or unblinded lipid data beyond baseline.
# 2. **The interim result itself**: a stop for efficacy is far more likely under case A (68.9%) than under the main
#    forecast (11.9%). Both are on record (appendix A1) and will be scored with the same Brier score.
# 3. **The final HR, if the trial continues**: case A expects a true MACE-4 HR near 0.80; the main forecast near 0.92.
# 4. **Any new CETP or add-on outcome trial**: each one adds a point to Figure 2 and moves k.
#
# **What Section S5 showed.** PREVAIL's own lipid data over time would settle the largest dispute before the final
# readout; the interim decision will test the two views directly.

# %% [markdown]
# ## Sources
#
# Primary and company sources are listed in the main report, Section 13. Used here: CTT Collaboration, Lancet
# 2010;376:1670-81 and web appendix (https://doi.org/10.1016/S0140-6736(10)61350-5); BROADWAY, N Engl J Med
# 2025;393:51-62 (https://doi.org/10.1056/NEJMoa2415820); Ference BA et al., JAMA 2017;318:947-56
# (https://doi.org/10.1001/jama.2017.11467); IMPROVE-IT, FOURIER, ODYSSEY OUTCOMES, CLEAR Outcomes, VESALIUS-CV (main
# report Section 5.3); NewAmsterdam investor presentation of 4 November 2026 and Investor Day of 5 August 2026
# (https://ir.newamsterdampharma.com/); transcripts of 7 May, 9 June and 30 November 2026 and the fireside chat after
# the AHA 2026 meeting. Secondary sources, cited only by date: broker notes of 18 May, 8 September and 13 September
# 2026. The user's notes of a management meeting (2 December 2026) are not public.

# %%
print(f"Scenario report finished. Figures: {FIG_NO}.")  # end of run
