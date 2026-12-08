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
# # PREVAIL step 14: Case A against the measured alternative, one number at a time
#
# **Version v04, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The main forecast is case A (step 00); the forecast of v03 is the measured alternative.
#
# **What this step solves.** Which of case A's numbers carry its 68.9%, and how far each one moves the forecast toward
# the measured alternative's 11.9%.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # Normal distribution
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display  # show tables

THIS_STEP = "14"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, NOTE = "#442142", "#3F8373", "#B4A87D", "#585858"  # placebo, obicetrapib, third series, notes
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
ALT = json.loads(Path("inputs/v03_results_main.json").read_text())  # results of the measured alternative (v03)
V03_TABLE = pd.read_csv("inputs/v03_table_scenario_a_one_at_a_time.csv")  # v03's one-at-a-time table from case A
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 14. Case A against the measured alternative, one number at a time
#
# **The question.** If we replace one of case A's numbers with the measured alternative's value and keep all the
# others, how far does the forecast move?

# %% [markdown]
# ## Section 1. The forecast as a function of its inputs
#
# **Why it matters.** It shows which numbers carry case A. A number that moves the forecast little needs little debate.
#
# **What we do.** We copy step 11's lines into one function, `run_case`, so we can change one input at a time. It uses
# the same random draws as step 11, so any change in the answer comes from the input, not from luck. The order of the
# changes does not matter, because each row changes only one thing. The first row must give step 11's numbers.
#
# **Toy example: one at a time.** A forecast of 70% falls to 30% when input A is replaced and to 65% when input B is
# replaced. Input A is the one to argue about.

# %%
print("Toy: replacing A moves 70% to 30% (40 points); replacing B moves it to 65% (5 points).")  # toy
N, SEED = VALUE["n_worlds"], VALUE["seed"]  # worlds and seed (step 00)
rng = np.random.default_rng(SEED)  # the model's random stream, as in step 11
U = {name: rng.random(N) for name in ["lam2", "date", "ratio", "l_late", "att", "m", "s3", "null"]}  # uniform draws (same order as step 11)
G = {name: rng.standard_normal(N) for name in ["k", "e4", "e3", "e4_inc", "e3_inc"]}  # Normal draws
G["r3"] = rng.standard_normal(N)  # Normal draw for the alternative's MACE-3 ratio
u_gap = np.random.default_rng(SEED + 9).random(N)  # uniform draw for the MACE-3 gap
D4I, D4F, D3I = VALUE["d4_interim"], VALUE["d4_final"], VALUE["d3_interim"]  # event counts (step 01)
mix = {"year 1": np.array(VALUE["mix_year1"]), "year 2": np.array(VALUE["mix_later"]), "year 3 on": np.array(VALUE["mix_later"])}  # event mix (step 03)
rr_col = {"year 1": "rr_year1", "year 2": "rr_year2", "year 3 on": "rr_year3on"}  # rate-ratio column by period (step 06)
b_period = {p: float(np.sum(mix[p] / mix[p].sum() * np.log(VALUE["rr_by_type"][rr_col[p]]))) for p in mix}  # mixed log RR per mmol/L
share_int = np.array(VALUE["share_interim_by_half_year"])  # share of interim events by half-year (step 06)
share_add = (np.array(VALUE["share_final_by_half_year"]) * D4F - share_int * D4I) / (D4F - D4I)  # share of the added events
BW_LOG_HR, BW_SE = VALUE["broadway_log_hr"]  # BROADWAY's MACE-4 log HR and SE (step 07)
BW_PRED_K1 = BW_LOG_HR / VALUE["k_broadway_implied"][0]  # predicted BROADWAY log HR at k = 1, case A (step 07)
CASE_A = dict(ldl_path=VALUE["ldl_fall_pct_by_half_year"], k=VALUE["k"], worth=VALUE["lipid_worth"], mace3="gap",
              broadway=VALUE["use_broadway_weight"])  # case A's settings for the numbers that step 14 changes


def run_case(o):  # step 11's forecast for settings o; returns stop %, win %, median true HR (drug works)
    mmol = np.array(o["ldl_path"]) / 100 * VALUE["baseline_ldl_mgdl"] / VALUE["mgdl_per_mmol"]  # LDL-C fall by half-year, mmol/L
    log_hr_half = np.array([0.0 if (h + 1) in VALUE["no_benefit_half_years"] else mmol[h] * b_period[p]
                            for h, p in enumerate(VALUE["half_year_period"])])  # log HR of each half-year at k = 1, worth = 1
    works = U["null"] >= VALUE["p_no_benefit"]  # the drug works in 90% of worlds
    k = np.clip(o["k"][0] + o["k"][1] * G["k"], 0, None)  # delivered share of the statin benefit
    worth = np.clip(o["worth"][0] + o["worth"][1] * stats.norm.ppf(U["m"]), 0.0, 1.0)  # lipid worth (a fixed 1.0 in case A)
    l4_int = k * worth * np.sum(share_int * log_hr_half)  # true interim MACE-4 log HR
    l4_add = k * worth * np.sum(share_add * log_hr_half)  # true log HR of the added events
    if o["mace3"] == "gap":  # case A: MACE-3 HR = MACE-4 HR minus 0.01-0.07
        gap_lo, gap_hi = VALUE["mace3_gap"]  # gap range
        l3_int = np.log(np.clip(np.exp(l4_int) - (gap_lo + (gap_hi - gap_lo) * u_gap), VALUE["mace3_hr_floor"], None))  # MACE-3 log HR
    else:  # the alternative: ln HR3 = r x ln HR4
        r_mean, r_sd = VALUE["mace3_log_ratio_alt"]  # log ratio and spread (step 09)
        l3_int = (r_mean + r_sd * G["r3"]) * l4_int  # MACE-3 log HR
    l4_int, l4_add, l3_int = [np.where(works, x, 0.0) for x in (l4_int, l4_add, l3_int)]  # no-benefit worlds: HR 1
    rho = VALUE["corr_mace4_mace3"]  # correlation of the two tests
    z4i = -l4_int * np.sqrt(D4I) / 2 + G["e4"]  # interim MACE-4 Z
    z3i = -l3_int * np.sqrt(D3I) / 2 + rho * G["e4"] + np.sqrt(1 - rho ** 2) * G["e3"]  # interim MACE-3 Z
    stop = (z4i > VALUE["z4_interim_bar"]) & (z3i > VALUE["z3_interim_bar"])  # stop for efficacy
    z4f = (np.sqrt(D4I) * z4i + np.sqrt(D4F - D4I) * (-l4_add * np.sqrt(D4F - D4I) / 2 + G["e4_inc"])) / np.sqrt(D4F)  # final Z
    win = stop | (z4f > VALUE["z_final_bar"])  # win at either look
    wt = np.ones(N)  # equal weights, unless BROADWAY is used
    if o["broadway"]:  # weight each world by how likely BROADWAY's result is in it (step 08)
        pred = np.where(works, k * worth * BW_PRED_K1, 0.0)  # predicted BROADWAY log HR
        wt = np.exp(-0.5 * ((BW_LOG_HR - pred) / BW_SE) ** 2)  # weight
    hr_med = float(np.exp(np.median(l4_int[works])))  # median true MACE-4 HR where the drug works
    return 100 * np.sum(wt * stop) / np.sum(wt), 100 * np.sum(wt * win) / np.sum(wt), hr_med  # stop %, win %, median HR


BASE = run_case(CASE_A)  # case A
print(f"Case A: stop {BASE[0]:.1f}%, win {BASE[1]:.1f}%, median true HR {BASE[2]:.3f}")  # the same as step 11
if CHECK:  # stop if a quoted number moves
    assert abs(BASE[0] / 100 - VALUE["p_stop_interim"]) < 1e-4 and abs(BASE[1] / 100 - VALUE["p_win_by_full_analysis"]) < 1e-4  # same as step 11

# %% [markdown]
# **What Section 1 showed.** `run_case` reproduces step 11 exactly (68.9% and 87.2%), so it can measure one change at
# a time.

# %% [markdown]
# ## Section 2. One number at a time
#
# **What we do.** Each row changes one of case A's numbers to the measured alternative's value (or, for BROADWAY,
# switches the weight on). Five rows run here. Four changes need the alternative's own effect build or accrual model,
# which lives in v03; for those we quote v03's run of the same change (`inputs/v03_table_scenario_a_one_at_a_time.csv`,
# same worlds and noise).

# %%
CHANGES = [  # label, change from case A, step that argues the number
    ("LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)", {"ldl_path": VALUE["ldl_fall_pct_by_half_year_bw_fade"]}, "04"),
    ("Benefit per mmol/L as add-on drugs delivered (k 0.59 ± 0.20)", {"k": json.loads(LEDGER.set_index("name").alternative["k"])}, "07"),
    ("Lipid worth centred on apoB (0.78 ± 0.15)", {"worth": json.loads(LEDGER.set_index("name").alternative["lipid_worth"])}, "05"),
    ("MACE-3 from the six-trial log ratio (1.23 ± 0.16)", {"mace3": "ratio"}, "09"),
    ("BROADWAY's MACE result used as a weight", {"broadway": True}, "08"),
    ("LDL-C fade and k 0.59 together", {"ldl_path": VALUE["ldl_fall_pct_by_half_year_bw_fade"], "k": json.loads(LEDGER.set_index("name").alternative["k"])}, "04, 07"),
]
rows_out = [{"change from case A": "None: case A", "stop (%)": BASE[0], "win by the end (%)": BASE[1], "median true MACE-4 HR": BASE[2], "step": "11", "computed in": "v04"}]  # first row
for label, change, step in CHANGES:  # one change at a time
    st, wn, hr = run_case({**CASE_A, **change})  # run with this change
    rows_out.append({"change from case A": label, "stop (%)": st, "win by the end (%)": wn, "median true MACE-4 HR": hr, "step": step, "computed in": "v04"})  # row
V03_ROWS = {"Effect built as in v02 (CTT web appendix, benefit from day 0)": ("Effect built as in v03 (CTT by year, benefit from day 0)", "06"),
            "Event counts from the v02 accrual model": ("Event counts drawn as in v03 (median 1,210)", "01"),
            "Bars and correlation as in v02": ("MACE-3 bar and correlation as in v03", "10")}  # rows that need v03's machinery
for v03_label, (label, step) in V03_ROWS.items():  # quote v03's run
    r = V03_TABLE.set_index("change from case A").loc[v03_label]  # v03's result
    rows_out.append({"change from case A": label, "stop (%)": r["stop (%)"], "win by the end (%)": r["win by the end (%)"], "median true MACE-4 HR": r["median true MACE-4 HR"], "step": step, "computed in": "v03 (quoted)"})  # row
rows_out.append({"change from case A": "All of them: the measured alternative (v03)", "stop (%)": 100 * ALT["p_stop_interim"], "win by the end (%)": 100 * ALT["p_win_by_full_analysis"],
                 "median true MACE-4 HR": ALT["true_hr4_interim_all_worlds_pct"]["50"], "step": "v03", "computed in": "v03 (quoted)"})  # the alternative itself
OAT = pd.DataFrame(rows_out)  # the one-at-a-time table
OAT["stop change (points)"] = OAT["stop (%)"] - BASE[0]  # change from case A
display(OAT.round({"stop (%)": 1, "win by the end (%)": 1, "median true MACE-4 HR": 3, "stop change (points)": 1}))  # show it
OAT.round(2).to_csv("outputs/table_one_at_a_time_from_case_a.csv", index=False)  # save it for the reader
o = OAT.set_index("change from case A")["stop (%)"]  # stop chance by row
v03 = V03_TABLE.set_index("change from case A")["stop (%)"]  # v03's numbers for the same changes
if CHECK:  # stop if a quoted number moves
    for mine, theirs in [("LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)", "LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)"),
                         ("Benefit per mmol/L as add-on drugs delivered (k 0.59 ± 0.20)", "Benefit per mmol/L as add-on drugs delivered (k 0.59 +/- 0.20)"),
                         ("Lipid worth centred on apoB (0.78 ± 0.15)", "Lipid worth centred on apoB (0.78 +/- 0.15)"),
                         ("MACE-3 from the six-trial log ratio (1.23 ± 0.16)", "MACE-3 from the six-trial ratio"),
                         ("LDL-C fade and k 0.59 together", "LDL-C fade and k 0.59 together")]:  # rows computed both here and in v03
        assert abs(o[mine] - v03[theirs]) < 0.15, (mine, o[mine], v03[theirs])  # v04 reproduces v03's run of the same change
    assert abs(o["Benefit per mmol/L as add-on drugs delivered (k 0.59 ± 0.20)"] - 30.7) < 0.05  # quoted below
    assert abs(o["LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)"] - 38.7) < 0.05  # quoted below
    assert abs(o["Lipid worth centred on apoB (0.78 ± 0.15)"] - 48.5) < 0.05  # quoted below
    assert abs(o["LDL-C fade and k 0.59 together"] - 12.3) < 0.05  # quoted below

# %%
plot = OAT.iloc[1:-1].copy()  # every change, without case A and the alternative
plot = plot.reindex(plot["stop change (points)"].abs().sort_values().index)  # smallest change at the bottom
fig, ax = plt.subplots(figsize=(6.5, 4.0))  # one chart
y = np.arange(len(plot))  # one row per change
ax.hlines(y, BASE[0], plot["stop (%)"], color=TEAL, lw=1.0)  # line from case A's stop chance
ax.plot(plot["stop (%)"], y, "o", color=TEAL, ms=6)  # stop chance with the change
ax.hlines(y, BASE[1], plot["win by the end (%)"], color=GOLD, lw=1.0)  # line from case A's win chance
ax.plot(plot["win by the end (%)"], y, "D", color=GOLD, ms=5)  # win chance with the change
ax.axvline(BASE[0], color=TEAL, ls="--", lw=0.8)  # case A stop
ax.axvline(BASE[1], color=GOLD, ls="--", lw=0.8)  # case A win
ax.axvline(100 * ALT["p_stop_interim"], color=PLUM, ls=":", lw=1.0)  # the alternative's stop chance
ax.text(100 * ALT["p_stop_interim"] + 0.8, len(plot) - 0.4, "Alternative\nstop 11.9%", color=PLUM, fontsize=7)  # label
ax.text(BASE[0], len(plot) - 0.1, f"Case A stop {BASE[0]:.1f}%", color=TEAL, fontsize=7.5, ha="center")  # label
ax.text(BASE[1], len(plot) + 0.35, f"Case A win {BASE[1]:.1f}%", color="#7A6F45", fontsize=7.5, ha="center")  # label
ax.set_yticks(y)  # one tick per change
ax.set_yticklabels([f"{lab}{' (v03)' if src != 'v04' else ''}" for lab, src in zip(plot["change from case A"], plot["computed in"])], fontsize=7.5)  # change labels
ax.set_xlim(0, 100)  # x range
ax.set_ylim(-0.6, len(plot) + 0.7)  # y range
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.set_xlabel("Chance (%): stop for efficacy (teal dots), win by the end (gold diamonds)")  # x axis
fig.savefig(FIG_DIR / "fig01_one_at_a_time.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_one_at_a_time.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Two numbers carry case A: the full statin benefit per mmol/L (k = 1) and LDL-C lowering held at 36.5%.
# Teal dots: chance of a stop for efficacy at the interim with one change from case A; gold diamonds: chance of a
# MACE-4 win by the end. Lines run from case A's values (dashed lines). Rows marked (v03) quote v03's run of the same
# change (same worlds and noise). Dotted plum line: the measured alternative's stop chance (11.9%). Modelled. Source:
# steps 04-11; v03 scenario report.
#
# **What it shows.**
#
# - **k is the largest single number.** The benefit that newer add-on drugs delivered (k = 0.59) cuts the stop chance
#   from 68.9% to 30.7% (step 07).
# - **LDL-C lowering is second.** BROADWAY's fade in everyone randomized cuts it to 38.7% (step 04).
# - **Together they account for almost the whole gap.** Fade and k = 0.59 together give 12.3%, close to the measured
#   alternative's 11.9%; the win chance falls to 43.2% (alternative 39.3%).
# - **Lipid worth is third.** The apoB-centred worth alone gives 48.5% (step 05).
# - **Three choices hardly matter:** the MACE-3 rule, the event counts and the bars move the stop chance by 1.5 points
#   or less (steps 01, 09, 10).
# - **Two of case A's choices are cautious.** Using BROADWAY's MACE result as a weight raises the stop chance to
#   72.3% (step 08); building the effect as v03 does (CTT values from day 0) raises it to 73.9% (step 06).
#
# **What Section 2 showed.** The 57-point gap between case A and the measured alternative is almost all in two
# numbers: how much of the statin benefit obicetrapib delivers per mmol/L, and how long its LDL-C lowering lasts in
# everyone randomized.

# %%
bw = o["BROADWAY's MACE result used as a weight"]  # case A with BROADWAY's weight
print(f"BROADWAY weight: {bw:.1f}% (+{bw - BASE[0]:.1f} points); effect built as in v03: {o['Effect built as in v03 (CTT by year, benefit from day 0)']:.1f}%")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(bw - 72.3) < 0.05 and abs(o["Effect built as in v03 (CTT by year, benefit from day 0)"] - 73.9) < 0.05  # quoted above
    assert max(abs(o[r] - BASE[0]) for r in ["MACE-3 from the six-trial log ratio (1.23 ± 0.16)", "Event counts drawn as in v03 (median 1,210)", "MACE-3 bar and correlation as in v03"]) <= 1.5  # quoted above

# %% [markdown]
# ## Section 3. What would settle it
#
# **The question.** Which future data would show whether case A or the measured alternative is closer to the truth?
#
# 1. **LDL-C and apoB over time in PREVAIL**, in everyone randomized, and the share of patients still on the drug.
#    If LDL-C stays about 35% lower at year 3, case A's number 1 holds; if it is near 24%, BROADWAY's fade does.
# 2. **The interim result itself.** A stop for efficacy is far more likely under case A (68.9%) than under the measured
#    alternative (11.9%). Both are on record and will be scored with the same Brier score (step 15).
# 3. **The HR, if the trial stops or ends.** Case A expects a true MACE-4 HR near 0.80; the alternative near 0.92.
# 4. **Any new add-on or CETP outcome trial** adds a point to step 07's chart and moves k.
#
# **What Section 3 showed.** PREVAIL's own lipid data over time would settle the second-largest dispute; the interim
# decision will test the two views directly.

# %% [markdown]
# ### What step 14 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("one_at_a_time_stop_pct", dict(zip(OAT["change from case A"], OAT["stop (%)"].round(2))), "stop chance (%) with one change from case A", "modelled", "Step 14; v03 for three rows", "not applicable"),
    ("one_at_a_time_win_pct", dict(zip(OAT["change from case A"], OAT["win by the end (%)"].round(2))), "win chance (%) with one change from case A", "modelled", "Step 14; v03 for three rows", "not applicable"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per result
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text
rows["alternative"] = rows["alternative"].map(json.dumps)  # the alternative's value as JSON text
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str)  # earlier rows
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 14 showed.** Case A's 68.9% rests on two numbers: k = 1 (replaced by 0.59: 30.7%) and LDL-C lowering
# held at 36.5% (replaced by BROADWAY's fade: 38.7%). Both together give 12.3%, close to the measured alternative's
# 11.9%. Two of case A's choices are cautious: using BROADWAY's MACE result or building the effect from day 0 would
# raise it.
