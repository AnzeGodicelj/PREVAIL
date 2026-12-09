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
# # PREVAIL step 14: The alternative scenarios, and why each is judged less likely than the base case
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** What each alternative scenario does to the base case's 68.9%, which inputs carry the gap to
# the measured-inputs scenario's 11.9%, and why the base case judges each scenario less likely.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** The base case and the measured-inputs scenario use the same model and give very different answers. This step changes one input at a time, from the base case's value to the scenario's, to find which inputs make the difference.
#
# **Words used here** (see also step 00, Section 4): sensitivity analysis (changing one input and watching the output), percentage points (the difference between two percentages: from 68.9% to 30.7% is 38.2 points).
#
# **Python used here** (step 00, Section 3 has the basics): a dictionary of settings; `{**BASE_CASE, "k": [0.59, 0.20]}` means "all of the base case's settings, with k replaced".
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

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
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
ALT = json.loads(Path("inputs/v03_results_main.json").read_text())  # results of the measured-inputs scenario (v03)
V03_TABLE = pd.read_csv("inputs/v03_table_scenario_a_one_at_a_time.csv").rename(columns={"change from case A": "change from the base case"})  # v03's one-at-a-time table from the base case
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 14. The base case against the measured-inputs scenario, one number at a time
#
# **The question.** If we replace one of the base case's numbers with the measured-inputs scenario's value and keep all the
# others, how far does the forecast move?

# %% [markdown]
# ## Section 1. The forecast as a function of its inputs
#
# **Why it matters.** It shows which numbers carry the base case. A number that moves the forecast little needs little debate.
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
G["r3"] = rng.standard_normal(N)  # Normal draw for the scenario's MACE-3 ratio
u_gap = np.random.default_rng(SEED + 9).random(N)  # uniform draw for the MACE-3 gap
D4I, D4F, D3I = VALUE["d4_interim"], VALUE["d4_final"], VALUE["d3_interim"]  # event counts (step 01)
mix = {"year 1": np.array(VALUE["mix_year1"]), "year 2": np.array(VALUE["mix_later"]), "year 3 on": np.array(VALUE["mix_later"])}  # event mix (step 03)
rr_col = {"year 1": "rr_year1", "year 2": "rr_year2", "year 3 on": "rr_year3on"}  # rate-ratio column by period (step 06)
b_period = {p: float(np.sum(mix[p] / mix[p].sum() * np.log(VALUE["rr_by_type"][rr_col[p]]))) for p in mix}  # mixed log RR per mmol/L
share_int = np.array(VALUE["share_interim_by_half_year"])  # share of interim events by half-year (step 06)
share_add = (np.array(VALUE["share_final_by_half_year"]) * D4F - share_int * D4I) / (D4F - D4I)  # share of the added events
BW_LOG_HR, BW_SE = VALUE["broadway_log_hr"]  # BROADWAY's MACE-4 log HR and SE (step 07)
BW_PRED_K1 = BW_LOG_HR / VALUE["k_broadway_implied"][0]  # predicted BROADWAY log HR at k = 1, the base case (step 07)
BASE_CASE = dict(ldl_path=VALUE["ldl_fall_pct_by_half_year"], k=VALUE["k"], worth=VALUE["lipid_worth"], mace3="gap",
              broadway=VALUE["use_broadway_weight"])  # the base case's settings for the numbers that step 14 changes


def run_case(o):  # step 11's forecast for settings o; returns stop %, win %, median true HR (drug works)
    mmol = np.array(o["ldl_path"]) / 100 * VALUE["baseline_ldl_mgdl"] / VALUE["mgdl_per_mmol"]  # LDL-C fall by half-year, mmol/L
    log_hr_half = np.array([0.0 if (h + 1) in VALUE["no_benefit_half_years"] else mmol[h] * b_period[p]
                            for h, p in enumerate(VALUE["half_year_period"])])  # log HR of each half-year at k = 1, worth = 1
    works = U["null"] >= VALUE["p_no_benefit"]  # the drug works in 90% of worlds
    k = np.clip(o["k"][0] + o["k"][1] * G["k"], 0, None)  # delivered share of the statin benefit
    worth = np.clip(o["worth"][0] + o["worth"][1] * stats.norm.ppf(U["m"]), 0.0, 1.0)  # lipid worth (a fixed 1.0 in the base case)
    l4_int = k * worth * np.sum(share_int * log_hr_half)  # true interim MACE-4 log HR
    l4_add = k * worth * np.sum(share_add * log_hr_half)  # true log HR of the added events
    if o["mace3"] == "gap":  # the base case: MACE-3 HR = MACE-4 HR minus 0.01-0.07
        gap_lo, gap_hi = VALUE["mace3_gap"]  # gap range
        l3_int = np.log(np.clip(np.exp(l4_int) - (gap_lo + (gap_hi - gap_lo) * u_gap), VALUE["mace3_hr_floor"], None))  # MACE-3 log HR
    else:  # the scenario: ln HR3 = r x ln HR4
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


BASE = run_case(BASE_CASE)  # the base case
print(f"Base case: stop {BASE[0]:.1f}%, win {BASE[1]:.1f}%, median true HR {BASE[2]:.3f}")  # the same as step 11
if CHECK:  # stop if a quoted number moves
    assert abs(BASE[0] / 100 - VALUE["p_stop_interim"]) < 1e-4 and abs(BASE[1] / 100 - VALUE["p_win_by_full_analysis"]) < 1e-4  # same as step 11

# %% [markdown]
# **What Section 1 showed.** `run_case` reproduces step 11 exactly (68.9% and 87.2%), so it can measure one change at
# a time.

# %% [markdown]
# ## Section 2. One number at a time
#
# **What we do.** Each row changes one of the base case's numbers to the measured-inputs scenario's value (or, for BROADWAY,
# switches the weight on). Five rows run here. Four changes need the scenario's own effect build or accrual model,
# which lives in v03; for those we quote v03's run of the same change (`inputs/v03_table_scenario_a_one_at_a_time.csv`,
# same worlds and noise).

# %%
CHANGES = [  # label, change from the base case, step that argues the number
    ("LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)", {"ldl_path": VALUE["ldl_fall_pct_by_half_year_bw_fade"]}, "04"),
    ("Benefit per mmol/L as add-on drugs delivered (k 0.59 ± 0.20)", {"k": json.loads(LEDGER.set_index("name").alternative["k"])}, "07"),
    ("Lipid worth centred on apoB (0.78 ± 0.15)", {"worth": json.loads(LEDGER.set_index("name").alternative["lipid_worth"])}, "05"),
    ("MACE-3 from the six-trial log ratio (1.23 ± 0.16)", {"mace3": "ratio"}, "09"),
    ("BROADWAY's MACE result used as a weight", {"broadway": True}, "08"),
    ("LDL-C fade and k 0.59 together", {"ldl_path": VALUE["ldl_fall_pct_by_half_year_bw_fade"], "k": json.loads(LEDGER.set_index("name").alternative["k"])}, "04, 07"),
]
rows_out = [{"change from the base case": "None: the base case", "stop (%)": BASE[0], "win by the end (%)": BASE[1], "median true MACE-4 HR": BASE[2], "step": "11", "computed in": "this step"}]  # first row
for label, change, step in CHANGES:  # one change at a time
    st, wn, hr = run_case({**BASE_CASE, **change})  # run with this change
    rows_out.append({"change from the base case": label, "stop (%)": st, "win by the end (%)": wn, "median true MACE-4 HR": hr, "step": step, "computed in": "this step"})  # row
V03_ROWS = {"Effect built as in v02 (CTT web appendix, benefit from day 0)": ("Effect built as in v03 (CTT by year, benefit from day 0)", "06"),
            "Event counts from the v02 accrual model": ("Event counts drawn as in v03 (median 1,210)", "01"),
            "Bars and correlation as in v02": ("MACE-3 bar and correlation as in v03", "10")}  # rows that need v03's machinery
for v03_label, (label, step) in V03_ROWS.items():  # quote v03's run
    r = V03_TABLE.set_index("change from the base case").loc[v03_label]  # v03's result
    rows_out.append({"change from the base case": label, "stop (%)": r["stop (%)"], "win by the end (%)": r["win by the end (%)"], "median true MACE-4 HR": r["median true MACE-4 HR"], "step": step, "computed in": "v03 (quoted)"})  # row
rows_out.append({"change from the base case": "All of them: the measured-inputs scenario (v03)", "stop (%)": 100 * ALT["p_stop_interim"], "win by the end (%)": 100 * ALT["p_win_by_full_analysis"],
                 "median true MACE-4 HR": ALT["true_hr4_interim_all_worlds_pct"]["50"], "step": "v03", "computed in": "v03 (quoted)"})  # the scenario itself
OAT = pd.DataFrame(rows_out)  # the one-at-a-time table
OAT["stop change (points)"] = OAT["stop (%)"] - BASE[0]  # change from the base case
display(OAT.round({"stop (%)": 1, "win by the end (%)": 1, "median true MACE-4 HR": 3, "stop change (points)": 1}))  # show it
OAT.round(2).to_csv("outputs/table_one_at_a_time_from_base_case.csv", index=False)  # save it for the reader
o = OAT.set_index("change from the base case")["stop (%)"]  # stop chance by row
v03 = V03_TABLE.set_index("change from the base case")["stop (%)"]  # v03's numbers for the same changes
if CHECK:  # stop if a quoted number moves
    for mine, theirs in [("LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)", "LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)"),
                         ("Benefit per mmol/L as add-on drugs delivered (k 0.59 ± 0.20)", "Benefit per mmol/L as add-on drugs delivered (k 0.59 +/- 0.20)"),
                         ("Lipid worth centred on apoB (0.78 ± 0.15)", "Lipid worth centred on apoB (0.78 +/- 0.15)"),
                         ("MACE-3 from the six-trial log ratio (1.23 ± 0.16)", "MACE-3 from the six-trial ratio"),
                         ("LDL-C fade and k 0.59 together", "LDL-C fade and k 0.59 together")]:  # rows computed both here and in v03
        assert abs(o[mine] - v03[theirs]) < 0.15, (mine, o[mine], v03[theirs])  # this step reproduces v03's run of the same change
    assert abs(o["Benefit per mmol/L as add-on drugs delivered (k 0.59 ± 0.20)"] - 30.7) < 0.05  # quoted below
    assert abs(o["LDL-C fades as in BROADWAY (30.9%, 29.2%, then 24.0%)"] - 38.7) < 0.05  # quoted below
    assert abs(o["Lipid worth centred on apoB (0.78 ± 0.15)"] - 48.5) < 0.05  # quoted below
    assert abs(o["LDL-C fade and k 0.59 together"] - 12.3) < 0.05  # quoted below

# %%
plot = OAT.iloc[1:-1].copy()  # every change, without the base case and the scenario
plot = plot.reindex(plot["stop change (points)"].abs().sort_values().index)  # smallest change at the bottom
fig, ax = plt.subplots(figsize=(6.5, 4.0))  # one chart
y = np.arange(len(plot))  # one row per change
ax.axvline(BASE[0], color=GOLD, lw=2.0)  # the base case's stop chance
ax.axvline(100 * ALT["p_stop_interim"], color=NOTE, ls="--", lw=1.2)  # the scenario's stop chance
ax.hlines(y, BASE[0], plot["stop (%)"], color=INK, lw=1.0)  # line from the base case's stop chance
ax.plot(plot["stop (%)"], y, "o", color=INK, ms=7, mec="white", mew=1.0, label="Stop for efficacy at the interim")  # stop chance with the change
ax.plot(plot["win by the end (%)"], y, "D", color=INK, mfc="white", mew=1.2, ms=6, label="MACE-4 win by the full analysis")  # win chance with the change
ax.text(BASE[0] + 0.8, len(plot) - 0.35, f"Base case stop {BASE[0]:.1f}%", fontsize=8, color=INK)  # label
ax.text(100 * ALT["p_stop_interim"] + 0.8, len(plot) - 0.35, f"Scenario stop {100 * ALT['p_stop_interim']:.1f}%", fontsize=8, color=NOTE)  # label
ax.set_yticks(y)  # one tick per change
ax.set_yticklabels([f"{lab} (v03)" if src.startswith("v03") else lab for lab, src in zip(plot["change from the base case"], plot["computed in"])])  # change labels
ax.set_xlim(0, 100)  # x range
ax.set_ylim(-0.6, len(plot) + 0.1)  # y range
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.13), ncol=2)  # which mark is which, below the axis
ax.set_xlabel("Chance (%) with one change from the base case")  # x axis
ax.set_title("Two numbers carry the base case: the benefit per mmol/L (k) and how long LDL-C lowering lasts")  # takeaway
fig.savefig(FIG_DIR / "fig01_one_at_a_time.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_one_at_a_time.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Two numbers carry the base case: the full statin benefit per mmol/L (k = 1) and LDL-C lowering held at 36.5%.
# Filled dots: chance of a stop for efficacy at the interim with one change from the base case (lines run from the base case's
# value); open diamonds: chance of a MACE-4 win by the full analysis with the same change. Gold line: the base case's stop
# chance (68.9%); dashed dark grey line: the measured-inputs scenario's (11.9%). Rows marked (v03) quote v03's run of the
# same change (same worlds and noise). Modelled. Source: steps 04-11; v03 scenario report.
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
# - **Two of the base case's choices are cautious.** Using BROADWAY's MACE result as a weight raises the stop chance to
#   72.3% (step 08); building the effect as v03 does (CTT values from day 0) raises it to 73.9% (step 06).
#
# **What Section 2 showed.** The 57-point gap between the base case and the measured-inputs scenario is almost all in two
# numbers: how much of the statin benefit obicetrapib delivers per mmol/L, and how long its LDL-C lowering lasts in
# everyone randomized.

# %%
bw = o["BROADWAY's MACE result used as a weight"]  # the base case with BROADWAY's weight
print(f"BROADWAY weight: {bw:.1f}% (+{bw - BASE[0]:.1f} points); effect built as in v03: {o['Effect built as in v03 (CTT by year, benefit from day 0)']:.1f}%")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(bw - 72.3) < 0.05 and abs(o["Effect built as in v03 (CTT by year, benefit from day 0)"] - 73.9) < 0.05  # quoted above
    assert max(abs(o[r] - BASE[0]) for r in ["MACE-3 from the six-trial log ratio (1.23 ± 0.16)", "Event counts drawn as in v03 (median 1,210)", "MACE-3 bar and correlation as in v03"]) <= 1.5  # quoted above

# %% [markdown]
# ## Section 2b. From the base case to the measured-inputs scenario, one change after another
#
# **The question.** If we switch the base case's numbers to the scenario's one after another, where does the 57-point gap
# go?
#
# **What we do.** We add the changes in order of size: k first, then the LDL-C path, the lipid worth, the MACE-3 log
# ratio and BROADWAY's weight. The last bar is what is left: the three v03 choices that need v03's own machinery
# (effect from day 0, drawn event counts, its MACE-3 bar and correlation), taken as the difference to v03's 11.9%. The
# order changes the size of each bar a little, not the total.

# %%
BRIDGE_STEPS = [("k 0.59 ± 0.20 (step 07)", {"k": json.loads(LEDGER.set_index("name").alternative["k"])}),
                ("+ BROADWAY's LDL-C fade (step 04)", {"ldl_path": VALUE["ldl_fall_pct_by_half_year_bw_fade"]}),
                ("+ apoB-centred worth 0.78 (step 05)", {"worth": json.loads(LEDGER.set_index("name").alternative["lipid_worth"])}),
                ("+ MACE-3 log ratio 1.23 (step 09)", {"mace3": "ratio"}),
                ("+ BROADWAY's MACE result as a weight (step 08)", {"broadway": True})]  # cumulative changes, in order
levels, settings = [BASE[0]], dict(BASE_CASE)  # running stop chance and settings
for label, change in BRIDGE_STEPS:  # add one change at a time
    settings.update(change)  # keep all earlier changes
    levels.append(run_case(settings)[0])  # stop chance with all changes so far
levels.append(100 * ALT["p_stop_interim"])  # the measured-inputs scenario itself
labels = ["Base case"] + [lab for lab, _ in BRIDGE_STEPS] + ["+ other v03 choices (steps 01, 06, 10)", "Measured-inputs scenario (v03)"]  # row names
BRIDGE = pd.DataFrame({"step": labels, "stop (%)": levels[:-1] + [levels[-1], levels[-1]]})  # level after each change
BRIDGE["change (points)"] = BRIDGE["stop (%)"].diff().fillna(0.0)  # size of each change
BRIDGE.loc[len(BRIDGE) - 1, "change (points)"] = 0.0  # the last row is the end point, not a change
display(BRIDGE.round(1))  # show the bridge
print(f"After k and the LDL-C path: {levels[2]:.1f}%; after all five changes: {levels[5]:.1f}%; v03: {levels[-1]:.1f}%")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(levels[1] - 30.7) < 0.05 and abs(levels[2] - 12.3) < 0.05  # quoted below

fig, ax = plt.subplots(figsize=(6.5, 3.6))  # one chart
y = np.arange(len(BRIDGE))  # one row per step
for i, r in BRIDGE.iterrows():  # one bar per row
    if i == 0 or i == len(BRIDGE) - 1:  # the two end points: full bars from zero
        style = dict(color=GOLD) if i == 0 else dict(color="white", ec=NOTE, ls="--", lw=1.2)  # the base case gold, alternative open dashed grey
        ax.barh(i, r["stop (%)"], height=0.6, **style)  # end bar
    else:  # a change: a floating bar from the level before to the level after
        before = BRIDGE["stop (%)"].iloc[i - 1]  # level before this change
        ax.barh(i, r["stop (%)"] - before, left=before, height=0.6, color=NOTE if r["change (points)"] < 0 else TEAL)  # dark grey down, teal up
        ax.plot([before, before], [i - 1.3, i + 0.3], color=GREY, lw=0.8)  # thin connector from the row above
    ax.text(max(r["stop (%)"], BRIDGE["stop (%)"].iloc[max(i - 1, 0)]) + 1.0, i,
            f"{r['stop (%)']:.1f}%" + (f" ({r['change (points)']:+.1f})" if 0 < i < len(BRIDGE) - 1 else ""), va="center", fontsize=8, color=INK)  # value
ax.set_yticks(y)  # one tick per row
ax.set_yticklabels(BRIDGE.step)  # row names
ax.invert_yaxis()  # the base case at the top
ax.set_xlim(0, 85)  # x range
ax.grid(axis="y", visible=False)  # no horizontal gridlines
ax.set_xlabel("Chance of a stop for efficacy at the interim (%)")  # x axis
ax.set_title("Switching k and the LDL-C path takes the base case from 68.9% to 12.3%; the rest nets out")  # takeaway
fig.savefig(FIG_DIR / "fig02_bridge.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_bridge.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** From the base case (gold, 68.9%) to the measured-inputs scenario (open dashed bar, 11.9%), one change after
# another: each floating bar runs from the stop chance before the change to the stop chance after it (dark grey: down;
# teal: up), with the change in points. Changes are cumulative and in the order listed; another order changes each
# bar's size, not the total. The "other v03 choices" bar is the remainder to v03's result. Modelled. Source: steps
# 04-11; v03 results.
#
# **What Section 2b showed.** k and the LDL-C path together remove 56.6 of the 57.0 points. The apoB-centred worth
# lowers the stop chance further, and BROADWAY's weight and v03's other choices raise it back, so the rest nets out.

# %% [markdown]
# ## Section 2c. The stop chance over a grid of the two numbers that matter
#
# **The question.** For which combinations of k and LDL-C lowering is a stop likely?
#
# **What we do.** We run the base case with every combination of mean k from 0.4 to 1.2 (spread 0.25, as in the base case) and
# LDL-C lowering held at 24% to 40% in every half-year, all other numbers as in the base case. Each cell is one run of 200,000
# worlds.

# %%
K_GRID = np.round(np.arange(0.4, 1.21, 0.1), 2)  # mean k values
LDL_GRID = [24.0, 27.0, 30.0, 33.0, 36.5, 40.0]  # LDL-C lowering held for the whole trial, %
HEAT = pd.DataFrame(index=LDL_GRID, columns=K_GRID, dtype=float)  # stop chance by LDL-C (rows) and k (columns)
for ldl in LDL_GRID:  # each LDL-C value
    for kk in K_GRID:  # each mean k
        HEAT.loc[ldl, kk] = run_case({**BASE_CASE, "ldl_path": [ldl] * len(VALUE["ldl_fall_pct_by_half_year"]), "k": [float(kk), VALUE["k"][1]]})[0]  # stop chance, %
display(HEAT.round(1))  # show the grid
HEAT.round(2).to_csv("outputs/table_stop_by_k_and_ldl.csv")  # save it for the reader
if CHECK:  # stop if a quoted number moves
    assert abs(HEAT.loc[36.5, 1.0] - BASE[0]) < 1e-6  # the base case cell equals step 11
    assert 50 < HEAT.loc[24.0, 1.2] < 52 and HEAT.loc[24.0, 1.1] < 50 and abs(HEAT.loc[40.0, 0.6] - 38.5) < 0.05  # quoted below
    assert HEAT.loc[33.0, 0.9] > 50 and HEAT.loc[30.0, 1.0] > 50 and HEAT.loc[30.0, 0.9] < 50  # quoted below

from matplotlib.colors import LinearSegmentedColormap  # build a one-hue colour ramp
from matplotlib.patches import Rectangle  # outlines for marked cells
ramp = LinearSegmentedColormap.from_list("teal_ramp", ["#F4F8F6", TEAL, "#1E453B"])  # light to dark teal: one hue for magnitude
fig, ax = plt.subplots(figsize=(6.5, 3.8))  # one chart
im = ax.imshow(HEAT.values.astype(float), cmap=ramp, vmin=0, vmax=100, aspect="auto", origin="lower")  # the grid, low LDL-C at the bottom
for i, ldl in enumerate(LDL_GRID):  # print every value
    for j, kk in enumerate(K_GRID):  # (54 cells)
        v = HEAT.loc[ldl, kk]  # stop chance
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 55 else INK)  # value, readable on its cell
j_a, i_a = list(K_GRID).index(1.0), LDL_GRID.index(36.5)  # the base case's cell
ax.add_patch(Rectangle((j_a - 0.5, i_a - 0.5), 1, 1, fill=False, ec="white", lw=4.5))  # white ring, so the gold outline shows on dark cells
ax.add_patch(Rectangle((j_a - 0.5, i_a - 0.5), 1, 1, fill=False, ec=GOLD, lw=2.5))  # the base case
j_alt = list(K_GRID).index(0.6)  # the scenario's k (0.59) rounds to 0.6
ax.add_patch(Rectangle((j_alt - 0.5, -0.5), 1, 2, fill=False, ec=NOTE, lw=1.6, ls="--"))  # the scenario's region: k 0.6, LDL-C 24-27%
ax.text(-0.5, -1.45, "Gold outline: the base case (k 1.0, 36.5%).   Dashed outline: near the measured-inputs scenario (k 0.59, LDL-C 24-30%).",
        fontsize=8, color=INK, va="top")  # key for the two outlines, under the x axis label
ax.set_xticks(range(len(K_GRID)))  # one tick per k
ax.set_xticklabels([f"{kk:.1f}" for kk in K_GRID])  # k values
ax.set_yticks(range(len(LDL_GRID)))  # one tick per LDL-C value
ax.set_yticklabels([f"{v:g}%" for v in LDL_GRID])  # LDL-C values
ax.grid(False)  # no gridlines on a heat map
ax.set_xlabel("Mean share of the statin benefit per mmol/L (k)", labelpad=2)  # x axis
ax.set_ylabel("LDL-C lowering held\nfor the whole trial")  # y axis
cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)  # colour key
cbar.set_label("Chance of a stop (%)")  # its label
cbar.set_ticks([0, 25, 50, 75, 100])  # its ticks
ax.set_title("A stop is likely only when both k and LDL-C lowering are high")  # takeaway
fig.savefig(FIG_DIR / "fig03_stop_by_k_and_ldl.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig03_stop_by_k_and_ldl.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 3.** The chance of a stop for efficacy at the interim (%) for each combination of mean k (spread 0.25) and
# LDL-C lowering held for the whole trial; every other number as in the base case. Gold outline: the base case (k 1.0, 36.5%; 68.9%).
# Dashed dark grey outline: near the measured-inputs scenario's k (0.59) and later LDL-C (24-30%); the scenario itself
# also differs in its LDL-C path and other numbers. Each cell: one run of 200,000 worlds. Modelled. Source: steps
# 01-11.
#
# **What it shows.** A stop is more likely than not only in the upper-right of the grid: for example k 0.9 with 33% or
# more, or k 1.0 with 30% or more. With k at the add-on drugs' 0.6, even 40% LDL-C lowering gives only 38%; with
# LDL-C at BROADWAY's 24%, only k 1.2 gives an even chance (52%).
#
# **What Section 2c showed.** The two disputed numbers must both be near the base case's values for a stop to be likely.

# %% [markdown]
# ## Section 3. Why each alternative scenario is judged less likely
#
# **The question.** The base case is the forecast. For each alternative scenario: why does the base case not use it,
# and how good is that reason?
#
# **Why it matters.** A base case is only as credible as the reasons for setting the alternatives aside. Where a
# reason is weak, the reader should know, because that is where the forecast is most exposed.
#
# **What we do.** We take every scenario of Section 2 and add three things: the argument for judging it less likely
# than the base case, what speaks for the scenario, and a rating of the argument.
#
# - **Strong:** the scenario conflicts with direct evidence.
# - **Moderate:** there is measured evidence on both sides.
# - **Weak:** the evidence held in this project leans toward the scenario. The base case keeps its value as a working
#   assumption (user decision of 8 and 9 December 2026), not because the evidence favours it.
# - **Not needed:** the scenario moves the stop chance by less than 5 points, or raises it.

# %%
ARGUMENTS = {  # start of the scenario's label in Section 2 -> (why judged less likely, what speaks for the scenario, rating)
    "Benefit per mmol/L": ("The five add-on trials may understate k: FOURIER and VESALIUS-CV use the week-48 LDL-C difference; CLEAR Outcomes, with a time-averaged difference, gives 1.01. CTT found the same benefit per mmol/L in every patient group.",
                           "Pooled, the five trials give a new add-on drug about 1 chance in 30 of k at or above 1.0 (step 16). REVEAL gives 0.66. No trial or patient feature explains the shortfall (step 18).", "weak"),
    "LDL-C fades": ("BROADWAY's 24% at day 365 is for everyone randomized with missing values imputed; patients on the drug kept 35-37%; stopping the drug explains a fall only to 31%. The company's pooled figure is 35-40%.",
                    "36.5% needs at least 91% of patients on the drug for the whole trial; BROADWAY had 88.9% after one year, and 24.7% in patients starting at 100 mg/dL or more (step 04).", "weak"),
    "Lipid worth": ("The statin evidence is written in LDL-C; non-HDL-C gives a worth above 1.0; achieved LDL-C predicted events in the pooled obicetrapib trials.",
                    "CETP genetics follow apoB, and apoB fell 0.57 times as much as LDL-C (step 05).", "moderate"),
    "LDL-C fade and k": ("Needs both the k scenario and the LDL-C scenario to hold.", "The two scenarios rest on separate evidence, so one does not make the other less likely.", "weak"),
    "MACE-3 from": ("The two rules for the MACE-3 effect give nearly the same answer.", "-", "not needed"),
    "BROADWAY's MACE": ("The base case leaves out BROADWAY's 114 events as too few. Using them raises the stop chance, so leaving them out is the cautious choice.", "-", "not needed"),
    "Effect built as in v03": ("Benefit from day 0 raises the stop chance; the base case's 6-month delay is the cautious choice.", "-", "not needed"),
    "Event counts": ("The base case's fixed counts and the drawn counts give nearly the same answer.", "-", "not needed"),
    "MACE-3 bar": ("The two sets of bars give nearly the same answer.", "-", "not needed"),
    "All of them": ("Almost all of its gap to the base case comes from the k and LDL-C scenarios (Section 2b); see those rows.", "It uses measured values throughout.", "weak"),
}
rows_arg = []  # one row per alternative scenario
for row in OAT.iloc[1:].itertuples():  # every row of Section 2 except the base case
    label = row[1]  # the scenario's label
    key = next(k for k in sorted(ARGUMENTS, key=len, reverse=True) if label.startswith(k))  # its entry above (longest match first)
    why, for_it, rating = ARGUMENTS[key]  # the three texts
    rows_arg.append({"alternative scenario": label, "stop (%)": round(row[2], 1), "change (points)": round(row[2] - BASE[0], 1),
                     "why the base case judges it less likely": why, "what speaks for the scenario": for_it, "argument": rating})  # one row
SCENARIOS = pd.DataFrame(rows_arg).sort_values("stop (%)").reset_index(drop=True)  # lowest stop chance first
SCENARIOS.to_csv("outputs/table_alternative_scenarios.csv", index=False)  # save it for the reader
with pd.option_context("display.max_colwidth", None):  # show the full texts
    display(SCENARIOS)  # the scenario table
material = SCENARIOS[SCENARIOS["change (points)"] <= -5]  # scenarios that lower the stop chance by 5 points or more
print(f"{len(SCENARIOS)} alternative scenarios; {len(material)} lower the stop chance by 5 points or more; of those, the argument is weak for {(material.argument == 'weak').sum()} and moderate for {(material.argument == 'moderate').sum()}")  # the count
if CHECK:  # stop if a quoted count moves
    assert len(SCENARIOS) == 10 and len(material) == 5 and (material.argument == "weak").sum() == 4 and (material.argument == "moderate").sum() == 1, (len(SCENARIOS), len(material))  # quoted below
    assert set(SCENARIOS.argument[SCENARIOS["change (points)"] > -5]) == {"not needed"}, "small or favourable scenarios need no argument"  # the rating rule
    assert abs(HEAT.loc[30.0, 1.0] - 54.6) < 0.05 and abs(HEAT.loc[36.5, 0.6] - 32.9) < 0.05, "grid values quoted below: 54.6% and 32.9%"  # quoted below

# %% [markdown]
# **What it shows.** Of the ten alternative scenarios, five lower the stop chance by 5 points or more. They are built
# from three inputs: k, the LDL-C path and the lipid worth. For the lipid worth the argument is moderate. For k and
# for the LDL-C path it is weak: the evidence held in this project leans toward the scenario's value. The other five
# scenarios move the answer by little or raise it, so the base case does not depend on rejecting them.
#
# **What this means for the base case.** It is the forecast because it has been fixed as the working assumption, not
# because the evidence makes its two key inputs the most likely values. A reader who weighs the evidence in steps 04
# and 07 as this project found it would put the stop chance between the base case and the measured-inputs scenario.
# The grid of Section 2c gives the stop chance for any pair of values: for example 54.6% with k = 1.0 and LDL-C
# lowering of 30%, and 32.9% with k = 0.6 and 36.5%.
#
# **What Section 3 showed.** The base case can set five of the ten alternative scenarios aside without argument. For
# the lipid worth the argument is moderate. For k and the LDL-C path, which carry almost the whole gap, it is weak.

# %% [markdown]
# ## Section 4. What would settle it
#
# **The question.** Which future data would show whether the base case or the measured-inputs scenario is closer to the truth?
#
# 1. **LDL-C and apoB over time in PREVAIL**, in everyone randomized, and the share of patients still on the drug.
#    If LDL-C stays about 35% lower at year 3, the base case's number 1 holds; if it is near 24%, BROADWAY's fade does.
# 2. **The interim result itself.** A stop for efficacy is far more likely under the base case (68.9%) than under the measured
#    alternative (11.9%). Both are on record and will be scored with the same Brier score (step 15).
# 3. **The HR, if the trial stops or ends.** The base case expects a true MACE-4 HR near 0.80; the scenario near 0.92.
# 4. **Any new add-on or CETP outcome trial** adds a point to step 07's chart and moves k.
#
# **What Section 4 showed.** PREVAIL's own lipid data over time would settle the second-largest dispute; the interim
# decision will test the two views directly.

# %% [markdown]
# ### Check yourself
#
# 1. Which two inputs carry almost the whole gap between the forecasts?
#
# <details><summary>Answer</summary>
#
# k (the share of the statin benefit delivered) and the path of LDL-C lowering over time. Changing k alone gives 30.7%; changing both gives 12.3%, close to the scenario's 11.9%.
#
# </details>
#
# 2. Read the grid (Figure 3): what is the stop chance with k = 0.6 and LDL-C lowering held at 40%?
#
# <details><summary>Answer</summary>
#
# About 38%. A high LDL-C fall cannot make up for a low k.
#
# </details>
#
# ### Try one change
#
# **Predict:** with k halfway between the base case and the measured-inputs scenario (0.8) and everything else as in the base case, is a stop more or less likely than not? The next cell runs the model with that one change.

# %%
k_middle = run_case({**BASE_CASE, "k": [0.8, VALUE["k"][1]]})  # the base case with a mean k of 0.8 and the same spread
print(f"Mean k 0.8: stop {k_middle[0]:.1f}%, win by the full analysis {k_middle[1]:.1f}% (the base case: {BASE[0]:.1f}% and {BASE[1]:.1f}%)")  # the changed forecast
if CHECK:  # stop if a number quoted in the answer moves
    assert abs(k_middle[0] - 51.8) < 0.05, "51.8% at a mean k of 0.8"  # quoted in the answer

# %% [markdown]
# **Answer.** Close to an even chance: 51.8%. The stop chance falls steeply between k = 1.0 and k = 0.6, which is why k is the first thing to settle.

# %% [markdown]
# ### What step 14 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("one_at_a_time_stop_pct", dict(zip(OAT["change from the base case"], OAT["stop (%)"].round(2))), "stop chance (%) with one change from the base case", "modelled", "Step 14; v03 for three rows", "not applicable"),
    ("one_at_a_time_win_pct", dict(zip(OAT["change from the base case"], OAT["win by the end (%)"].round(2))), "win chance (%) with one change from the base case", "modelled", "Step 14; v03 for three rows", "not applicable"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per result
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text
rows["alternative"] = rows["alternative"].map(json.dumps)  # the scenario's value as JSON text
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str)  # earlier rows
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 14 showed.** The base case's 68.9% rests on two numbers: k = 1 (replaced by 0.59: 30.7%) and LDL-C lowering
# held at 36.5% (replaced by BROADWAY's fade: 38.7%). Both together give 12.3%, close to the measured-inputs scenario's
# 11.9%. Two of the base case's choices are cautious: using BROADWAY's MACE result or building the effect from day 0 would
# raise it.
