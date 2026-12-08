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
# # PREVAIL step 14: Sensitivity to the method
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How much the two main chances move when one assumption changes at a time.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("14", globals())  # run steps 01 to 13 silently, once per kernel
THIS_STEP = "14"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 14. Sensitivity to the method
#
# **The question.** How much the two main chances move when one assumption changes at a time.

# %% [markdown]
# ## Section 11. Do the results hold? Sensitivity to the method
#
# **The question.** How much do the two main chances move if we change one assumption at a time?
#
# **Why it matters.** Several inputs are modelling choices. A reader must see which choices matter and which do not.
#
# **What we do.** We re-run the forecast with the same random draws and change one setting each time: the boundary
# rules, the event rate after year 1, the delivery factor k, the lipid worth, the lag, the chance of no benefit and the
# LDL-C fall after year 1. Using the same draws removes Monte Carlo noise from the differences.
#
# **Toy example: a one-at-a-time sensitivity.** A forecast is 20%. Setting k to 1 gives 45%; setting MACE-3's bar to
# p < 0.01 gives 15%. k moves the answer by 25 points, the MACE-3 bar by 5. You learn which question to research first.

# %%
print("Toy: changes of +25 and -5 points rank k before the MACE-3 bar.")  # toy result
show_source("src_deck_ldl_35_40.png", "NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 3 "
            "(LDL-C lowering of obicetrapib monotherapy, pooled BROOKLYN, TANDEM and BROADWAY; box and footnote joined). "
            "Company statement; used for the upper LDL-C scenario.")  # screenshot
CAL_NOLAG = calibrate_k(lag=False)  # k recalibrated on the five add-on trials without the lag
SENS = [("Main forecast", {}),
        ("MACE-4 bar p < 0.01 one-sided", {"rule4": "p01_one_sided"}),
        ("MACE-4 bar O'Brien-Fleming-type", {"rule4": "obrien_fleming"}),
        ("MACE-4 bar Haybittle-Peto (p < 0.001)", {"rule4": "haybittle_peto"}),
        ("MACE-3 bar p < 0.01 two-sided", {"rule3": "p01_two_sided"}),
        ("MACE-3 bar p < 0.05 two-sided", {"rule3": "p05_two_sided"}),
        ("Later event rate 3.0 (fewer events)", {"lam2_lo": 0.030, "lam2_hi": 0.030}),
        ("Later event rate 4.2 (more events)", {"lam2_lo": 0.042, "lam2_hi": 0.042}),
        ("k = 1.0 (full statin benefit)", {"k_mean": 1.0, "k_sd": 0.0}),
        ("k = 0.5", {"k_mean": 0.5, "k_sd": 0.0}),
        ("Lipid worth = apoB reading (0.71)", {"worth_mean": M_LOW, "worth_sd": 0.0}),
        ("Lipid worth = LDL-C at face value (1.0)", {"worth_mean": 1.0, "worth_sd": 0.0}),
        ("Lipid worth even 0.71-1.00 (v01)", {"worth": "uniform"}),
        ("No lag (year 1 like year 2; k recalibrated)", {"lag": False, "k_mean": CAL_NOLAG["mean"], "k_sd": CAL_NOLAG["sd"]}),
        ("CTT later years = year 1-2 (v01; k recalibrated)", {"ctt_table": "v01", "k_mean": CAL_V01["mean"], "k_sd": CAL_V01["sd"]}),
        ("MACE-3 from CTT event types (v01 method)", {"mace3": "components"}),
        ("MACE-3 log ratio 1.31 (pooled, six trials)", {"r3_mean": R3_POOLED}),
        ("MACE-3 log ratio 1.0 (equal effects)", {"r3_mean": 1.0, "r3_sd": 0.0}),
        ("Without BROADWAY's MACE result", {"use_broadway": False}),
        ("No chance of zero benefit", {"p_null": 0.0}),
        ("20% chance of zero benefit", {"p_null": 0.20}),
        ("LDL-C fall after year 1 = 24.0%", {"l_late_lo": 24.0, "l_late_hi": 24.0}),
        ("LDL-C fall after year 1 = 32.6% (day 84)", {"l_late_lo": 32.6, "l_late_hi": 32.6}),
        ("LDL-C fall 35-40% throughout (company slide)", {"ldl_year1": 37.5, "l_late_lo": 35.0, "l_late_hi": 40.0, "att_lo": 0.0, "att_hi": 0.0})]  # one change at a time
sens_rows = []  # results
for label, change in SENS:  # each setting
    res = forecast({**BASE, **change})  # re-run with the same draws
    w_ = res["wt"]  # this run's world weights
    sens_rows.append({"change": label, "stop at interim (%)": 100 * wmean(res["stop"], w_),
                      "win by full analysis (%)": 100 * wmean(res["success"], w_),
                      "win at final if continued (%)": 100 * wmean(res["win_final"][~res["stop"]], w_[~res["stop"]])})  # row
SENS_TABLE = pd.DataFrame(sens_rows)  # table
display(SENS_TABLE.round(1))  # show it
SENS_TABLE.to_csv(OUT_DIR / "table_sensitivity_main.csv", index=False)  # save it
st = SENS_TABLE.set_index("change")  # index by label
QUOTED_11 = {("k = 1.0 (full statin benefit)", "stop at interim (%)"): 35.5,  # numbers quoted in the text below
             ("k = 0.5", "stop at interim (%)"): 5.9,
             ("MACE-4 bar Haybittle-Peto (p < 0.001)", "stop at interim (%)"): 5.1,
             ("MACE-3 bar p < 0.01 two-sided", "stop at interim (%)"): 9.2,
             ("No lag (year 1 like year 2; k recalibrated)", "stop at interim (%)"): 13.4,
             ("CTT later years = year 1-2 (v01; k recalibrated)", "stop at interim (%)"): 10.9,
             ("Lipid worth = apoB reading (0.71)", "stop at interim (%)"): 9.0,
             ("Lipid worth = LDL-C at face value (1.0)", "stop at interim (%)"): 21.3,
             ("Lipid worth even 0.71-1.00 (v01)", "stop at interim (%)"): 14.8,
             ("Later event rate 3.0 (fewer events)", "stop at interim (%)"): 9.7,
             ("Later event rate 4.2 (more events)", "stop at interim (%)"): 14.1,
             ("Without BROADWAY's MACE result", "stop at interim (%)"): 10.8,
             ("MACE-3 from CTT event types (v01 method)", "stop at interim (%)"): 9.1,
             ("MACE-3 log ratio 1.0 (equal effects)", "stop at interim (%)"): 9.7,
             ("MACE-3 log ratio 1.31 (pooled, six trials)", "stop at interim (%)"): 12.5,
             ("LDL-C fall 35-40% throughout (company slide)", "stop at interim (%)"): 25.2,
             ("LDL-C fall 35-40% throughout (company slide)", "win by full analysis (%)"): 58.5,
             ("k = 1.0 (full statin benefit)", "win by full analysis (%)"): 73.6,
             ("k = 0.5", "win by full analysis (%)"): 28.4,
             ("k = 1.0 (full statin benefit)", "win at final if continued (%)"): 59.1,
             ("k = 0.5", "win at final if continued (%)"): 23.8}  # (row, column): quoted value
for (row, col), quoted in QUOTED_11.items():  # check each quoted number
    check(f"sens {row} {col}", st.loc[row, col], quoted, 0.1)  # stop if a quoted number moves
check("sens_stop_min", SENS_TABLE["stop at interim (%)"].min(), 5.1, 0.1)  # lowest stop chance across rows
check("sens_stop_max", SENS_TABLE["stop at interim (%)"].max(), 35.5, 0.1)  # highest stop chance across rows
check("sens_win_min", SENS_TABLE["win by full analysis (%)"].min(), 28.4, 0.1)  # lowest win chance across rows
check("sens_win_max", SENS_TABLE["win by full analysis (%)"].max(), 73.6, 0.1)  # highest win chance across rows

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.7))  # one chart
rows_plot = SENS_TABLE.iloc[1:]  # changes only
ypos = np.arange(len(rows_plot))[::-1]  # rows
base_stop, base_win = SENS_TABLE.iloc[0, 1], SENS_TABLE.iloc[0, 2]  # main values
ax.hlines(ypos, base_stop, rows_plot["stop at interim (%)"], color=TEAL, lw=1.0)  # line from the main value
ax.plot(rows_plot["stop at interim (%)"], ypos, "o", color=TEAL, ms=4)  # stop chance
ax.hlines(ypos, base_win, rows_plot["win by full analysis (%)"], color=GOLD, lw=1.0)  # line from the main value
ax.plot(rows_plot["win by full analysis (%)"], ypos, "D", color=GOLD, ms=4)  # win chance
ax.axvline(base_stop, color=TEAL, ls="--", lw=0.8)  # main stop chance
ax.axvline(base_win, color=GOLD, ls="--", lw=0.8)  # main win chance
ax.text(base_stop, len(rows_plot) - 0.2, f"Stop {base_stop:.0f}%", color=TEAL, ha="center", fontsize=7.5)  # label
ax.text(base_win, len(rows_plot) - 0.2, f"Win {base_win:.0f}%", color=GOLD, ha="center", fontsize=7.5)  # label
for y, label in zip(ypos, rows_plot.change):  # row labels
    ax.text(101, y, label, va="center", fontsize=7)  # label at the right
ax.set_yticks([])  # no y ticks
ax.set_xlim(0, 100)  # x range
ax.set_ylim(-0.7, len(rows_plot) + 0.6)  # y range
ax.set_xlabel("Chance (%)")  # x axis
show_plot("sensitivity",
          "The delivery factor k moves both chances most; the lipid worth and the boundary rules come next; the event "
          "rate hardly matters. Teal dots: chance of a stop at the interim; gold diamonds: chance of a MACE-4 win by the full "
          "analysis; each row changes one setting of the main forecast (dashed lines). Each value uses the same 200,000 "
          "simulated worlds, so differences are not Monte Carlo noise. Modelled.",
          "Forecast in Sections 9 and 11.")  # save and caption

# %% [markdown]
# **What it shows.** The delivery factor k moves both chances most: the stop chance rises from 11.9% to 35.5% if
# obicetrapib delivers the full statin-based benefit (k = 1) and falls to 5.9% if it delivers half (k = 0.5); the win
# chance runs from 28.4% to 73.6%. The company's "35-40% LDL-C lowering", held for the whole trial, gives 25.2% and 58.5%;
# BROADWAY's measured fade to 24% at day 365 is the reason the main forecast does not use it. The lipid worth comes next:
# 9.0% (apoB reading) to 21.3% (LDL-C at face value); v01's even range gives 14.8%. The boundary rules matter for the
# stop chance: Haybittle-Peto (p < 0.001) gives 5.1%, and p < 0.01 for MACE-3 gives 9.2%. The lag and the CTT table
# matter little once k is recalibrated on the same trials: no lag gives 13.4%, v01's CTT shortcut 10.9%. The MACE-3
# choice matters less: the v01 construction gives 9.1%, equal effects 9.7%, the pooled ratio 12.5%. The event rate
# after year 1 moves the stop chance by about 2 points (9.7% to 14.1%). Leaving out BROADWAY's MACE result gives 10.8%.
# Under every single change, a stop stays less likely than not (5.1% to 35.5%). We report these results although some
# changes move the answer little.
#
# **What Section 11 showed.** The answer depends most on how much benefit per mmol/L obicetrapib delivers (k) and on
# whether LDL-C lowering stays at 35-40% or fades as in BROADWAY; then on the lipid worth and the boundary rules. It
# hardly depends on the event rate, and the lag matters little once k is calibrated with it. Under every single change,
# a stop stays less likely than not (5% to 36%), and the win by the full analysis stays between about 28% and 74%.

# %% [markdown]
# ### What step 14 passes on
#
# The values below go to `outputs/step14.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("stop_range_single_changes", [SENS_TABLE["stop at interim (%)"].min(), SENS_TABLE["stop at interim (%)"].max()], "percent", "modelled", "Step 14"),
 ("win_range_single_changes", [SENS_TABLE["win by full analysis (%)"].min(), SENS_TABLE["win by full analysis (%)"].max()], "percent", "modelled", "Step 14")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 14 showed.** The answer depends most on k and on whether LDL-C lowering holds; under every single change a stop stays less likely than not (5% to 36%).
