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
# # PREVAIL step 11: The forecast
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** The chance of a stop for efficacy at the interim and the chance of a MACE-4 win by the
# full analysis, from the base case's 17 numbers (steps 01-10).

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** Now the model runs. It builds 200,000 possible worlds. In each world it draws the truth (does the drug work, and how well) and the trial's luck (noise), computes the two interim Z values and the final Z, and applies the bars. Each chance in the forecast is the share of worlds in which something happens.
#
# **Words used here** (see also step 00, Section 4): world (one simulated truth plus one simulated trial), noise (the luck of one trial; standard Normal, step 02), true hazard ratio (what the drug really does in that world) and observed hazard ratio (what the trial would report).
#
# **Python used here** (step 00, Section 3 has the basics): arrays with one value per world; `x.mean()` of True/False values is a share (step 00, Section 3.5); `&` means "and", `|` means "or", `~` means "not" for arrays of True/False; `np.percentile(x, [10, 50, 90])` gives the values below which 10%, 50% and 90% of x lie.
#
# **A note on the random numbers.** The cell in Section 3 draws 14 streams of random numbers. The base case uses only seven of them. The others are drawn and not used, so that every world gets exactly the same noise as in the measured-inputs scenario (v03), which does use them. Then the two forecasts differ only in their inputs, never in their luck.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display  # show tables

THIS_STEP = "11"  # this step's number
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
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 11. The forecast
#
# **The question.** With the base case's numbers, how likely is a stop for efficacy at the interim, and a MACE-4 win by the
# full analysis?

# %% [markdown]
# ## Section 1. The inputs, in one table
#
# **Why it matters.** Every number below comes from the ledger. Nothing is typed in here, so a change in an earlier
# step flows through.
#
# **What we do.** We read the base case's inputs and show them with the step that made each one.

# %%
USED = ["d4_interim", "d4_final", "d3_interim", "mix_year1", "mix_later", "ldl_fall_pct_by_half_year", "baseline_ldl_mgdl",
        "lipid_worth", "rr_by_type", "half_year_period", "no_benefit_half_years", "share_interim_by_half_year",
        "share_final_by_half_year", "k", "p_no_benefit", "use_broadway_weight", "mace3_gap", "mace3_hr_floor",
        "z4_interim_bar", "z3_interim_bar", "corr_mace4_mace3", "z_final_bar", "seed", "n_worlds"]  # the inputs this step uses
display(LEDGER.set_index("name").loc[USED, ["step", "value", "status"]])  # show them with their step and status
D4I, D4F, D3I = VALUE["d4_interim"], VALUE["d4_final"], VALUE["d3_interim"]  # event counts (step 01)
N, SEED = VALUE["n_worlds"], VALUE["seed"]  # worlds and seed (step 00)

# %% [markdown]
# **What Section 1 showed.** The forecast uses 24 ledger entries from steps 00-10.

# %% [markdown]
# ## Section 2. The hazard ratio at k = 1, half-year by half-year
#
# **What we do.** We repeat step 06's build from the ledger: for each half-year, log HR = LDL-C fall (mmol/L) × lipid
# worth × mixed log rate ratio per mmol/L, zero in the months without benefit. Then we weight by the share of interim
# events, and by the share of the events added after the interim.

# %%
mix = {"year 1": np.array(VALUE["mix_year1"]), "year 2": np.array(VALUE["mix_later"]), "year 3 on": np.array(VALUE["mix_later"])}  # event mix by period (step 03)
rr_col = {"year 1": "rr_year1", "year 2": "rr_year2", "year 3 on": "rr_year3on"}  # rate-ratio column by period (step 06)
mmol = np.array(VALUE["ldl_fall_pct_by_half_year"]) / 100 * VALUE["baseline_ldl_mgdl"] / VALUE["mgdl_per_mmol"]  # LDL-C fall by half-year, mmol/L (step 04)
log_hr_half = np.zeros(len(VALUE["half_year_period"]))  # ln(HR) at k = 1 for each half-year; 0 means no benefit
for h, p in enumerate(VALUE["half_year_period"]):  # h counts the half-years from 0; p is its period ("year 1", "year 2", "year 3 on")
    if (h + 1) in VALUE["no_benefit_half_years"]:  # the first 6 months: no benefit (step 06)
        continue  # leave ln(HR) at 0 and go to the next half-year
    type_share = mix[p] / mix[p].sum()  # share of each event type in this period (step 03)
    log_rr = np.log(VALUE["rr_by_type"][rr_col[p]])  # ln(rate ratio per mmol/L) of each event type in this period (step 06)
    log_hr_half[h] = mmol[h] * float(np.sum(type_share * log_rr))  # LDL-C fall in mmol/L x the mixed ln(rate ratio); worth 1.0 is applied below
share_int = np.array(VALUE["share_interim_by_half_year"])  # share of interim events by half-year (step 06)
share_add = (np.array(VALUE["share_final_by_half_year"]) * D4F - share_int * D4I) / (D4F - D4I)  # share of the added events by half-year
L4_INT_K1 = float(np.sum(share_int * log_hr_half))  # interim MACE-4 log HR at k = 1, worth = 1
L4_ADD_K1 = float(np.sum(share_add * log_hr_half))  # log HR of the added events at k = 1, worth = 1
print(f"At k = 1: interim MACE-4 HR {np.exp(L4_INT_K1):.3f}; added events {np.exp(L4_ADD_K1):.3f}")  # 0.800 and 0.718
if CHECK:  # stop if a quoted number moves
    assert abs(np.exp(L4_INT_K1) - VALUE["hr4_interim_at_k1"]) < 1e-4  # the same as step 06

# %% [markdown]
# **What Section 2 showed.** The build gives step 06's interim HR of 0.800 at k = 1.

# %% [markdown]
# ## Section 3. 200,000 possible worlds
#
# **The question.** What happens in each possible world?
#
# **What we do.** Each world draws what we do not know, and then the noise of the trial:
#
# 1. **Does the drug work?** No in 10% of worlds (step 08).
# 2. **How much of the statin benefit does it deliver?** k from Normal(1.0, 0.25), cut at 0 (step 07).
# 3. **True HRs.** MACE-4 log HR = k × worth × (log HR at k = 1); MACE-3 HR = MACE-4 HR minus a gap drawn evenly from
#    0.01 to 0.07 (step 09). Both are 1 in no-benefit worlds.
# 4. **Interim tests.** Z4 = −ln(HR4) × √1,200 / 2 + noise; Z3 = −ln(HR3) × √640 / 2 + noise, with the two noises
#    correlated at 0.71 (steps 02 and 10).
# 5. **Stop** if Z4 > 2.576 and Z3 > 2.241 (step 10).
# 6. **Final.** The 330 added events give their own Z with fresh noise; the final Z is the event-weighted mix
#    (√1,200 × Z4 + √330 × Z_added) / √1,530. **Win** = stop, or no stop and final Z > 1.97.
#
# We draw the same 14 random streams, in the same order, as v01-v03, so each world has the same noise as in the
# measured-inputs scenario. The base case uses five of them; step 14 uses two more. The MACE-3 gap has its own stream.
#
# **Toy example: one world.** k = 1.1, the drug works: HR4 = 0.800^1.1 = 0.782. Noise 0.5 gives
# Z4 = −ln(0.782) × 17.32 + 0.5 = 4.75, above 2.576.

# %%
toy_hr4 = 0.800 ** 1.1  # toy: one world's true HR
print(f"Toy: HR4 = {toy_hr4:.3f}; Z4 = {-np.log(toy_hr4) * np.sqrt(1200) / 2 + 0.5:.2f}")  # toy result
rng = np.random.default_rng(SEED)  # the model's random stream
U = {name: rng.random(N) for name in ["lam2", "date", "ratio", "l_late", "att", "m", "s3", "null"]}  # eight streams of numbers between 0 and 1, one value per world; the base case uses only "null" (does the drug work?). The other seven are drawn to keep the order of v01-v03
G = {name: rng.standard_normal(N) for name in ["k", "e4", "e3", "e4_inc", "e3_inc"]}  # five streams of standard Normal numbers: k, the interim noise of MACE-4 and MACE-3, and the noise of the events added by the final ("e3_inc" is drawn and not used)
G["r3"] = rng.standard_normal(N)  # Normal draw for the scenario's MACE-3 ratio (used in step 14)
u_gap = np.random.default_rng(SEED + 9).random(N)  # uniform draw for the MACE-3 gap

works = U["null"] >= VALUE["p_no_benefit"]  # 1. the drug works in 90% of worlds
k = np.clip(VALUE["k"][0] + VALUE["k"][1] * G["k"], 0, None)  # 2. delivered share of the statin benefit
worth = VALUE["lipid_worth"][0]  # lipid worth (1.0 in the base case)
gap_lo, gap_hi = VALUE["mace3_gap"]  # MACE-3 gap range
l4_int = k * worth * L4_INT_K1  # 3. true interim MACE-4 log HR
l4_add = k * worth * L4_ADD_K1  # true log HR of the added events
l3_int = np.log(np.clip(np.exp(l4_int) - (gap_lo + (gap_hi - gap_lo) * u_gap), VALUE["mace3_hr_floor"], None))  # true interim MACE-3 log HR
l4_int, l4_add, l3_int = [np.where(works, x, 0.0) for x in (l4_int, l4_add, l3_int)]  # no-benefit worlds: HR 1
rho = VALUE["corr_mace4_mace3"]  # correlation of the two interim tests
z4i = -l4_int * np.sqrt(D4I) / 2 + G["e4"]  # 4. interim MACE-4 Z
z3i = -l3_int * np.sqrt(D3I) / 2 + rho * G["e4"] + np.sqrt(1 - rho ** 2) * G["e3"]  # interim MACE-3 Z, noise correlated with MACE-4's
cross4, cross3 = z4i > VALUE["z4_interim_bar"], z3i > VALUE["z3_interim_bar"]  # each test crosses its bar
stop = cross4 & cross3  # 5. stop for efficacy: both cross
z4add = -l4_add * np.sqrt(D4F - D4I) / 2 + G["e4_inc"]  # 6. Z of the added events
z4f = (np.sqrt(D4I) * z4i + np.sqrt(D4F - D4I) * z4add) / np.sqrt(D4F)  # final MACE-4 Z
win_final = ~stop & (z4f > VALUE["z_final_bar"])  # win at the final after a continue
win = stop | win_final  # win at either look

WORLDS = pd.DataFrame({"works": works, "k": k, "true HR4": np.exp(l4_int), "true HR3": np.exp(l3_int), "Z4": z4i, "Z3": z3i,
                       "stop": stop, "final Z4": z4f, "win": win})  # one row per world
display(WORLDS.head(6).round(3))  # inspect six single worlds before adding them up

# %% [markdown]
# **What Section 3 showed.** Each world has its own truth (does the drug work, and how well) and its own luck (the
# noise of the tests). The table shows six worlds; the forecast is the share of worlds with each outcome.

# %% [markdown]
# ## Section 4. The answer
#
# **The question.** In what share of the 200,000 worlds does the trial stop at the interim, and win by the end?

# %%
P_STOP, P_WIN = stop.mean(), win.mean()  # chance of a stop; chance of a win at either look
P_CROSS4, P_CROSS3 = cross4.mean(), cross3.mean()  # chance that each test crosses
P_WIN_IF_CONT = win_final[~stop].mean()  # chance of a final win after a continue
HR4_PCT = np.percentile(np.exp(l4_int[works]), [10, 50, 90])  # true interim MACE-4 HR where the drug works: 10th, 50th, 90th percentile
HR3_MED = np.median(np.exp(l3_int[works]))  # true interim MACE-3 HR, median, where the drug works
OBS_IF_STOP = np.percentile(np.exp(-2 * z4i[stop] / np.sqrt(D4I)), [10, 50, 90])  # observed MACE-4 HR in worlds that stop
MC_SE = np.sqrt(P_STOP * (1 - P_STOP) / N)  # Monte Carlo standard error of the stop chance
RESULTS = pd.DataFrame([
    ("Stop for efficacy at the interim", P_STOP, ALT["p_stop_interim"]),
    ("MACE-4 crosses at the interim", P_CROSS4, ALT["p_mace4_cross_interim"]),
    ("MACE-3 crosses at the interim", P_CROSS3, ALT["p_mace3_cross_interim"]),
    ("MACE-4 win by the full analysis", P_WIN, ALT["p_win_by_full_analysis"]),
    ("Final win if the trial continues", P_WIN_IF_CONT, ALT["p_win_at_final_if_continued"]),
], columns=["outcome", "the base case (main)", "measured-inputs scenario (v03)"])  # the answer, with the scenario beside it
RESULTS["difference (points)"] = 100 * (RESULTS["the base case (main)"] - RESULTS["measured-inputs scenario (v03)"])  # the base case minus alternative
display(RESULTS.round(3))  # show the answer
print(f"Monte Carlo standard error of the stop chance: {100 * MC_SE:.2f} points")  # simulation noise
print(f"True interim MACE-4 HR where the drug works: median {HR4_PCT[1]:.3f} (80% range {HR4_PCT[0]:.3f}-{HR4_PCT[2]:.3f}); MACE-3 median {HR3_MED:.3f}")  # print
print(f"Observed MACE-4 HR if stopped: median {OBS_IF_STOP[1]:.3f} (80% range {OBS_IF_STOP[0]:.3f}-{OBS_IF_STOP[2]:.3f})")  # print
SCEN = pd.read_csv("inputs/v03_table_scenario_a_one_at_a_time.csv")  # the base case as run in v03's scenario report
if CHECK:  # stop if a quoted number moves
    assert abs(100 * P_STOP - SCEN["stop (%)"].iloc[0]) < 0.1 and abs(100 * P_WIN - SCEN["win by the end (%)"].iloc[0]) < 0.1  # same as v03's run of the base case
    assert abs(100 * P_STOP - 68.9) < 0.05 and abs(100 * P_WIN - 87.2) < 0.05  # quoted below
    assert abs(HR4_PCT[1] - 0.800) < 0.0005 and abs(HR4_PCT[0] - 0.745) < 0.0005 and abs(HR4_PCT[2] - 0.859) < 0.0005  # quoted below
    assert np.allclose(OBS_IF_STOP, [0.713, 0.782, 0.838], atol=0.0005), OBS_IF_STOP  # quoted below
    assert abs(100 * MC_SE - 0.10) < 0.01  # quoted below

# %% [markdown]
# **What it shows.** In the base case, the interim stops for efficacy in **68.9%** of worlds, and MACE-4 wins by the full
# analysis in **87.2%** (modelled; Monte Carlo error 0.1 point). The analysis of 3 December 2026 published 67% and 87%
# for the same numbers. The measured-inputs scenario gives 11.9% and 39.3%: the base case is 57 points higher for a stop and 48
# points higher for a win (step 14 explains the gap). In worlds where the drug works, the true interim MACE-4 HR has a
# median of 0.800 (80% of worlds between 0.745 and 0.859). If the trial stops, the announced MACE-4 HR has a median of
# 0.782 (80% range 0.713-0.838): a little better than the truth, because stops select lucky draws (step 13).

# %%
ALT_HR_TEXT = "0.879, 0.920, 0.955"  # the scenario's true interim MACE-4 HR where the drug works: 10th, 50th, 90th percentile (v03 scenario report)
ALT_HR = [float(x) for x in ALT_HR_TEXT.split(",")]  # the same three numbers, for the chart
fig, ax = plt.subplots(figsize=(6.5, 3.9))  # one chart
bins = np.arange(0.68, 1.005, 0.005)  # HR bins
ax.hist(np.exp(l4_int[works]), bins=bins, color=GOLD, ec="white", lw=0.4, weights=np.full(works.sum(), 100 / N))  # base-case worlds where the drug works
ax.bar(0.9975, 100 * (~works).mean() / 4, width=0.005, color=GREY, hatch="////", ec=NOTE, lw=0)  # no-benefit worlds at HR 1 (bar height divided by 4)
ax.text(0.993, 100 * (~works).mean() / 4 + 0.15, "No benefit:\n10% of worlds\n(bar ÷ 4)", ha="right", fontsize=8, color=INK)  # label
ax.vlines(VALUE["hr_needed"]["mace4_interim"], 0, 4.15, color=INK, ls="--", lw=0.9)  # observed HR needed for MACE-4 at the interim (below the rows)
ax.text(VALUE["hr_needed"]["mace4_interim"] + 0.003, 3.2, "Observed HR\nneeded for MACE-4:\n0.862", color=INK, fontsize=8)  # label
y_row = {"the base case": 4.85, "alt": 4.45}  # heights of the two interval rows above the bars
ax.hlines(y_row["the base case"], HR4_PCT[0], HR4_PCT[2], color=GOLD, lw=2.2)  # the base case: 80% range
ax.plot(HR4_PCT[1], y_row["the base case"], "o", color=GOLD, ms=7, mec="white", mew=1.0)  # the base case: median
ax.hlines(y_row["alt"], ALT_HR[0], ALT_HR[2], color=NOTE, lw=1.6, ls="--")  # alternative: 80% range
ax.plot(ALT_HR[1], y_row["alt"], "o", color=NOTE, mfc="white", mew=1.5, ms=7)  # alternative: median
ax.text(HR4_PCT[2] + 0.004, y_row["the base case"], f"Base case: median {HR4_PCT[1]:.3f}", fontsize=8, color=INK, va="center")  # label right of the range
ax.text(ALT_HR[0] - 0.004, y_row["alt"], f"Measured-inputs scenario: median {ALT_HR[1]:.3f}", fontsize=8, color=INK, ha="right", va="center")  # label
ax.text(0.682, 5.2, "Rows: median and 80% range where the drug works", fontsize=8, color=NOTE)  # key for the rows
ax.set_xlim(0.68, 1.01)  # x range
ax.set_ylim(0, 5.4)  # y range
ax.set_xlabel("True MACE-4 hazard ratio at the interim (lower = more benefit)")  # x axis
ax.set_ylabel("Share of base-case worlds per 0.005 bin (%)")  # y axis
ax.set_title("The base case's true HR centres on 0.80, the measured-inputs scenario's on 0.92; a stop needs an observed 0.862")  # takeaway
fig.savefig(FIG_DIR / "fig01_true_hr.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_true_hr.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** In the base case, most worlds have a true MACE-4 HR well below the 0.862 that the interim needs to observe;
# in the measured-inputs scenario most worlds lie above it. Gold bars: true interim MACE-4 hazard ratio in the 90% of case
# A worlds where obicetrapib works (k from Normal 1.0 ± 0.25); hatched grey bar: the 10% of worlds with no benefit
# (height divided by 4). Rows above: median and 80% range where the drug works, the base case (gold) and the measured
# alternative (dark grey, open, dashed; v03). Dashed black line: the observed HR needed for MACE-4 with 1,200 events.
# Modelled; n = 200,000 worlds. Source: steps 01-10; v03 results.

# %%
P_CONT_WIN = win_final.mean()  # continue, then win at the final
P_CONT_LOSE = (~stop & ~win_final).mean()  # continue, then no win
ALT_STOP, ALT_WIN = ALT["p_stop_interim"], ALT["p_win_by_full_analysis"]  # the scenario's stop and win chances
ROWS = {"Base case": [P_STOP, P_CONT_WIN, P_CONT_LOSE], "Measured-inputs scenario (v03)": [ALT_STOP, ALT_WIN - ALT_STOP, 1 - ALT_WIN]}  # three outcomes per forecast
COLOURS = [TEAL, "#9CC5BA", GREY]  # stop for efficacy; continue then win; continue without a win
NAMES = ["Stop for efficacy at the interim", "Continue, win at the final", "Continue, no win"]  # outcome names
fig, ax = plt.subplots(figsize=(6.5, 2.6))  # one wide, short chart
for row, (forecast, shares) in enumerate(ROWS.items()):  # one bar per forecast
    left = 0  # running start of each segment
    for share, colour, name in zip(shares, COLOURS, NAMES):  # three outcomes
        ax.barh(row, 100 * share, left=left, color=colour, height=0.55, ec="white", lw=2, label=name if row == 0 else None)  # one segment, white gaps
        text_colour = "white" if colour == TEAL else INK  # readable on the segment
        ax.text(left + 100 * share / 2, row, f"{100 * share:.1f}%", ha="center", va="center", fontsize=8, color=text_colour)  # value inside
        left += 100 * share  # next segment starts here
ax.set_yticks([0, 1])  # one tick per forecast
ax.set_yticklabels(list(ROWS))  # forecast names
ax.invert_yaxis()  # the base case on top
ax.set_xlim(0, 100)  # whole range
ax.grid(False)  # no gridlines
ax.spines["left"].set_visible(False)  # no y axis line
ax.tick_params(axis="y", length=0)  # no y ticks
ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.3), ncol=3, handlelength=1.0)  # outcome key below the axis
ax.set_xlabel("Share of worlds (%)")  # x axis
ax.set_title("Two in three base-case worlds stop at the interim; about one in eight alternative worlds do")  # takeaway
fig.savefig(FIG_DIR / "fig02_outcomes.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_outcomes.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** Base case: two worlds in three stop for efficacy at the interim and most of the rest still win at the
# final; in the measured-inputs scenario, most worlds continue and do not win. Segments: share of the 200,000 worlds that
# stop at the interim (teal), continue and win at the final (light teal), and continue without a win (grey). Modelled.
# Source: steps 01-10; v03 results.
#
# **What Section 4 showed.** The base case gives a 68.9% chance of a stop for efficacy at the interim and an 87.2% chance of a
# MACE-4 win by the full analysis. If the trial continues, the chance of a final win is still 58.8%.

# %%
if CHECK:  # stop if a quoted number moves
    assert abs(100 * P_WIN_IF_CONT - 58.8) < 0.05, P_WIN_IF_CONT  # quoted above

# %% [markdown]
# ### Check yourself
#
# 1. What differs between two worlds?
#
# <details><summary>Answer</summary>
#
# The truth (whether the drug works, its k, the MACE-3 gap) and the luck (the noise added to each Z). The inputs of the base case are the same in every world.
#
# </details>
#
# 2. Which expression gives the chance of a stop?
#
# <details><summary>Answer</summary>
#
# `stop.mean()`: `stop` holds True or False for each world, and the mean of True/False values is the share that is True.
#
# </details>
#
# 3. The chance of a win by the full analysis is 87.2%. Why is the chance of a final win only 58.8% in the worlds that continue?
#
# <details><summary>Answer</summary>
#
# Because the worlds that continue are not a random sample. They are the worlds with a weaker true effect or bad luck at the interim, and the same weak truth is still there at the final.
#
# </details>
#
# ### Try one change
#
# **Predict:** if the MACE-4 interim bar were Z > 3 (p < 0.0027) in place of 2.576, would the stop chance fall by a few points or by tens of points? The next cell applies the stricter bar to the same worlds.

# %%
stop_strict = (z4i > 3.0) & cross3  # worlds in which MACE-4 clears the stricter bar and MACE-3 clears its own
print(f"Stop chance: {stop.mean():.1%} with the bar at 2.576; {stop_strict.mean():.1%} with the bar at 3.0")  # share of worlds
if CHECK:  # stop if a number quoted in the answer moves
    assert abs(stop_strict.mean() - 0.630) < 0.0005, "63.0% with the stricter bar"  # quoted in the answer

# %% [markdown]
# **Answer.** By about six points: from 68.9% to 63.0%. Under the base case most worlds clear the bar with room to spare (the expected Z at HR 0.80 is 3.86), so a stricter bar removes only the worlds near the edge.

# %% [markdown]
# ### What step 11 passes on
#
# The worlds go to `outputs/worlds_base_case.npz` (a compressed NumPy file), so steps 12-14 can use the same worlds
# without drawing them again.

# %%
np.savez_compressed("outputs/worlds_base_case.npz", works=works, k=k.astype(np.float32), l4_int=l4_int, l4_add=l4_add, l3_int=l3_int,
                    z4i=z4i, z3i=z3i, z4f=z4f, stop=stop, win=win)  # the worlds, for steps 12-14
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("p_stop_interim", round(float(P_STOP), 6), "probability", "modelled", "Step 11", ALT["p_stop_interim"]),
    ("p_mace4_cross_interim", round(float(P_CROSS4), 6), "probability", "modelled", "Step 11", ALT["p_mace4_cross_interim"]),
    ("p_mace3_cross_interim", round(float(P_CROSS3), 6), "probability", "modelled", "Step 11", ALT["p_mace3_cross_interim"]),
    ("p_win_by_full_analysis", round(float(P_WIN), 6), "probability", "modelled", "Step 11", ALT["p_win_by_full_analysis"]),
    ("p_win_at_final_if_continued", round(float(P_WIN_IF_CONT), 6), "probability", "modelled", "Step 11", ALT["p_win_at_final_if_continued"]),
    ("true_hr4_interim_works_pct", [round(float(x), 6) for x in HR4_PCT], "10th, 50th, 90th percentile", "modelled", "Step 11", ALT_HR_TEXT),
    ("true_hr3_interim_works_median", round(float(HR3_MED), 6), "hazard ratio", "modelled", "Step 11", 0.904),
    ("observed_hr4_if_stopped_pct", [round(float(x), 6) for x in OBS_IF_STOP], "10th, 50th, 90th percentile", "modelled", "Step 11", [ALT["observed_hr4_if_stopped_pct"][p] for p in ("10", "50", "90")]),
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
# **What Step 11 showed.** With the base case's 17 numbers, the PREVAIL interim stops for efficacy in 68.9% of worlds and
# MACE-4 wins by the full analysis in 87.2% (measured-inputs scenario: 11.9% and 39.3%). The true interim MACE-4 HR has a
# median of 0.800 where the drug works.
