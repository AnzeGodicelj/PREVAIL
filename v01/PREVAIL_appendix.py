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
# # PREVAIL forecast: appendix
#
# **Appendix to the main report, version v01.** Frozen on 8 December 2026.
#
# This appendix holds the alternatives, the sensitivity analyses, the checks of the method and the record of earlier
# frozen versions. It first runs the main report's code silently, so it uses exactly the same data, settings, random
# draws and model. Then it changes one thing at a time.
#
# **What changed in version 01.** This is the first appendix under the new brief. All of it is new.

# %% [markdown]
# ## Section A0. Settings and the main model
#
# **The question.** How does the appendix get the same model as the main report?
#
# **Why it matters.** A sensitivity analysis is only useful if everything else stays the same.
#
# **What we do.** We run `PREVAIL_main.py` inside this notebook and hide its output. Then we check that the main
# forecast numbers are identical to the saved file `outputs/results_main.json`. Charts of this appendix go to
# `figures_appendix/`.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read the saved main results
from IPython.utils.capture import capture_output  # hide the main report's output

MAIN_FILE = Path("PREVAIL_main.py")  # the main report's code
with capture_output():  # hide everything the main report prints or draws
    exec(compile(MAIN_FILE.read_text(encoding="utf-8"), str(MAIN_FILE), "exec"), globals())  # run it here
CHECK_MODE = "assert"  # check mode for this appendix ("record" only prints values)
from matplotlib.colors import LinearSegmentedColormap  # build a colour map from the house colours
TEAL_MAP = LinearSegmentedColormap.from_list("teal", ["#FFFFFF", TEAL])  # white to Verdigris Teal
FIG_DIR = Path("figures_appendix")  # this notebook's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # restart figure numbers for the appendix
MAIN_SAVED = json.loads((OUT_DIR / "results_main.json").read_text(encoding="utf-8"))  # the frozen main results
check("same_stop", P_STOP, MAIN_SAVED["p_stop_interim"], 1e-4)  # same stop chance as the main report
check("same_success", P_SUCCESS, MAIN_SAVED["p_win_by_full_analysis"], 1e-4)  # same win chance
print(f"Main model loaded: stop {P_STOP:.1%}, win by full analysis {P_SUCCESS:.1%} (identical to the main report)")  # confirm

# %% [markdown]
# ## Section A1. Earlier frozen versions
#
# **The question.** Which earlier forecasts exist, and do they count?
#
# **Why it matters.** A forecast record must keep every frozen version, so that later scoring is fair.
#
# **What we do.** We list them. Version v01 is the first frozen forecast under the current brief. Earlier work
# (2-3 December 2026) used a different method and broker commentary; it is recorded here for reference only and is not
# an input to v01.
#
# **Toy example: why keep old forecasts.** A forecaster who deletes the forecasts that went wrong looks perfect.
# Keeping every frozen number makes the record honest.

# %%
FROZEN_LOG = pd.DataFrame([
    {"version": "pre-brief, 3 Dec 2026", "stop at interim (%)": "67 / 18 (two cases)", "win by full analysis (%)": "87 / 52 (two cases)",
     "status": "superseded; different method; not an input to v01"},
    {"version": "v01, 8 Dec 2026", "stop at interim (%)": f"{100 * P_STOP:.1f}", "win by full analysis (%)": f"{100 * P_SUCCESS:.1f}",
     "status": "frozen; scored at the readouts"}])  # record of frozen forecasts
display(FROZEN_LOG)  # show it

# %% [markdown]
# **What Section A1 showed.** Version v01 is the first frozen forecast under this brief. The 3 December numbers are kept
# for the record but play no part in v01.

# %% [markdown]
# ## Section A2. Every combination of interim boundaries
#
# **The question.** How does the stop chance change across all pairs of MACE-4 and MACE-3 boundary rules?
#
# **Why it matters.** Neither the sidedness of the MACE-4 rule nor the MACE-3 rule is public. The main report uses one
# pair. A reader may hold a different view.
#
# **What we do.** We re-run the main forecast for 5 MACE-4 rules and 6 MACE-3 rules, with the same random draws.
#
# **Toy example: a two-way table.** Two unknowns with three values each give nine cases. A colour map shows all nine
# at once; the eye finds where the answer is sensitive.

# %%
RULES4 = ["p01_two_sided", "p01_one_sided", "obrien_fleming", "pocock", "haybittle_peto"]  # MACE-4 rules
RULES3 = ["p01_two_sided", "p01_one_sided", "obrien_fleming", "pocock", "p05_two_sided", "haybittle_peto"]  # MACE-3 rules
grid_stop = np.zeros((len(RULES4), len(RULES3)))  # stop chance for each pair
for i, r4 in enumerate(RULES4):  # each MACE-4 rule
    for j, r3 in enumerate(RULES3):  # each MACE-3 rule
        res = forecast({**BASE, "rule4": r4, "rule3": r3})  # re-run with the same draws
        grid_stop[i, j] = 100 * wmean(res["stop"], res["wt"])  # stop chance, percent
GRID_STOP = pd.DataFrame(grid_stop, index=RULES4, columns=RULES3)  # table
display(GRID_STOP.round(1))  # show it
check("grid_min", grid_stop.min(), 1.7, 0.1)  # quoted below
check("grid_max", grid_stop.max(), 17.7, 0.1)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
im = ax.imshow(grid_stop, cmap=TEAL_MAP, vmin=0, vmax=max(20, grid_stop.max()), aspect="auto")  # colour map
for i in range(len(RULES4)):  # write each value
    for j in range(len(RULES3)):  # in each cell
        ax.text(j, i, f"{grid_stop[i, j]:.1f}", ha="center", va="center", fontsize=8,
                color="white" if grid_stop[i, j] > 12 else TEXT)  # value label
ax.set_xticks(range(len(RULES3)), [r.replace("_", " ") for r in RULES3], rotation=20, fontsize=7.5)  # MACE-3 rules
ax.set_yticks(range(len(RULES4)), [r.replace("_", " ") for r in RULES4], fontsize=7.5)  # MACE-4 rules
ax.set_xlabel("MACE-3 interim rule")  # x axis
ax.set_ylabel("MACE-4 interim rule")  # y axis
ax.grid(False)  # no gridlines on a colour map
cb = fig.colorbar(im, ax=ax)  # colour scale
cb.set_label("Chance of a stop (%)")  # its label
show_plot("boundary_grid",
          f"Across all boundary pairs, the stop chance runs from {grid_stop.min():.1f}% to {grid_stop.max():.1f}%. Each cell is "
          "the chance of a stop at the interim (percent of 200,000 simulated worlds, weighted by BROADWAY's MACE result) "
          "for one MACE-4 rule (rows) and one MACE-3 rule (columns). Darker teal = higher chance. The main forecast is the "
          "cell p01 two sided / obrien fleming. Modelled.", "Main model, Sections 7 and 9; appendix Section A2.")  # save and caption

# %% [markdown]
# **What it shows.** The stop chance runs from about 1.7% (Haybittle-Peto for both) to about 17.7% (Pocock-type for
# MACE-4 with p < 0.05 for MACE-3, the loosest pair). The main pair gives 10.5%. No plausible pair lifts the stop chance
# above about 18%.
#
# **What Section A2 showed.** The boundary choice moves the stop chance between about 2% and 18%. The main forecast
# sits in the middle of this range.

# %% [markdown]
# ## Section A3. The joint crossing chance at fixed true effects
#
# **The question.** For given true hazard ratios on MACE-4 and MACE-3, what is the chance that both cross?
#
# **Why it matters.** A reader with a firm view of the true effects can read the answer directly, without the effect
# model.
#
# **What we do.** We use the two-dimensional Normal calculation of Section 8 of the main report on a grid of true
# hazard ratios, with 1,200 MACE-4 and 690 MACE-3 events and the main boundaries.
#
# **Toy example: reading a power map.** If you believe both true HRs are 0.85, find the cell at 0.85 / 0.85 and read
# the chance. If you believe MACE-3 is weaker (0.90), move one column.

# %%
hr4_vals = np.round(np.arange(0.76, 0.98, 0.02), 2)  # true MACE-4 HRs
hr3_vals = np.round(np.arange(0.74, 0.98, 0.02), 2)  # true MACE-3 HRs
H4, H3 = np.meshgrid(hr4_vals, hr3_vals, indexing="ij")  # all pairs
joint = both_cross(H4.ravel(), H3.ravel(), np.full(H4.size, 1200.0), np.full(H4.size, 690.0), c4_main, c3_main).reshape(H4.shape)  # chance both cross
fig, ax = plt.subplots()  # one chart
im = ax.imshow(100 * joint, cmap=TEAL_MAP, vmin=0, vmax=100, aspect="auto", origin="lower")  # colour map
for i in range(len(hr4_vals)):  # values in each cell
    for j in range(len(hr3_vals)):  # each MACE-3 HR
        ax.text(j, i, f"{100 * joint[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if joint[i, j] > 0.6 else TEXT)  # label
ax.set_xticks(range(len(hr3_vals)), [f"{v:.2f}" for v in hr3_vals], fontsize=7, rotation=45)  # MACE-3 HR ticks
ax.set_yticks(range(len(hr4_vals)), [f"{v:.2f}" for v in hr4_vals], fontsize=7)  # MACE-4 HR ticks
ax.set_xlabel("True MACE-3 hazard ratio")  # x axis
ax.set_ylabel("True MACE-4 hazard ratio")  # y axis
ax.grid(False)  # no gridlines
cb = fig.colorbar(im, ax=ax)  # colour scale
cb.set_label("Chance both cross (%)")  # label
J85 = float(joint[list(hr4_vals).index(0.86), list(hr3_vals).index(0.86)])  # both at 0.86
show_plot("joint_power_map",
          f"Both endpoints cross at the interim only when both true HRs are near 0.84 or lower; at 0.86 / 0.86 the chance "
          f"is {100 * J85:.0f}%. Each cell is the chance that MACE-4 (1,200 events, p < 0.01 two-sided) and MACE-3 (690 events, "
          "O'Brien-Fleming-type bar) both cross, for the true hazard ratios on the axes. Correlation of the two tests √(690/1,200) "
          "= 0.76. Calculation.", "Main report Section 8 formula; appendix Section A3.")  # save and caption
check("joint_086", J85 * 100, 34, 0.5)  # quoted below

# %% [markdown]
# **What it shows.** At true HRs of 0.86 for both endpoints, both cross about 34% of the time. The chance rises
# steeply below 0.84 and is small above 0.90.
#
# **What Section A3 showed.** The map gives the chance of a stop for any pair of true effects. A stop needs true
# effects near or below 0.84 on both endpoints to be likely.

# %% [markdown]
# ## Section A4. Check: the correlation of the two tests, with simulated patients
#
# **The question.** Is the correlation between the MACE-4 and MACE-3 tests really about √(D3/D4)?
#
# **Why it matters.** The main report uses this shortcut for the double requirement. A patient can have a
# revascularization first (a MACE-4 event) and a heart attack later (a MACE-3 event), so the two sets of first events
# are not simply nested.
#
# **What we do.** We simulate 400 PREVAIL-sized trials with no drug effect. Each patient has two clocks: one for a
# MACE-3 event and one for a revascularization. The first MACE-4 event is whichever clock rings first. We run both
# log-rank tests in each trial and compute the correlation of the two Z values across the 400 trials.
#
# **Toy example: shared events make tests move together.** If 6 of 10 MACE-4 events are also MACE-3 events, a lucky
# run of few events on the drug moves both counts. The correlation is about √(6/10) = 0.77.

# %%
print(f"Toy: sqrt(6/10) = {np.sqrt(0.6):.2f}")  # toy result
sim_rng = np.random.default_rng(SEED + 3)  # random stream for this check
N_SIM = 400  # number of simulated trials
z3s, z4s, ratio = np.zeros(N_SIM), np.zeros(N_SIM), np.zeros(N_SIM)  # results per trial
share3 = 0.575  # MACE-3 share of the MACE-4 hazard (middle of the model's range)
for s_i in range(N_SIM):  # each simulated trial
    arm_s = sim_rng.integers(0, 2, N_PATIENTS)  # random arms
    fu_s = sim_rng.uniform(MIN_FU_DEC1, MIN_FU_DEC1 + 2.17, N_PATIENTS)  # follow-up until the cutoff, years
    t3 = sim_rng.exponential(1 / (0.040 * share3), N_PATIENTS)  # time to a MACE-3 event
    tr = sim_rng.exponential(1 / (0.040 * (1 - share3)), N_PATIENTS)  # time to a revascularization
    tx = sim_rng.exponential(1 / MU_LOSS, N_PATIENTS)  # time to another exit
    end = np.minimum(fu_s, tx)  # end of follow-up
    t4 = np.minimum(t3, tr)  # first MACE-4 event
    e4 = (t4 <= end).astype(int)  # MACE-4 event seen
    e3 = (t3 <= end).astype(int)  # MACE-3 event seen (even after a revascularization)
    z4s[s_i] = logrank(np.minimum(t4, end), e4, arm_s)[2]  # MACE-4 log-rank Z
    z3s[s_i] = logrank(np.minimum(t3, end), e3, arm_s)[2]  # MACE-3 log-rank Z
    ratio[s_i] = np.sqrt(e3.sum() / e4.sum())  # sqrt(D3 / D4) in this trial
SIM_CORR = float(np.corrcoef(z3s, z4s)[0, 1])  # correlation across trials
print(f"Simulated correlation {SIM_CORR:.2f}; average sqrt(D3/D4) {ratio.mean():.2f}; MACE-3 / MACE-4 events {np.mean(ratio**2):.2f}")  # result
check("sim_corr", SIM_CORR, 0.71, 0.01)  # quoted below
check("sim_sqrt", ratio.mean(), 0.77, 0.01)  # quoted below
low_rho = forecast({**BASE, "rho_scale": SIM_CORR / ratio.mean()})  # main forecast with the lower, simulated correlation
STOP_LOW_RHO = 100 * wmean(low_rho["stop"], low_rho["wt"])  # stop chance with it
print(f"Stop chance with the simulated correlation: {STOP_LOW_RHO:.1f}% (main {100 * P_STOP:.1f}%)")  # result
check("stop_low_rho", STOP_LOW_RHO, 9.8, 0.1)  # quoted below

# %% [markdown]
# **How the numbers here are made.** Each trial has 9,541 patients, a MACE-4 rate of 4.0 per 100 patient-years split
# 57.5% / 42.5% between MACE-3 and revascularization, other exits at 2% a year, and follow-up from 2.6 to 4.8 years.
# No drug effect, so the Z values are pure noise.
#
# **What it shows.** The simulated correlation is 0.71; the shortcut √(D3/D4) gives 0.77 (simulated). The gap, about
# 0.06, is larger than the noise of 400 trials (about 0.02). It comes from MACE-3 events that follow a first
# revascularization: they count for MACE-3 but are not MACE-4 first events, so the two tests share fewer events than the
# shortcut assumes. With the lower correlation, the main stop chance falls from 10.5% to about 9.8%.
#
# **What Section A4 showed.** The shortcut √(D3/D4) slightly overstates the link between the two tests (0.77 against
# 0.71 with simulated patients). The effect on the forecast is small: the stop chance moves by under one point.

# %% [markdown]
# ## Section A5. Check: the false-win chance when the drug does nothing
#
# **The question.** If obicetrapib does nothing, how often does the modelled design declare a win?
#
# **Why it matters.** A correct design keeps the false-win chance at or below 2.5% for benefit (5% two-sided).
# This checks the boundary code.
#
# **What we do.** We set the chance of no benefit to 100%, switch off the BROADWAY weighting, and count wins.
#
# **Toy example: a fair coin test.** Toss a fair coin many times and test "the coin favours heads" at 2.5%. About
# 2.5% of your tests will say yes. More than that means the test is wrong.

# %%
null_res = forecast({**BASE, "p_null": 1.0, "use_broadway": False})  # every world has no benefit
FALSE_STOP = null_res["stop"].mean()  # false stops
FALSE_WIN = null_res["success"].mean()  # false wins at either look
print(f"No benefit: stop {FALSE_STOP:.2%}, win at either look {FALSE_WIN:.2%} (target at most 2.5%)")  # result
check("false_win", FALSE_WIN * 100, 2.53, 0.02)  # quoted below

# %% [markdown]
# **What it shows.** With no benefit, the design wins 2.53% of the time (Monte Carlo ±0.07 points), within noise of the
# 2.5% target. A trial whose MACE-4 crosses at the interim but whose MACE-3 does not continues and can win at the final;
# this could add a very small excess, too small to see here.
#
# **What Section A5 showed.** The boundaries in the model keep the false-win chance at the 2.5% target.

# %% [markdown]
# ## Section A6. Two-way sensitivity: delivery factor and lipid worth
#
# **The question.** How do the two biggest unknowns, k and the lipid worth, act together?
#
# **Why it matters.** Section 11 of the main report changes one input at a time. These two inputs may compound.
#
# **What we do.** We fix k at five values and the lipid worth at four values and re-run the forecast.
#
# **Toy example: compounding.** If k = 1 doubles the effect and LDL-C at face value adds 40%, both together give
# 2 × 1.4 = 2.8 times the log effect, more than either alone.

# %%
K_VALS = [0.4, 0.55, 0.7, 0.85, 1.0]  # delivery factors
M_VALS = [M_LOW, 0.8, 0.9, 1.0]  # lipid worth values
grid_km = np.zeros((len(K_VALS), len(M_VALS)))  # stop chance
grid_km_win = np.zeros_like(grid_km)  # win chance
for i, kv in enumerate(K_VALS):  # each k
    for j, mv in enumerate(M_VALS):  # each worth
        res = forecast({**BASE, "k_mean": kv, "k_sd": 0.0, "m_lo": mv, "m_hi": mv})  # fixed k and worth
        grid_km[i, j] = 100 * wmean(res["stop"], res["wt"])  # stop chance
        grid_km_win[i, j] = 100 * wmean(res["success"], res["wt"])  # win chance
display(pd.DataFrame(grid_km, index=[f"k={v}" for v in K_VALS], columns=[f"worth={v:.2f}" for v in M_VALS]).round(1))  # stop table
display(pd.DataFrame(grid_km_win, index=[f"k={v}" for v in K_VALS], columns=[f"worth={v:.2f}" for v in M_VALS]).round(1))  # win table
fig, ax = plt.subplots()  # one chart
im = ax.imshow(grid_km, cmap=TEAL_MAP, vmin=0, vmax=50, aspect="auto", origin="lower")  # colour map
for i in range(len(K_VALS)):  # labels
    for j in range(len(M_VALS)):  # labels
        ax.text(j, i, f"{grid_km[i, j]:.0f}% / {grid_km_win[i, j]:.0f}%", ha="center", va="center", fontsize=7.5,
                color="white" if grid_km[i, j] > 30 else TEXT)  # stop / win
ax.set_xticks(range(len(M_VALS)), [f"{v:.2f}" for v in M_VALS])  # worth ticks
ax.set_yticks(range(len(K_VALS)), [f"{v:.2f}" for v in K_VALS])  # k ticks
ax.set_xlabel("Lipid worth (0.71 = apoB reading, 1.00 = LDL-C at face value)")  # x axis
ax.set_ylabel("Delivery factor k")  # y axis
ax.grid(False)  # no gridlines
cb = fig.colorbar(im, ax=ax)  # colour scale
cb.set_label("Chance of a stop (%)")  # label
show_plot("k_by_worth",
          f"Only when obicetrapib delivers the full statin benefit and LDL-C counts at face value does the stop chance reach "
          f"{grid_km.max():.0f}%. Each cell shows the chance of a stop at the interim / the chance of a MACE-4 win by the full "
          "analysis for a fixed delivery factor k (rows) and lipid worth (columns); colour follows the stop chance. All other "
          "inputs as in the main forecast; 200,000 worlds weighted by BROADWAY's result. Modelled.",
          "Main model; appendix Section A6.")  # save and caption
check("km_max", grid_km.max(), 36, 0.5)
check("km_min", grid_km.min(), 1.9, 0.1)  # quoted below
check("km_max_win", grid_km_win.max(), 84, 0.5)  # quoted below  # quoted below

# %% [markdown]
# **What it shows.** The two unknowns compound. With k = 1 and LDL-C at face value, the stop chance reaches about 36%
# and the win chance about 84%. With k = 0.4 and the apoB reading, the stop chance is about 1.9%.
#
# **What Section A6 showed.** The stop chance ranges from about 2% to about 36% across the plausible corners of the
# two biggest unknowns. The main forecast (10.5%) sits in the lower middle.

# %% [markdown]
# ## Section A7. DSMB discretion and other modelling choices
#
# **The question.** How much do the remaining modelling choices matter: DSMB discretion, the MACE-3 share, the stroke
# share, other exits and the enrolment pattern?
#
# **Why it matters.** Each is a modelling choice. The brief asks to report results even when nothing moves.
#
# **What we do.** We change each choice and re-run. For DSMB discretion, the DSMB stops only a share of the worlds in
# which both tests cross; the rest continue to the final.
#
# **Toy example: discretion.** If both tests cross in 10% of worlds and the DSMB stops 80% of those, the stop chance
# is 8%. The win chance hardly changes, because a trial that crossed at the interim almost always wins at the final.

# %%
u_dsmb = np.random.default_rng(SEED + 4).random(N_WORLDS)  # random draw for the DSMB decision
rows_a7 = []  # results
for q_stop in (1.0, 0.8, 0.6):  # share of crossings the DSMB acts on
    stop_q = W["stop"] & (u_dsmb < q_stop)  # stops that happen
    win_q = stop_q | ((~stop_q) & (W["z4f"] > np.interp(W["t"], T_GRID, FINAL_Z[BASE["rule4"]])))  # win at either look
    rows_a7.append({"change": f"DSMB stops {q_stop:.0%} of crossings", "stop (%)": 100 * wmean(stop_q, WT),
                    "win by full analysis (%)": 100 * wmean(win_q, WT)})  # row
for label, change in [("MACE-3 share 0.45-0.55", {"s3_lo": 0.45, "s3_hi": 0.55}),
                      ("MACE-3 share 0.60-0.70", {"s3_lo": 0.60, "s3_hi": 0.70}),
                      ("Final/interim events 1.20-1.25", {"ratio_lo": 1.20, "ratio_hi": 1.25}),
                      ("Final/interim events 1.30-1.35", {"ratio_lo": 1.30, "ratio_hi": 1.35})]:  # other choices
    res = forecast({**BASE, **change})  # re-run
    rows_a7.append({"change": label, "stop (%)": 100 * wmean(res["stop"], res["wt"]),
                    "win by full analysis (%)": 100 * wmean(res["success"], res["wt"])})  # row
saved_share = STROKE_SHARE  # keep the main value
for v in (0.25, 0.40):  # stroke share of MACE-3
    STROKE_SHARE = v  # change it for this run
    res = forecast(BASE)  # re-run
    rows_a7.append({"change": f"Stroke share of MACE-3 {v:.2f}", "stop (%)": 100 * wmean(res["stop"], res["wt"]),
                    "win by full analysis (%)": 100 * wmean(res["success"], res["wt"])})  # row
STROKE_SHARE = saved_share  # restore the main value
A7 = pd.DataFrame(rows_a7)  # table
display(A7.round(1))  # show it
a7 = A7.set_index("change")  # index
check("dsmb80_stop", a7.loc["DSMB stops 80% of crossings", "stop (%)"], 8.4, 0.1)  # quoted below
check("dsmb80_win", a7.loc["DSMB stops 80% of crossings", "win by full analysis (%)"], 42.5, 0.1)  # quoted below

# %% [markdown]
# The table shows the stop and win chances under each remaining modelling choice; every other input is as in the
# main forecast.
#
# **What it shows.** If the DSMB stops only 80% of the trials in which both tests cross, the stop chance falls from 10.5%
# to about 8.4%, and the win chance by the full analysis stays at about 42.5%. The MACE-3 share, the stroke share and the
# final/interim event ratio each move the stop chance by 1.5 points or less.
#
# **What Section A7 showed.** DSMB discretion lowers the stop chance a little but not the win chance. The other
# modelling choices hardly move either answer.

# %% [markdown]
# ## Section A8. When would the final analysis happen?
#
# **The question.** If the trial continues, when does it reach 25-30% more events?
#
# **Why it matters.** The company expects completion by the end of 2027. The model can check that date.
#
# **What we do.** For each world, the final date is the day the expected event count reaches the final target.
#
# **Toy example: event time.** 9,000 patients have 3.6 events per 100 patient-years: about 320 events a year. 300 more
# events take about 11 months.

# %%
fin_dates = pd.to_datetime(W["date_fin"])  # final date of each world
FIN_MED = fin_dates[np.argsort(fin_dates)][int(N_WORLDS / 2)]  # median final date (unweighted)
months = fin_dates.to_period("M").astype(str)  # month of each final date
counts = pd.Series(WT).groupby(months).sum() / WT.sum() * 100  # weighted share of worlds by month
fig, ax = plt.subplots()  # one chart
ax.bar(range(len(counts)), counts.values, color=GOLD)  # bars
ax.set_xticks(range(len(counts)), counts.index, rotation=60, fontsize=7)  # month labels
ax.set_ylabel("Share of worlds (%)")  # y axis
ax.set_xlabel("Month in which the final event target is reached")  # x axis
end27 = list(counts.index).index("2027-12") if "2027-12" in counts.index else None  # position of December 2027
if end27 is not None:  # mark the end of 2027
    ax.axvline(end27 + 0.5, color=NOTE, ls="--", lw=0.8)  # reference line
    ax.text(end27 + 0.6, counts.max() * 0.9, "End of 2027", color=NOTE, fontsize=7.5)  # label
show_plot("final_date",
          f"The final event target is most often reached in late 2027 or early 2028 (median {FIN_MED:%B %Y}). Bars show the "
          "share of 200,000 simulated worlds (weighted) by the month in which the expected MACE-4 count reaches 1.25-1.30 times "
          "the interim count. The dashed line marks the end of 2027, the company's expected completion. Modelled.",
          "Main model, Section 2; appendix Section A8.")  # save and caption
SHARE_BY_END27 = float(counts[counts.index <= "2027-12"].sum())  # share of worlds done by end of 2027
print(f"Median final date {FIN_MED:%d %b %Y}; share of worlds done by end of 2027: {SHARE_BY_END27:.0f}%")  # print
check("share_end27", SHARE_BY_END27, 5, 1)  # quoted below

# %% [markdown]
# **What it shows.** The model reaches the final event target in about February 2028 (median); only about 5% of worlds
# reach it by the end of 2027. The company expects completion by the end of 2027. The gap of about two months suggests
# that the later event rate is near the top of our range (4.2 per 100 patient-years), or that the interim data cutoff
# was earlier than November 2026. It does not change the forecast much: a later final has a few more events.
#
# **What Section A8 showed.** The model puts the final analysis about two months after the company's "end of 2027".
# This is a small tension between the company's timing and the public event rates, worth watching.

# %% [markdown]
# ## Section A9. Method details
#
# **The question.** What are the exact formulas?
#
# **Why it matters.** A reader who wants to check the code needs the equations in one place.
#
# **What we do.** We list them. Notation: D = number of first events; HR = true hazard ratio; z = test statistic with
# benefit positive; t = information fraction (interim events / final events).
#
# **Toy example: one formula with numbers.** With D = 1,200 and HR = 0.90, the expected z is
# −ln(0.90) × √1,200 / 2 = 1.82.
#
# - **Expected events:** for an enrolment group followed T years, the chance of a first event is
#   λ1/(λ1+μ) (1 − e^−(λ1+μ)min(T,1)) + e^−(λ1+μ) λ2/(λ2+μ) (1 − e^−(λ2+μ)(T−1)) for T > 1.
# - **Test statistic:** z ≈ −ln(HR) √D / 2 + e, with e a standard Normal draw.
# - **Two endpoints:** corr(e3, e4) = √(D3/D4).
# - **Final statistic:** z_final = (√D_i z_i + √(D_f − D_i) z_added) / √D_f.
# - **Interim bars:** p < 0.01 two-sided: z = 2.576; O'Brien-Fleming-type: z = 1.96 / √t; Haybittle-Peto: z = 3.29;
#   Pocock-type: alpha spent = 0.05 ln(1 + (e − 1) t).
# - **Final bar:** the z_f that solves P(z_i < c_i and z_final < z_f) = 0.975 when the drug does nothing.
# - **Effect:** ln HR_type = k × Σ_y w_y × ΔLDL_y (mmol/L) × worth × ln RR_type,y (CTT per mmol/L, year 1 or later).
# - **BROADWAY weight:** exp(−½ ((ln 0.79 − ln HR_BROADWAY,world) / 0.193)²).

# %%
print(f"Toy: expected z = {-np.log(0.90) * np.sqrt(1200) / 2:.2f}")  # toy result

# %% [markdown]
# **What Section A9 showed.** Every number in the main report comes from these few formulas and the inputs in its
# assumptions table.

# %% [markdown]
# ## Section A10. Sources used in this appendix
#
# The appendix uses the sources of the main report (main report, Section 13) and no others. All inputs are loaded by
# running the main report's code.

# %%
print(f"Appendix {VERSION} finished. Figures: {FIG_NO}.")  # end of run
