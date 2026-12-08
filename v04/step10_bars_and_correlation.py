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
# # PREVAIL step 10: The bars at the interim and the final, and the correlation of the two tests
#
# **Version v04, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The main forecast is case A (step 00); the forecast of v03 is the measured alternative.
#
# **What this step solves.** Case A numbers 11 to 14: MACE-4 must reach p < 0.01 and MACE-3 p < 0.025 (both
# two-sided) at the interim; the two tests correlate at 0.71; if the trial continues, MACE-4 must reach z 1.97 at the
# final.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # Normal distribution
from scipy.optimize import brentq  # find where a function crosses zero
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display  # show tables

THIS_STEP = "10"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, NOTE = "#442142", "#3F8373", "#B4A87D", "#585858"  # placebo, obicetrapib, third series, notes
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
SEED = VALUE["seed"]  # the model's seed (step 00)
D4I, D4F, D3I = VALUE["d4_interim"], VALUE["d4_final"], VALUE["d3_interim"]  # case A's event counts (step 01)
print(f"Ledger: {len(LEDGER)} rows; events: MACE-4 {D4I} at the interim, {D4F} at the final; MACE-3 {D3I} at the interim")  # confirm

# %% [markdown]
# ## Step 10. The bars at the interim and the final, and the correlation of the two tests
#
# **The question.** What must the interim and final results show for a win, and how do the two interim tests move
# together?

# %% [markdown]
# ## Section 1. Case A: MACE-4 at p < 0.01 and MACE-3 at p < 0.025, both two-sided
#
# **Why it matters.** The bars turn a true effect into a chance of a stop. A bar is a z value: a result counts only if
# its Z (step 02) is above the bar.
#
# **Where it comes from.** MACE-4: management said "a p-value less than 0.01" (transcript, 30 November 2026; company
# statement; two-sided assumed). MACE-3: p < 0.025 two-sided, from the user's notes of a management meeting on
# 2 December 2026 (meeting notes; not public). The CEO said in June that MACE-3's bar is lower than MACE-4's ("not as
# much as the four point") but still "a very significant P-value" (Goldman Sachs conference, 9 June 2026).
#
# **What we do.** We turn each p-value into a z bar, and the z bar into the observed hazard ratio it needs:
# HR needed = exp(−2 × z / √D), from Z ≈ −ln(HR) × √D / 2 (step 02).
#
# **Toy example.** p < 0.05 two-sided is z > 1.96. With 100 events the observed HR must be below
# exp(−2 × 1.96 / 10) = 0.68.

# %%
print(f"Toy: exp(-2 x 1.96 / sqrt(100)) = {np.exp(-2 * 1.96 / 10):.2f}")  # toy result
Z4 = stats.norm.isf(0.01 / 2)  # MACE-4 bar: p < 0.01 two-sided
Z3 = stats.norm.isf(0.025 / 2)  # MACE-3 bar: p < 0.025 two-sided
HR4_NEEDED = np.exp(-2 * Z4 / np.sqrt(D4I))  # observed MACE-4 HR needed with 1,200 events
HR3_NEEDED = np.exp(-2 * Z3 / np.sqrt(D3I))  # observed MACE-3 HR needed with 640 events
T = D4I / D4F  # information fraction: share of the final events seen at the interim
Z3_OBF = stats.norm.isf(0.025) / np.sqrt(T)  # the alternative's MACE-3 bar: O'Brien-Fleming-type at t
print(f"MACE-4: z > {Z4:.3f}, observed HR < {HR4_NEEDED:.3f}; MACE-3: z > {Z3:.3f}, observed HR < {HR3_NEEDED:.3f}")  # print
print(f"Alternative MACE-3 bar at t = {T:.3f}: z > {Z3_OBF:.3f} (two-sided p {2 * stats.norm.sf(Z3_OBF):.3f})")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(Z4 - 2.576) < 0.0005 and abs(Z3 - 2.241) < 0.0005  # quoted below
    assert abs(HR4_NEEDED - 0.862) < 0.0005 and abs(HR3_NEEDED - 0.838) < 0.0005  # quoted below
    assert abs(Z3_OBF - 2.213) < 0.0005 and abs(2 * stats.norm.sf(Z3_OBF) - 0.027) < 0.0005  # quoted below

# %% [markdown]
# **What it shows.** With 1,200 events, MACE-4 needs an observed HR below 0.862 (z > 2.576). With 640 events, MACE-3
# needs an observed HR below 0.838 (z > 2.241). The measured alternative uses an O'Brien-Fleming-type MACE-3 bar at
# t = 0.784: z > 2.213, two-sided p < 0.027, almost the same.
#
# **Counter-evidence.** Neither the sidedness of p < 0.01 nor the MACE-3 bar is public; p < 0.025 comes from private
# meeting notes. A one-sided p < 0.01 (z > 2.326) would make a stop easier; a stricter MACE-3 bar would make it harder.
#
# **What Section 1 showed.** A stop needs an observed MACE-4 HR below 0.862 and an observed MACE-3 HR below 0.838.

# %% [markdown]
# ## Section 2. Case A: the two tests correlate at 0.71
#
# **The question.** If MACE-4 has a lucky draw, how likely is MACE-3 to have one too?
#
# **Why it matters.** Most MACE-3 events are also MACE-4 events, so the two tests share noise. A stop needs both.
# Positive correlation makes "both cross" more likely than if they were independent.
#
# **Where it comes from.** The 3 Dec model, with simulated patients (modelled).
#
# **What we do.** For nested endpoints the theory gives correlation √(D3 / D4) = √(640 / 1,200) = 0.73. Patients whose
# first MACE-4 event is a revascularization can still have a later MI or stroke, which counts for MACE-3 but not for
# MACE-4; those events are not shared, so the correlation is a little lower. We check this with 400 simulated
# null trials of 9,541 patients each.
#
# **Toy example: shared events.** If two tests share 600 of their events and have 1,200 and 700 events, their
# correlation is about 600 / √(1,200 × 700) = 0.65.

# %%
print(f"Toy: 600 / sqrt(1200 x 700) = {600 / np.sqrt(1200 * 700):.2f}")  # toy result
RHO_THEORY = np.sqrt(D3I / D4I)  # correlation if every MACE-3 event were a first MACE-4 event
sim_rng = np.random.default_rng(SEED + 10)  # random stream for this check
N = VALUE["n_patients"]  # 9,541 patients
n_sims = 400  # simulated trials (a fast check, not a forecast)
admin = sim_rng.uniform(2.6, 4.7, N)  # years of follow-up at the interim (enrolment spread over 26 months)
arm = np.tile([1, 0], N // 2 + 1)[:N]  # 1:1 arms
rate_hard, rate_rev = 0.53 * 0.038, 0.47 * 0.038  # yearly rates of hard events and of revascularization alone (no drug effect)
z_pairs = []  # (Z4, Z3) of each simulated trial
for _ in range(n_sims):  # one simulated trial at a time
    t_hard = sim_rng.exponential(1 / rate_hard, N)  # time of the first hard event (MACE-3)
    t_rev = sim_rng.exponential(1 / rate_rev, N)  # time of a first revascularization
    z_trial = []  # this trial's two Z values
    for t_ev in (np.minimum(t_hard, t_rev), t_hard):  # MACE-4 = first of the two; MACE-3 = first hard event
        t_obs = np.minimum(t_ev, admin)  # time last seen
        ev = (t_ev <= admin).astype(int)  # 1 if the event came before the cutoff
        o = np.argsort(t_obs)  # sort by time
        share = np.cumsum(arm[o][::-1])[::-1] / (N - np.arange(N))  # obicetrapib share of each risk set
        score = np.sum(ev[o] * share) - np.sum(ev[o] * arm[o])  # expected minus observed obicetrapib events
        z_trial.append(score / np.sqrt(np.sum(ev[o] * share * (1 - share))))  # log-rank Z
    z_pairs.append(z_trial)  # keep the pair
z_pairs = np.array(z_pairs)  # shape (400, 2)
RHO_SIM = float(np.corrcoef(z_pairs[:, 0], z_pairs[:, 1])[0, 1])  # correlation across simulated trials
RHO_SE = (1 - RHO_SIM ** 2) / np.sqrt(n_sims)  # its approximate standard error
print(f"Theory (nested): {RHO_THEORY:.3f}; simulated patients: {RHO_SIM:.3f} (SE {RHO_SE:.3f}); case A: 0.71")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(RHO_THEORY - 0.730) < 0.0005  # quoted above
    assert abs(RHO_SIM - 0.71) < 3 * RHO_SE + 0.01, RHO_SIM  # the simulation agrees with 0.71 within its noise

# %% [markdown]
# **What it shows.** The simulated correlation is close to the 3 Dec model's 0.71 and a little below the nested
# theory's 0.73, as expected. The measured alternative uses √(D3 / D4), about 0.71-0.81 in its worlds. Step 14 shows
# that the bars and correlation together move case A's stop chance by less than 1 point.
#
# **What Section 2 showed.** The two interim tests share most of their events; a correlation of 0.71 fits a
# patient-level simulation.

# %% [markdown]
# ## Section 3. The final bar: z 1.97
#
# **The question.** If the trial continues, what must MACE-4 show at the final analysis?
#
# **Why it matters.** Two looks give two chances of a false win. The final bar must keep the overall false-win chance
# at 2.5% one-sided (5% two-sided), the usual standard.
#
# **What we do.** Under no effect, the interim Z1 and the final Z2 are Normal with correlation √t (they share the
# interim events). We find the final bar c2 so that P(Z1 > 2.576 or Z2 > c2) = 2.5%. The company has not published its
# final bar; this rule is a modelling choice, the same in both forecasts.
#
# **Toy example.** Two looks at p < 0.05 each give a false-win chance near 8%, not 5%. A strict first bar spends
# little, so the final bar can stay near 1.96.

# %%
toy = np.random.default_rng(VALUE["toy_seed"]).standard_normal((200_000, 2))  # toy: two independent halves of the evidence
toy_z1, toy_z2 = toy[:, 0], (toy[:, 0] + toy[:, 1]) / np.sqrt(2)  # toy: first look at half the events; final look
print(f"Toy: two looks at p < 0.05 give a false-win chance of {np.mean((np.abs(toy_z1) > 1.96) | (np.abs(toy_z2) > 1.96)):.1%}")  # about 8%
cov = [[1, np.sqrt(T)], [np.sqrt(T), 1]]  # correlation of the interim and final Z under no effect
miss = lambda c2: stats.multivariate_normal([0, 0], cov).cdf([Z4, c2]) - 0.975  # chance of no false win, minus 97.5%
Z_FINAL = brentq(miss, 1.5, 3.0)  # the final bar
HR_FINAL_NEEDED = np.exp(-2 * Z_FINAL / np.sqrt(D4F))  # observed MACE-4 HR needed at the final
print(f"Final bar at t = {T:.3f}: z > {Z_FINAL:.3f} (two-sided p {2 * stats.norm.sf(Z_FINAL):.3f}); observed HR < {HR_FINAL_NEEDED:.3f} with {D4F} events")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(Z_FINAL - 1.97) < 0.005 and abs(HR_FINAL_NEEDED - 0.904) < 0.001, (Z_FINAL, HR_FINAL_NEEDED)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
D = np.linspace(400, 2000, 200)  # event counts
for z, colour, style, label, x_lab in [(Z4, PLUM, "-", "MACE-4 interim, p < 0.01", 1980), (Z3, TEAL, "-", "MACE-3 interim, p < 0.025", 1980),
                                       (Z_FINAL, "#7A6F45", "-", "MACE-4 final, z 1.97", 1980)]:  # three bars (darker gold for readable text)
    ax.plot(D, np.exp(-2 * z / np.sqrt(D)), color=colour, ls=style, lw=1.5)  # observed HR needed at each event count
    ax.text(x_lab, np.exp(-2 * z / np.sqrt(x_lab)) + 0.006, label, color=colour, fontsize=7.5, ha="right")  # label
for d, z, colour, text_colour, dx, dy, ha in [(D4I, Z4, PLUM, PLUM, 0, -0.016, "center"), (D3I, Z3, TEAL, TEAL, -25, 0.006, "right"),
                                              (D4F, Z_FINAL, GOLD, "#7A6F45", 0, 0.009, "center")]:  # case A's event counts and label offsets
    ax.plot(d, np.exp(-2 * z / np.sqrt(d)), "o", color=colour, ms=6)  # the bar at case A's count
    ax.text(d + dx, np.exp(-2 * z / np.sqrt(d)) + dy, f"{d:,}: {np.exp(-2 * z / np.sqrt(d)):.3f}", color=text_colour, fontsize=7.5, ha=ha)  # value
ax.set_xlim(400, 2000)  # x range
ax.set_ylim(0.75, 0.95)  # y range
ax.set_xlabel("Events in the test (count)")  # x axis
ax.set_ylabel("Observed hazard ratio needed to cross")  # y axis
fig.savefig(FIG_DIR / "fig01_bars.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_bars.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** With case A's event counts, a stop needs an observed MACE-4 HR below 0.862 and an observed MACE-3 HR
# below 0.838; a final win needs an observed MACE-4 HR below 0.904. Lines: observed hazard ratio needed to cross each
# bar, by number of events in the test (exp(−2z/√D)). Dots: case A's counts (1,200 MACE-4 and 640 MACE-3 at the
# interim; 1,530 MACE-4 at the final). Modelled from the company's p < 0.01, the user's meeting notes (p < 0.025) and the
# 2.5% one-sided rule. Source: transcript 30 Nov 2026; Goldman Sachs conference 9 Jun 2026.
#
# **What it shows.** MACE-3 has half the events, so even with a lower bar it needs a better observed HR than MACE-4.
# That is why case A's stronger MACE-3 effect (step 09) matters. The final bar is close to the usual p < 0.05 because
# the interim bar spends little of the false-win chance.
#
# **What Section 3 showed.** If the trial continues, a final win needs MACE-4 at z > 1.97 (two-sided p < 0.049): an
# observed HR below 0.904 with 1,530 events.

# %% [markdown]
# ### What step 10 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("z4_interim_bar", round(float(Z4), 6), "z (p < 0.01 two-sided)", "company statement; sidedness assumed", "transcript 30 Nov 2026", "same"),
    ("z3_interim_bar", round(float(Z3), 6), "z (p < 0.025 two-sided)", "meeting notes; company statement (lower than MACE-4's)", "user's notes 2 Dec 2026; Goldman Sachs conference 9 Jun 2026", "O'Brien-Fleming-type: 1.96 / sqrt(t)"),
    ("corr_mace4_mace3", 0.71, "correlation of the two interim Z values", "modelled", "3 Dec model; Step 10 simulation", "sqrt(D3 / D4)"),
    ("z_final_bar", round(float(Z_FINAL), 6), "z at the final (2.5% one-sided overall)", "modelled", "Step 10", "same rule"),
    ("hr_needed", {"mace4_interim": round(float(HR4_NEEDED), 4), "mace3_interim": round(float(HR3_NEEDED), 4), "mace4_final": round(float(HR_FINAL_NEEDED), 4)}, "observed HR needed to cross", "modelled", "Step 10", "0.862 / 0.845 / about 0.905"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per input
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text
rows["alternative"] = rows["alternative"].map(json.dumps)  # the alternative's value as JSON text
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str)  # earlier rows
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 10 showed.** A stop needs observed HRs below 0.862 (MACE-4, 1,200 events) and 0.838 (MACE-3, 640
# events); the two tests correlate at about 0.71. A final win needs an observed MACE-4 HR below 0.904 with 1,530 events.
