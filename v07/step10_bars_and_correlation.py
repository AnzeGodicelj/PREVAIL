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
# **Version v07, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case numbers 11 to 14: MACE-4 must reach p < 0.01 and MACE-3 p < 0.025 (both
# two-sided) at the interim; the two tests correlate at 0.71; if the trial continues, MACE-4 must reach z 1.97 at the
# final.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** A result counts as a win only if it is too good to be luck. "Too good" is fixed in advance as a bar on Z. This step turns the company's p-values into bars, shows how the two interim tests move together, and finds the bar for the final analysis.
#
# **Words used here** (see also step 00, Section 4): bar (the Z a result must exceed), two-sided p-value (step 00, Section 4.5), correlation (1 = two results always move together, 0 = they move independently), alpha (the allowed chance of a false win, here 2.5% in the direction of benefit).
#
# **Python used here** (step 00, Section 3 has the basics): `stats.norm.isf(p)` gives the Z that the standard Normal curve exceeds with chance p; `stats.norm.sf(z)` is the reverse. `brentq(f, a, b)` searches between a and b for the value at which the function f gives 0.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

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
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
SEED = VALUE["seed"]  # the model's seed (step 00)
D4I, D4F, D3I = VALUE["d4_interim"], VALUE["d4_final"], VALUE["d3_interim"]  # the base case's event counts (step 01)
print(f"Ledger: {len(LEDGER)} rows; events: MACE-4 {D4I} at the interim, {D4F} at the final; MACE-3 {D3I} at the interim")  # confirm

# %% [markdown]
# ## Step 10. The bars at the interim and the final, and the correlation of the two tests
#
# **The question.** What must the interim and final results show for a win, and how do the two interim tests move
# together?

# %% [markdown]
# ## Section 1. Base case: MACE-4 at p < 0.01 and MACE-3 at p < 0.025, both two-sided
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
Z3_OBF = stats.norm.isf(0.025) / np.sqrt(T)  # the scenario's MACE-3 bar: O'Brien-Fleming-type at t
print(f"MACE-4: z > {Z4:.3f}, observed HR < {HR4_NEEDED:.3f}; MACE-3: z > {Z3:.3f}, observed HR < {HR3_NEEDED:.3f}")  # print
print(f"Alternative MACE-3 bar at t = {T:.3f}: z > {Z3_OBF:.3f} (two-sided p {2 * stats.norm.sf(Z3_OBF):.3f})")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(Z4 - 2.576) < 0.0005 and abs(Z3 - 2.241) < 0.0005  # quoted below
    assert abs(HR4_NEEDED - 0.862) < 0.0005 and abs(HR3_NEEDED - 0.838) < 0.0005  # quoted below
    assert abs(Z3_OBF - 2.213) < 0.0005 and abs(2 * stats.norm.sf(Z3_OBF) - 0.027) < 0.0005  # quoted below

# %% [markdown]
# **What it shows.** With 1,200 events, MACE-4 needs an observed HR below 0.862 (z > 2.576). With 640 events, MACE-3
# needs an observed HR below 0.838 (z > 2.241). The measured-inputs scenario uses an O'Brien-Fleming-type MACE-3 bar at
# t = 0.784: z > 2.213, two-sided p < 0.027, almost the same.
#
# **Counter-evidence.** Neither the sidedness of p < 0.01 nor the MACE-3 bar is public; p < 0.025 comes from private
# meeting notes. A one-sided p < 0.01 (z > 2.326) would make a stop easier; a stricter MACE-3 bar would make it harder.
#
# **What Section 1 showed.** A stop needs an observed MACE-4 HR below 0.862 and an observed MACE-3 HR below 0.838.

# %% [markdown]
# ## Section 2. Base case: the two tests correlate at 0.71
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
RHO_BASE_CASE = 0.71  # the base case's correlation (3 Dec model), checked below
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
print(f"Theory (nested): {RHO_THEORY:.3f}; simulated patients: {RHO_SIM:.3f} (SE {RHO_SE:.3f}); the base case: 0.71")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(RHO_THEORY - 0.730) < 0.0005  # quoted above
    assert abs(RHO_SIM - 0.71) < 3 * RHO_SE + 0.01, RHO_SIM  # the simulation agrees with 0.71 within its noise

# %% [markdown]
# **What it shows.** The simulated correlation is close to the 3 Dec model's 0.71 and a little below the nested
# theory's 0.73, as expected. The measured-inputs scenario uses √(D3 / D4), about 0.71-0.81 in its worlds. Step 14 shows
# that the bars and correlation together move the base case's stop chance by less than 1 point.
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
# final bar; this rule is a modelling choice, the same in the base case and in the measured-inputs scenario.
#
# **Toy example.** Two looks at p < 0.05 each give a false-win chance near 8%, not 5%. A strict first bar spends
# little, so the final bar can stay near 1.96.

# %%
toy = np.random.default_rng(VALUE["toy_seed"]).standard_normal((200_000, 2))  # toy: two independent halves of the evidence
toy_z1, toy_z2 = toy[:, 0], (toy[:, 0] + toy[:, 1]) / np.sqrt(2)  # toy: first look at half the events; final look
print(f"Toy: two looks at p < 0.05 give a false-win chance of {np.mean((np.abs(toy_z1) > 1.96) | (np.abs(toy_z2) > 1.96)):.1%}")  # about 8%
cov = [[1, np.sqrt(T)], [np.sqrt(T), 1]]  # correlation of the interim and final Z under no effect
def miss(final_bar):  # how far a candidate final bar is from keeping the false-win chance at 2.5%
    no_false_win = stats.multivariate_normal([0, 0], cov).cdf([Z4, final_bar])  # chance, under no effect, that neither look crosses its bar
    return no_false_win - 0.975  # zero when the chance of a false win at either look is exactly 2.5%
Z_FINAL = brentq(miss, 1.5, 3.0)  # the final bar
HR_FINAL_NEEDED = np.exp(-2 * Z_FINAL / np.sqrt(D4F))  # observed MACE-4 HR needed at the final
print(f"Final bar at t = {T:.3f}: z > {Z_FINAL:.3f} (two-sided p {2 * stats.norm.sf(Z_FINAL):.3f}); observed HR < {HR_FINAL_NEEDED:.3f} with {D4F} events")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(Z_FINAL - 1.97) < 0.005 and abs(HR_FINAL_NEEDED - 0.904) < 0.001, (Z_FINAL, HR_FINAL_NEEDED)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
D = np.linspace(400, 2000, 200)  # event counts
for z, style, label in [(Z_FINAL, dict(color=INK, lw=1.6, ls=":"), "MACE-4 final, z > 1.97"), (Z3, dict(color=INK, lw=1.6, ls="--"), "MACE-3 interim, p < 0.025"),
                        (Z4, dict(color=INK, lw=1.6), "MACE-4 interim, p < 0.01")]:  # three bars, top to bottom
    ax.plot(D, np.exp(-2 * z / np.sqrt(D)), label=label, **style)  # observed HR needed at each event count
ax.plot([], [], "o", color=GOLD, ms=7, mec="white", mew=1.0, label="The base case's event counts")  # legend entry for the gold dots
for d, z, xy_text in [(D3I, Z3, (720, 0.775)), (D4I, Z4, (1290, 0.800)), (D4F, Z_FINAL, (1640, 0.845))]:  # the base case's event counts and label places
    hr_needed = np.exp(-2 * z / np.sqrt(d))  # the observed HR needed at the base case's count
    ax.plot(d, hr_needed, "o", color=GOLD, ms=7, mec="white", mew=1.0, zorder=3)  # gold: the base case
    ax.annotate(f"{d:,} events: {hr_needed:.3f}", xy=(d, hr_needed), xytext=xy_text, fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=NOTE, lw=0.7))  # value with a thin leader
ax.legend(loc="upper left")  # which line is which
ax.set_xlim(400, 2000)  # x range
ax.set_ylim(0.75, 0.94)  # y range
ax.set_xlabel("Events in the test")  # x axis
ax.set_ylabel("Observed HR needed to cross\n(lower = harder)")  # y axis
ax.set_title("MACE-3 has half the events, so it needs a better observed HR than MACE-4 despite its lower bar")  # takeaway
fig.savefig(FIG_DIR / "fig01_bars.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_bars.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** With the base case's event counts, a stop needs an observed MACE-4 HR below 0.862 and an observed MACE-3 HR
# below 0.838; a final win needs an observed MACE-4 HR below 0.904. Lines: observed hazard ratio needed to cross each
# bar, by number of events in the test (exp(−2z/√D)): MACE-4 interim (solid black), MACE-3 interim (dashed black),
# MACE-4 final (dotted black). Gold dots: the base case's counts (1,200 MACE-4 and 640 MACE-3 at the interim; 1,530 MACE-4 at
# the final). Modelled from the company's p < 0.01, the user's meeting notes (p < 0.025) and the
# 2.5% one-sided rule. Source: transcript 30 Nov 2026; Goldman Sachs conference 9 Jun 2026.
#
# **What it shows.** MACE-3 has half the events, so even with a lower bar it needs a better observed HR than MACE-4.
# That is why the base case's stronger MACE-3 effect (step 09) matters. The final bar is close to the usual p < 0.05 because
# the interim bar spends little of the false-win chance.
#
# **What Section 3 showed.** If the trial continues, a final win needs MACE-4 at z > 1.97 (two-sided p < 0.049): an
# observed HR below 0.904 with 1,530 events.

# %% [markdown]
# ## Section 4. The double requirement, seen in 2,000 simulated interims
#
# **The question.** How do the two bars and the 0.71 correlation work together?
#
# **What we do.** We draw the interim pair (Z4, Z3) many times at two fixed truths: the base case's central MACE-4 HR of 0.80
# and the measured-inputs scenario's median of 0.92 (MACE-3 HR 0.04 lower in both, as in step 09), with the base case's bars and
# correlation. A stop needs the point in the top-right corner: Z4 above 2.576 and Z3 above 2.241.

# %%
pair_rng = np.random.default_rng(SEED + 11)  # random stream for this section
n_pairs = 100_000  # interims per truth for the shares; the chart shows the first 2,000
e4 = pair_rng.standard_normal(n_pairs)  # MACE-4 noise
e3 = RHO_BASE_CASE * e4 + np.sqrt(1 - RHO_BASE_CASE ** 2) * pair_rng.standard_normal(n_pairs)  # MACE-3 noise, correlated 0.71
PAIRS_Z = {}  # (Z4, Z3) and the stop share for each truth
for label, hr4 in [("base case centre", 0.80), ("scenario median", 0.92)]:  # the two truths
    z4 = -np.log(hr4) * np.sqrt(D4I) / 2 + e4  # interim MACE-4 Z
    z3 = -np.log(hr4 - 0.04) * np.sqrt(D3I) / 2 + e3  # interim MACE-3 Z
    PAIRS_Z[label] = (z4, z3, np.mean((z4 > Z4) & (z3 > Z3)), np.mean(z4 > Z4))  # Z values, stop share, MACE-4-alone share
    print(f"True HR {hr4}: stop {PAIRS_Z[label][2]:.1%}; MACE-4 alone crosses {PAIRS_Z[label][3]:.1%}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(PAIRS_Z["base case centre"][2] - 0.84) < 0.005 and abs(PAIRS_Z["scenario median"][2] - 0.10) < 0.01, [v[2] for v in PAIRS_Z.values()]  # quoted below
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), sharex=True, sharey=True, gridspec_kw={"wspace": 0.06})  # two panels, shared axes
for ax, (label, hr4, colour) in zip(axes, [("base case centre", 0.80, GOLD), ("scenario median", 0.92, NOTE)]):  # one panel per truth
    z4, z3, p_stop, p4 = PAIRS_Z[label]  # this truth's draws
    ax.fill_between([Z4, 8.5], Z3, 8.5, color=TEAL, alpha=0.12, lw=0)  # stop region: both above their bars
    ax.scatter(z4[:2000], z3[:2000], s=4, color=colour, alpha=0.5, lw=0)  # 2,000 simulated interims
    ax.axvline(Z4, color=INK, lw=0.9)  # MACE-4 bar
    ax.axhline(Z3, color=INK, lw=0.9, ls="--")  # MACE-3 bar
    ax.text(8.3, 8.2, f"Stop: {p_stop:.0%}", fontsize=8, color=INK, ha="right", va="top")  # stop share in the corner
    ax.text(-2.3, 8.2, f"True MACE-4 HR {hr4:.2f}\n({label.replace('alternative', 'measured-inputs scenario')})", fontsize=8, color=INK, va="top")  # panel label
    ax.set_xlim(-2.5, 8.5)  # Z4 range
    ax.set_ylim(-2.5, 8.5)  # Z3 range
    ax.set_xlabel("Interim MACE-4 Z (Z4)")  # x axis
axes[0].set_ylabel("Interim MACE-3 Z (Z3)")  # y axis, once
axes[0].text(Z4 + 0.1, -2.3, "MACE-4 bar 2.576", fontsize=8, color=INK)  # bar label
axes[1].text(8.3, Z3 + 0.15, "MACE-3 bar 2.241", fontsize=8, color=INK, ha="right")  # bar label, in the right panel's empty corner
axes[0].set_title("A stop needs both tests in the top-right corner: likely at HR 0.80, rare at 0.92")  # takeaway
fig.savefig(FIG_DIR / "fig02_double_requirement.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_double_requirement.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** At the base case's central effect (true MACE-4 HR 0.80) about 84% of interims land in the stop corner; at the
# measured-inputs scenario's median (0.92) about 10% do. Dots: 2,000 simulated interim results (Z4, Z3) at each fixed truth,
# with 1,200 MACE-4 and 640 MACE-3 events, MACE-3 HR 0.04 below MACE-4's, and correlation 0.71; shares from 100,000
# draws. Teal-shaded corner: both tests above their bars (solid line: MACE-4 bar; dashed line: MACE-3 bar).
# Simulation. Source: steps 01, 09, 10.
#
# **What it shows.** The cloud of results is a tilted ellipse because the two tests share most of their events. At
# HR 0.80 the cloud sits mostly in the stop corner; at 0.92 it straddles both bars, and points that pass the MACE-4
# bar often miss the MACE-3 bar.
#
# **What Section 4 showed.** The double requirement and the correlation together turn a true effect into a stop
# chance: about 84% at HR 0.80 and about 10% at HR 0.92.

# %% [markdown]
# ### Check yourself
#
# 1. Turn "p < 0.01, two-sided" into a bar on Z, and into the observed hazard ratio that 1,200 events need.
#
# <details><summary>Answer</summary>
#
# Half of 0.01 lies in each tail, so Z > 2.576. Observed HR < exp(−2 × 2.576 / √1,200) = 0.862.
#
# </details>
#
# 2. The two interim tests correlate at 0.71. Does that make a stop more or less likely than if they were independent?
#
# <details><summary>Answer</summary>
#
# More likely. When MACE-4 has a lucky draw, MACE-3 usually has one too, so both cross together more often than two independent tests would.
#
# </details>
#
# 3. Why is the final bar 1.97 and not 1.96?
#
# <details><summary>Answer</summary>
#
# The interim look already used a small part of the allowed 2.5% chance of a false win. The final bar is raised slightly so that the two looks together stay at 2.5%.
#
# </details>
#
# ### Try one change
#
# The company did not say whether p < 0.01 is two-sided. **Predict:** if it were one-sided, would MACE-4 need a better or a worse observed hazard ratio? The next cell computes both.

# %%
for label, z_bar in [("two-sided", stats.norm.isf(0.01 / 2)), ("one-sided", stats.norm.isf(0.01))]:  # the two readings of p < 0.01
    print(f"p < 0.01 {label}: Z > {z_bar:.3f}; observed MACE-4 HR < {np.exp(-2 * z_bar / np.sqrt(D4I)):.3f} with {D4I} events")  # bar and the HR it needs

# %% [markdown]
# **Answer.** A one-sided reading is the easier bar (Z > 2.326, HR below about 0.874). The base case uses the stricter two-sided reading.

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
rows["alternative"] = rows["alternative"].map(json.dumps)  # the scenario's value as JSON text
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str)  # earlier rows
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 10 showed.** A stop needs observed HRs below 0.862 (MACE-4, 1,200 events) and 0.838 (MACE-3, 640
# events); the two tests correlate at about 0.71. A final win needs an observed MACE-4 HR below 0.904 with 1,530 events.
