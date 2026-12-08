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
# # PREVAIL step 11: Interim and final boundaries
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** Which observed hazard ratios clear the interim bars, what the final bar is, and how likely both endpoints are to cross together.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("11", globals())  # run steps 01 to 10 silently, once per kernel
THIS_STEP = "11"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 11. Interim and final boundaries
#
# **The question.** Which observed hazard ratios clear the interim bars, what the final bar is, and how likely both endpoints are to cross together.

# %% [markdown]
# ## Section 7. The interim boundary
#
# **The question.** Which observed hazard ratios would clear the interim bar for MACE-4 and for MACE-3?
#
# **Why it matters.** The boundary turns the noisy interim result into "stop" or "continue". The company disclosed
# "p < 0.01" for MACE-4 but not the sidedness, the MACE-3 threshold or the final rule.
#
# **What we do.** We list plausible group-sequential boundaries. A **group-sequential design** looks at the data more
# than once and spends part of the allowed false-positive chance (**alpha**, here 5% two-sided, or 2.5% for benefit) at
# each look. **O'Brien-Fleming-type spending** spends very little early; **Haybittle-Peto** uses p < 0.001 at the
# interim; **Pocock-type** spends more early. The **information fraction** t is the interim events divided by the final
# events: about 1 / 1.275 = 0.78 here.
#
# **Toy example: an interim boundary.** A trial looks twice and tests at p < 0.05 both times. If the drug does
# nothing, the chance of a false win is not 5% but about 8%, because there are two chances to be lucky. A boundary
# fixes this: a stricter bar at the first look keeps the total near 5%.

# %%
toy_sims = toy_rng.standard_normal((200_000, 2))  # toy: two independent pieces of evidence under no effect
toy_z1 = toy_sims[:, 0]  # toy: first look after half the events
toy_z2 = (toy_sims[:, 0] + toy_sims[:, 1]) / np.sqrt(2)  # toy: final look after all events
toy_false = np.mean((np.abs(toy_z1) > 1.96) | (np.abs(toy_z2) > 1.96))  # toy: false wins with p < 0.05 at both looks
print(f"Toy: two looks at p < 0.05 give a false-win chance of {toy_false:.1%}")  # toy result

# %% [markdown]
# **Toy example: alpha spending.** O'Brien-Fleming-type spending at information fraction t uses a boundary of
# z = 1.96 / √t at the first look. At t = 0.5, z = 2.77 (p = 0.0056 two-sided). At t = 0.78, z = 2.22 (p = 0.026).
# Late in the trial, little alpha is left to "save", so the interim bar is not much stricter than the final one.

# %%
for toy_t in (0.5, 0.78):  # toy: two information fractions
    toy_z = 1.959964 / np.sqrt(toy_t)  # toy: O'Brien-Fleming-type boundary
    print(f"t = {toy_t}: z = {toy_z:.2f}, two-sided p = {2 * stats.norm.sf(toy_z):.4f}")  # toy result

# %%
Z975 = stats.norm.ppf(0.975)  # 1.96: z for 2.5% one-sided


def interim_z(rule, t):
    """Interim boundary (z, benefit direction) for a named rule at information fraction t (array allowed)."""
    t = np.asarray(t, dtype=float)  # accept numbers or arrays
    if rule == "p01_two_sided":  # p < 0.01 two-sided (company statement, sidedness assumed)
        return np.full_like(t, stats.norm.isf(0.005))  # z = 2.576
    if rule == "p01_one_sided":  # p < 0.01 one-sided
        return np.full_like(t, stats.norm.isf(0.01))  # z = 2.326
    if rule == "haybittle_peto":  # p < 0.001 two-sided
        return np.full_like(t, stats.norm.isf(0.0005))  # z = 3.29
    if rule == "obrien_fleming":  # Lan-DeMets O'Brien-Fleming-type spending, 5% two-sided overall
        return Z975 / np.sqrt(t)  # z = 1.96 / sqrt(t)
    if rule == "pocock":  # Lan-DeMets Pocock-type spending, 5% two-sided overall
        return stats.norm.isf(0.05 * np.log(1 + (np.e - 1) * t) / 2)  # z from the alpha spent by t
    if rule == "p05_two_sided":  # p < 0.05 two-sided (nominal significance)
        return np.full_like(t, Z975)  # z = 1.96
    raise ValueError(rule)  # unknown rule


def final_z(rule, t):
    """Final boundary that keeps the overall false-win chance at 2.5% (benefit side), given the interim rule."""
    c1 = float(interim_z(rule, t))  # interim boundary
    x = np.linspace(-9, c1, 6001)  # grid for the interim statistic below its boundary
    def miss(c2):  # chance of no win at either look, minus 97.5%
        inner = stats.norm.cdf((c2 - np.sqrt(t) * x) / np.sqrt(1 - t))  # chance the final stays below c2, given the interim
        return np.trapezoid(stats.norm.pdf(x) * inner, x) - 0.975  # integrate over the interim statistic
    if miss(8.0) < 0:  # the interim bar already spends all of the 2.5%
        return np.inf  # nothing is left for the final
    return brentq(miss, 1.0, 8.0)  # solve for the final boundary


RULES = ["p01_two_sided", "p01_one_sided", "haybittle_peto", "obrien_fleming", "pocock", "p05_two_sided"]  # rules we model
T_GRID = np.round(np.arange(0.70, 0.86, 0.005), 3)  # information fractions to tabulate
FINAL_Z = {r: np.array([final_z(r, tt) for tt in T_GRID]) for r in RULES}  # final boundary for each rule and t
T_TYPICAL = 1 / 1.275  # typical information fraction (interim / final events)
D4_TYPICAL, D3_TYPICAL = 1200, round(1200 * 0.575)  # round event counts for the table (MACE-3 share 0.575)
rows = []  # one row per rule
for r in RULES:  # build the boundary table
    zi = float(interim_z(r, T_TYPICAL))  # interim z
    zf = float(np.interp(T_TYPICAL, T_GRID, FINAL_Z[r]))  # final z
    rows.append({"rule": r, "interim z": zi, "interim two-sided p": 2 * stats.norm.sf(zi),
                 "observed HR needed, MACE-4 (1,200 events)": np.exp(-2 * zi / np.sqrt(D4_TYPICAL)),
                 "observed HR needed, MACE-3 (690 events)": np.exp(-2 * zi / np.sqrt(D3_TYPICAL)),
                 "final z": zf, "final two-sided p": 2 * stats.norm.sf(zf),
                 "observed HR needed at final, MACE-4 (1,530 events)": np.exp(-2 * zf / np.sqrt(1530))})  # table row
BOUNDARIES = pd.DataFrame(rows)  # the table
display(BOUNDARIES.round(4))  # show it
BOUNDARIES.to_csv(OUT_DIR / "table_boundaries.csv", index=False)  # save it
b = BOUNDARIES.set_index("rule")  # index by rule
check("hr_needed_m4_main", b.loc["p01_two_sided", "observed HR needed, MACE-4 (1,200 events)"], 0.862, 0.001)  # quoted below
check("hr_needed_m3_obf", b.loc["obrien_fleming", "observed HR needed, MACE-3 (690 events)"], 0.845, 0.001)  # quoted below
check("hr_needed_m3_main", b.loc["p01_two_sided", "observed HR needed, MACE-3 (690 events)"], 0.822, 0.001)  # quoted below
check("final_p_main", b.loc["p01_two_sided", "final two-sided p"], 0.049, 0.001)  # quoted below

# %% [markdown]
# The table shows, for each boundary rule at information fraction 0.78, the interim z and p, the observed hazard
# ratio needed to cross with 1,200 MACE-4 or 690 MACE-3 events, and the final boundary that keeps the overall
# false-win chance at 2.5% for benefit.

# %%
fig, ax = plt.subplots()  # one chart
labels = {"p01_two_sided": "p < 0.01 two-sided (main, MACE-4)", "p01_one_sided": "p < 0.01 one-sided",
          "haybittle_peto": "Haybittle-Peto, p < 0.001", "obrien_fleming": "O'Brien-Fleming-type (main, MACE-3)",
          "pocock": "Pocock-type", "p05_two_sided": "p < 0.05 two-sided"}  # readable names
ypos = np.arange(len(RULES))[::-1]  # rows
ax.plot(BOUNDARIES["observed HR needed, MACE-4 (1,200 events)"], ypos, "o", color=GOLD, ms=6)  # MACE-4 needed HR
ax.plot(BOUNDARIES["observed HR needed, MACE-3 (690 events)"], ypos, "s", color=TEXT, ms=5)  # MACE-3 needed HR
for y, r in zip(ypos, RULES):  # labels
    ax.text(0.905, y, labels[r], va="center", fontsize=8)  # rule name
ax.text(BOUNDARIES["observed HR needed, MACE-4 (1,200 events)"].iloc[0], ypos[0] + 0.45, "MACE-4", color=GOLD, ha="center", fontsize=8)  # series label
ax.text(BOUNDARIES["observed HR needed, MACE-3 (690 events)"].iloc[0], ypos[0] + 0.45, "MACE-3", color=TEXT, ha="center", fontsize=8)  # series label
ax.axvline(0.79, color=NOTE, ls="--", lw=0.8)  # BROADWAY exploratory HR
ax.text(0.79, -0.85, "BROADWAY 0.79", color=NOTE, ha="center", fontsize=7.5)  # label
ax.set_xlim(0.76, 1.0)  # x range
ax.set_ylim(-1.1, len(RULES) - 0.3)  # y range
ax.set_yticks([])  # no y ticks
ax.set_xlabel("Observed hazard ratio needed to cross at the interim")  # x axis
show_plot("boundaries",
          "To cross the interim bar, the observed MACE-4 hazard ratio must be about 0.86 or lower, and MACE-3 about "
          "0.82 to 0.88, depending on the rule. Gold dots: observed MACE-4 HR needed with 1,200 events; black squares: "
          "observed MACE-3 HR needed with 690 events, for each boundary rule at information fraction 0.78. The dashed "
          "line marks BROADWAY's exploratory 1-year HR. The main forecast uses p < 0.01 two-sided for MACE-4 and the "
          "O'Brien-Fleming-type bar for MACE-3. Calculation.",
          "Boundary formulas in Section 7; p < 0.01 from the transcript of 30 Nov 2026.")  # save and caption

# %% [markdown]
# **What it shows.** With the main rule (p < 0.01 two-sided, a modelling choice for the unstated sidedness), MACE-4
# crosses if its observed HR is 0.862 or lower with 1,200 events. The final analysis then needs two-sided p < 0.049.
# For MACE-3, the threshold is not public; the CEO said it is lower than MACE-4's but still "a very significant
# P-value" (Goldman Sachs conference transcript, 9 June 2026). The main forecast uses the O'Brien-Fleming-type bar at
# t = 0.78 (observed HR 0.845 or lower with 690 events, two-sided p about 0.03), which fits that statement. If MACE-3
# had to meet p < 0.01 two-sided, it would need 0.822. Section 11 shows how much
# the forecast depends on these choices.
#
# **What would change this view.** The statistical analysis plan, or a company statement of the MACE-3 threshold and
# the sidedness.
#
# **What Section 7 showed.** The interim bar for MACE-4 is an observed HR of about 0.86 (p < 0.01 two-sided,
# 1,200 events). MACE-3, with fewer events, needs about 0.85 under an O'Brien-Fleming-type rule and 0.82 under
# p < 0.01. The final MACE-4 test then needs about p < 0.049.

# %% [markdown]
# ## Section 8. The double requirement
#
# **The question.** How likely is it that MACE-4 and MACE-3 cross together, and how do the two tests move together?
#
# **Why it matters.** A stop needs both. MACE-3 has fewer events, so it is the harder test. But the two tests share
# events, so they are not independent.
#
# **What we do.** Every MACE-3 event is a MACE-4 event. With D3 shared events out of D4, the correlation between the
# two test statistics is about √(D3 / D4). With a share of 0.575, that is √0.575 = 0.76. We compute the chance that
# both cross with a two-dimensional Normal distribution with this correlation (the appendix checks it with simulated
# patients).
#
# **Toy example: two correlated coins.** Coin A lands heads 50% of the time; coin B 30%. If they are independent,
# both land heads 15% of the time. If B can only land heads when A does, both land heads 30% of the time. Shared
# events push the joint chance toward the smaller of the two chances.

# %%
print(f"Toy: independent 0.5 x 0.3 = {0.5 * 0.3:.2f}; fully linked = min(0.5, 0.3) = {min(0.5, 0.3):.2f}")  # toy result


def both_cross(hr4, hr3, d4, d3, c4, c3):
    """Chance that MACE-4 and MACE-3 both cross their interim bars, for true HRs and event counts (whole arrays allowed)."""
    rho = np.sqrt(d3 / d4)[:, None]  # correlation from shared events (one row per case)
    m4 = (-np.log(hr4) * np.sqrt(d4) / 2)[:, None]  # expected MACE-4 z
    m3 = (-np.log(hr3) * np.sqrt(d3) / 2)[:, None]  # expected MACE-3 z
    x = np.linspace(-6, 6, 1201)[None, :]  # grid for the MACE-4 noise
    above4 = (m4 + x) > c4  # grid points where MACE-4 crosses
    p3 = stats.norm.sf((c3 - m3 - rho * x) / np.sqrt(1 - rho ** 2))  # chance MACE-3 crosses, given the MACE-4 noise
    return np.trapezoid(stats.norm.pdf(x) * p3 * above4, x, axis=1)  # integrate over the MACE-4 noise


hr_axis = np.linspace(0.70, 1.0, 61)  # true MACE-4 hazard ratios
c4_main = float(interim_z("p01_two_sided", T_TYPICAL))  # main MACE-4 bar
c3_main = float(interim_z("obrien_fleming", T_TYPICAL))  # main MACE-3 bar
hr3_axis = np.exp(R3_MEAN * np.log(hr_axis))  # MACE-3 HR from the six-trial log ratio (Section 5.6)
p4_alone = stats.norm.sf(c4_main + np.log(hr_axis) * np.sqrt(D4_TYPICAL) / 2)  # MACE-4 alone crosses
p3_alone = stats.norm.sf(c3_main + np.log(hr3_axis) * np.sqrt(D3_TYPICAL) / 2)  # MACE-3 alone crosses
p_both = both_cross(hr_axis, hr3_axis, np.full_like(hr_axis, D4_TYPICAL), np.full_like(hr_axis, D3_TYPICAL), c4_main, c3_main)  # both cross
i85 = np.argmin(np.abs(hr_axis - 0.85))  # index of HR 0.85
print(f"At true MACE-4 HR 0.85: MACE-4 {p4_alone[i85]:.0%}, MACE-3 {p3_alone[i85]:.0%}, both {p_both[i85]:.0%}, "
      f"independent product {p4_alone[i85] * p3_alone[i85]:.0%}")  # print
check("p4_at85", p4_alone[i85] * 100, 59, 0.5)  # quoted below
check("p3_at85", p3_alone[i85] * 100, 66, 0.5)
check("h3_at85", hr3_axis[i85], 0.82, 0.005)  # quoted below  # quoted below
check("both_at85", p_both[i85] * 100, 52, 0.5)  # quoted below
check("ind_at85", p4_alone[i85] * p3_alone[i85] * 100, 39, 0.5)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
ax.plot(hr_axis, 100 * p4_alone, color=GOLD, lw=1.6)  # MACE-4 alone
ax.plot(hr_axis, 100 * p3_alone, color=TEXT, lw=1.2, ls="--")  # MACE-3 alone
ax.plot(hr_axis, 100 * p_both, color=TEAL, lw=2.0)  # both
i80, i88, i92 = (np.argmin(np.abs(hr_axis - v)) for v in (0.80, 0.88, 0.92))  # indexes for label positions
ax.annotate("MACE-4 crosses", xy=(0.80, 100 * p4_alone[i80]), xytext=(0.76, 70), color=GOLD, fontsize=8,
            arrowprops=dict(arrowstyle="-", color=GOLD, lw=0.7))  # label with a leader line
ax.annotate("MACE-3 crosses", xy=(0.88, 100 * p3_alone[i88]), xytext=(0.95, 45), color=TEXT, fontsize=8,
            arrowprops=dict(arrowstyle="-", color=TEXT, lw=0.7))  # label with a leader line
ax.annotate("Both cross (a stop)", xy=(0.92, 100 * p_both[i92]), xytext=(0.985, 25), color=TEAL, fontsize=8,
            arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7))  # label with a leader line
ax.axvline(0.85, color=NOTE, ls=":", lw=0.8)  # reference HR
ax.text(0.852, 3, "HR 0.85", color=NOTE, fontsize=7.5)  # label
ax.invert_xaxis()  # stronger effects to the right
ax.set_xlabel(f"True MACE-4 hazard ratio (MACE-3 log effect {R3_MEAN:.2f} times larger)")  # x axis
ax.set_ylabel("Chance of crossing at the interim (%)")  # y axis
ax.set_ylim(0, 102)  # y range
show_plot("double_requirement",
          f"With MACE-3's effect a little stronger than MACE-4's, the double requirement costs little: at a true MACE-4 HR of "
          f"0.85, MACE-4 crosses {p4_alone[i85]:.0%} of the time and both cross {p_both[i85]:.0%}. Gold line: MACE-4 crosses p < 0.01 two-sided with "
          "1,200 events; dashed black line: MACE-3 crosses the O'Brien-Fleming-type bar with 690 events; teal line: "
          "both cross. Correlation between the two tests √(690/1,200) = 0.76. Calculation for fixed true HRs.",
          "Calculation in Section 8; event counts from Section 2; bars from Section 7.")  # save and caption

# %% [markdown]
# **What it shows.** At a true MACE-4 HR of 0.85, with MACE-3's log effect 1.23 times larger (HR 0.82), MACE-4
# crosses 59% of the time, MACE-3 66% and both 52% (calculation for fixed true effects). The shared events
# keep the joint chance well above the independent product (39%). The double requirement costs most when MACE-3's
# true effect is weaker than MACE-4's, as in BROADWAY's first year, where most of the benefit was in revascularization.
#
# **What Section 8 showed.** The two tests share events and move together (correlation about 0.76). MACE-3 has fewer
# events, but in outcome trials its effect is a little stronger; with the six-trial ratio, the double requirement
# removes about 8 points of stopping chance at a true MACE-4 HR of 0.85. If MACE-3's effect were weaker, it would bite harder.

# %% [markdown]
# ### What step 11 passes on
#
# The values below go to `outputs/step11.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("hr_needed_mace4_interim", b.loc["p01_two_sided", "observed HR needed, MACE-4 (1,200 events)"], "observed HR (1,200 events)", "modelled from the company's p < 0.01", "transcript 30 Nov 2026"),
 ("hr_needed_mace3_interim", b.loc["obrien_fleming", "observed HR needed, MACE-3 (690 events)"], "observed HR (690 events)", "modelled (O'Brien-Fleming-type bar, assumed)", "Step 11"),
 ("final_two_sided_p", b.loc["p01_two_sided", "final two-sided p"], "p-value", "modelled (2.5% one-sided overall)", "Step 11")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 11 showed.** A stop needs an observed MACE-4 HR of about 0.86 or lower and a MACE-3 HR of about 0.85 or lower; the final MACE-4 test then needs two-sided p < 0.049.
