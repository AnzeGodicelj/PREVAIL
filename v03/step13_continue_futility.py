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
# # PREVAIL step 13: What "the trial continues" means, and futility
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How far the interim HR can stray from the truth, what a continue tells us, and what a futility rule would add.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("13", globals())  # run steps 01 to 12 silently, once per kernel
THIS_STEP = "13"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 13. What "the trial continues" means, and futility
#
# **The question.** How far the interim HR can stray from the truth, what a continue tells us, and what a futility rule would add.

# %% [markdown]
# ## Section 10. Noisy interim estimates, and what "the trial continues" means
#
# **The question.** How far can the interim hazard ratio stray from the truth, and what does a "continue" tell us?
#
# **Why it matters.** An early stop happens when the estimate is good, and good estimates are partly luck. So trials
# that stop early tend to overstate the effect. A "continue" is the only news if the trial does not stop.
#
# **What we do.** We simulate 100,000 interim analyses at a fixed true HR of 0.88 for MACE-4 (0.86 for MACE-3) with
# 1,200 and 690 events, and compare the observed HR in trials that stop with the true HR. Then we use the forecast
# worlds to see how a "continue" changes the chances.
#
# **Toy example: why early stops overstate.** A coin lands heads 50% of the time. You toss it 10 times and stop
# only if you see 8 or more heads. Every stopped run shows at least 80% heads, though the truth is 50%. Selecting on a
# good result selects luck.

# %%
toy_heads = toy_rng.binomial(10, 0.5, 100_000)  # toy: heads in 10 tosses, 100,000 runs
print(f"Toy: runs that stop ({np.mean(toy_heads >= 8):.1%}) show on average {toy_heads[toy_heads >= 8].mean() / 10:.0%} heads")  # toy result

# %%
noise_rng = np.random.default_rng(SEED + 2)  # random stream for this section
TRUE4, TRUE3 = 0.88, 0.86  # fixed true HRs for the demonstration
e4n = noise_rng.standard_normal(100_000)  # MACE-4 noise
e3n = np.sqrt(0.575) * e4n + np.sqrt(1 - 0.575) * noise_rng.standard_normal(100_000)  # correlated MACE-3 noise
z4n = -np.log(TRUE4) * np.sqrt(1200) / 2 + e4n  # interim MACE-4 z
z3n = -np.log(TRUE3) * np.sqrt(690) / 2 + e3n  # interim MACE-3 z
hr_obs = np.exp(-2 * z4n / np.sqrt(1200))  # observed MACE-4 HR
stopped = (z4n > c4_main) & (z3n > c3_main)  # trials that stop
MEAN_OBS_STOP = float(np.exp(np.mean(np.log(hr_obs[stopped]))))  # average observed HR among stops (geometric)
print(f"True HR {TRUE4}: {stopped.mean():.0%} stop; their average observed HR is {MEAN_OBS_STOP:.3f}")  # print
check("mean_obs_stop", MEAN_OBS_STOP, 0.824, 0.001)  # quoted below
check("stop_share_088", stopped.mean(), 0.275, 0.001)  # quoted below

fig, ax = plt.subplots()  # one chart
bins = np.arange(0.74, 1.04, 0.005)  # bins of observed HR
ax.hist(hr_obs[~stopped], bins=bins, color=BACK, alpha=0.6, weights=np.full((~stopped).sum(), 100 / 100_000))  # trials that continue
ax.hist(hr_obs[stopped], bins=bins, color=TEAL, weights=np.full(stopped.sum(), 100 / 100_000))  # trials that stop
ax.axvline(TRUE4, color=TEXT, ls="--", lw=0.9)  # true HR
ax.text(TRUE4 + 0.002, ax.get_ylim()[1] * 0.92, f"True HR {TRUE4}", fontsize=7.5)  # label
ax.axvline(MEAN_OBS_STOP, color=TEAL, ls="--", lw=0.9)  # average among stops
ax.text(MEAN_OBS_STOP - 0.002, ax.get_ylim()[1] * 0.92, f"Average if stopped\n{MEAN_OBS_STOP:.3f}", color=TEAL, ha="right", fontsize=7.5)  # label
ax.text(0.95, ax.get_ylim()[1] * 0.5, "Continue", color=NOTE, fontsize=8)  # label
ax.text(0.765, 1.0, "Stop", color=TEAL, fontsize=8)  # label above the short bars
ax.set_xlim(0.74, 1.03)  # x range
ax.set_xlabel("Observed MACE-4 hazard ratio at the interim")  # x axis
ax.set_ylabel("Share of simulated trials per 0.005 bin (%)")  # y axis
show_plot("early_stop_bias",
          f"When the true MACE-4 HR is 0.88, the trials that stop report on average {MEAN_OBS_STOP:.2f}, overstating the "
          "benefit. Bars show the observed interim MACE-4 hazard ratio in 100,000 simulated interim analyses with 1,200 "
          "MACE-4 and 690 MACE-3 events (true HRs 0.88 and 0.86); teal = trials that stop (both tests cross), grey = trials "
          "that continue. Dashed lines mark the true HR and the average observed HR among stops. Simulation.",
          "Simulation in Section 10; bars from Section 7.")  # save and caption

# %%
cont = ~W["stop"]  # worlds that continue
sel_c, sel_s = cont & W["works"], W["stop"]  # working worlds that continue; worlds that stop
HR4_IF_CONT = float(wq(np.exp(W["lhr4_int"][sel_c]), WT[sel_c], [50])[0])  # median true HR in working worlds that continue
HR4_IF_STOP = float(wq(np.exp(W["lhr4_int"][sel_s]), WT[sel_s], [50])[0])  # median true HR in worlds that stop
OBS_IF_STOP = float(wq(np.exp(-2 * W["z4i"][sel_s] / np.sqrt(W["d4i"][sel_s])), WT[sel_s], [50])[0])  # median observed HR if stopped
NULL_IF_CONT = wmean(~W["works"][cont], WT[cont])  # share of no-benefit worlds among those that continue
print(f"If stopped: median true MACE-4 HR {HR4_IF_STOP:.3f}, median observed {OBS_IF_STOP:.3f}")  # print
print(f"If continued: median true HR (drug works) {HR4_IF_CONT:.3f}; no-benefit share {NULL_IF_CONT:.1%} (before the interim {1 - P_WORKS_POST:.1%})")  # print
check("obs_if_stop", OBS_IF_STOP, 0.833, 0.001)  # quoted below
check("true_if_stop", HR4_IF_STOP, 0.894, 0.001)  # quoted below
check("null_if_cont", NULL_IF_CONT * 100, 8.9, 0.1)  # quoted below
check("null_before", (1 - P_WORKS_POST) * 100, 7.8, 0.1)  # quoted below

# %% [markdown]
# **What it shows.** At a true MACE-4 HR of 0.88, 27.5% of interim analyses stop, and the stopped ones report on
# average 0.82. In the forecast worlds that stop, the median observed MACE-4 HR is 0.833 while the median true HR is
# 0.894. So an announced interim HR will likely look better than the truth by about 0.06.
#
# **What "the trial continues" tells us.** It moves weight toward weaker effects and toward no effect: the share of
# no-benefit worlds rises from 7.8% to 8.9%, and the chance of a final win falls from 39% before the interim to 31%
# after a "continue". It does not tell us whether the drug works. A "continue" is compatible with a true HR of 0.90,
# which would still give a good chance of a final win; with a narrowly missed MACE-3; and with no effect at all.
#
# **If the DSMB also has a futility rule.** PREVAIL's DSMB has pre-specified criteria for futility as well as for
# efficacy (10-Q for Q3 2026, page 17), but they are not public, so the main forecast leaves futility out. A typical
# rule comes from another CETP-inhibitor trial: dal-OUTCOMES' DSMB could stop for futility if the **conditional power**
# (the chance that the final test wins, given the interim result and the trial's target effect) fell below 20%
# (supplementary appendix, page 3). The code below applies that rule to MACE-4 with PREVAIL's target of a 15% reduction
# (HR 0.85; Investor Day slide 88). The formula is CP = 1 − Φ((z_f − z_i √t − θ (1 − t)) / √(1 − t)), where θ =
# −ln(0.85) √D_f / 2 is the expected final z under HR 0.85. Appendix A7b shows other rules.
#
# **Toy example: conditional power.** t = 0.78, D_f = 1,544, final bar z_f = 1.97, so θ = 3.19. An interim z of 1.0
# gives CP = 1 − Φ((1.97 − 0.88 − 0.70) / 0.47) = 0.21: just above the limit. The rule stops trials whose interim
# MACE-4 z is below about 1.0, that is, an observed HR above about 0.945 with 1,210 events.

# %%
def futility(w, hr_alt=0.85, cp_min=0.20):
    """Apply a conditional-power futility rule to MACE-4 in forecast worlds `w`; return per-world arrays."""
    zf = np.interp(w["t"], T_GRID, FINAL_Z[BASE["rule4"]])  # final MACE-4 bar of each world
    theta = -np.log(hr_alt) * np.sqrt(w["d4f"]) / 2  # expected final z under the alternative
    cp = 1 - stats.norm.cdf((zf - w["z4i"] * np.sqrt(w["t"]) - theta * (1 - w["t"])) / np.sqrt(1 - w["t"]))  # conditional power
    fut = (~w["stop"]) & (cp < cp_min)  # stopped for futility
    cont_f = (~w["stop"]) & (~fut)  # neither bar crossed: the trial continues
    win = w["stop"] | (cont_f & (w["z4f"] > zf))  # win at either look
    return dict(cp=cp, fut=fut, cont=cont_f, win=win)  # results


print(f"Toy: conditional power at interim z = 1.0: {1 - stats.norm.cdf((1.97 - np.sqrt(0.78) - 3.19 * 0.22) / np.sqrt(0.22)):.2f}")  # toy result
FUT = futility(W)  # the dal-OUTCOMES-type rule
P_FUT = wmean(FUT["fut"], WT)  # chance of a futility stop
P_FUT_NULL, P_FUT_WORKS = wmean(FUT["fut"][~W["works"]], WT[~W["works"]]), wmean(FUT["fut"][W["works"]], WT[W["works"]])  # by world type
P_WIN_FUT = wmean(FUT["win"], WT)  # win chance with the rule
P_WIN_IF_CONT_FUT = wmean(W["win_final"][FUT["cont"]], WT[FUT["cont"]])  # final win chance after a continue, with the rule
print(f"Futility stop {100 * P_FUT:.1f}% (no-benefit worlds {100 * P_FUT_NULL:.1f}%, drug works {100 * P_FUT_WORKS:.1f}%); "
      f"win by the full analysis {100 * P_WIN_FUT:.1f}%; final win after a continue {100 * P_WIN_IF_CONT_FUT:.1f}%")  # print
check("p_fut", 100 * P_FUT, 37.7, 0.1)  # quoted below
check("p_fut_null", 100 * P_FUT_NULL, 84.2, 0.1)  # quoted below
check("p_fut_works", 100 * P_FUT_WORKS, 33.8, 0.1)  # quoted below
check("p_win_fut", 100 * P_WIN_FUT, 38.8, 0.1)  # quoted below
check("p_win_cont_fut", 100 * P_WIN_IF_CONT_FUT, 53.5, 0.1)  # quoted below
P_CONT_FUT = wmean(FUT["cont"], WT)  # chance that the trial continues, with the rule
check("p_cont_fut", 100 * P_CONT_FUT, 50.4, 0.1)  # quoted below

# %% [markdown]
# **What it shows.** Under this rule the interim would end in a futility stop in 37.7% of worlds: 84.2% of the
# no-benefit worlds and 33.8% of the worlds where the drug works (modelled). The chance of a MACE-4 win by the full
# analysis hardly moves (39.3% to 38.8%), because trials that fail this test almost never win later. The interim would
# then end three ways: 11.9% efficacy stop, 37.7% futility stop, 50.4% continue. A "continue" would mean that neither
# bar was crossed, and the chance of a final win after a continue would rise from 31.1% to 53.5%: good news rather than
# neutral. The 10-Q names futility criteria but not the rule, so the main forecast leaves them out.
#
# **What Section 10 showed.** Interim estimates are noisy (standard error about 0.058 on the log scale with 1,200
# events), and trials that stop report effects about 0.06 better than the truth. A "continue" lowers the chance of
# a final win from about 39% to about 31%, but it cannot tell a slightly weak effect from no effect. If
# the DSMB also has a futility rule like dal-OUTCOMES', the interim could end three ways, and a futility stop would
# be about three times as likely as an efficacy stop (37.7% against 11.9%), and a continue would
# raise the chance of a final win to 53.5%.

# %% [markdown]
# ### What step 13 passes on
#
# The values below go to `outputs/step13.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("observed_hr4_if_stopped_median", OBS_IF_STOP, "hazard ratio", "modelled", "Step 13"),
 ("p_futility_stop_dal_rule", P_FUT, "probability (conditional on a dal-OUTCOMES-type rule)", "modelled", "dal-OUTCOMES appendix p.3; Step 13"),
 ("p_continue_dal_rule", P_CONT_FUT, "probability", "modelled", "Step 13"),
 ("p_win_after_continue_dal_rule", P_WIN_IF_CONT_FUT, "probability", "modelled", "Step 13")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 13 showed.** Trials that stop report effects about 0.06 better than the truth. A continue lowers the final-win chance to 31%; with a dal-OUTCOMES-type futility rule, a futility stop (38%) is three times as likely as an efficacy stop and a continue raises it to 53%.
