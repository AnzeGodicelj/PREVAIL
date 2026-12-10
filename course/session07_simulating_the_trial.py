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
# # Session 7: Simulating the trial: from one world to 200,000
#
# **PREVAIL teaching course, session 7 of 8 (2 hours).** Course version 1.1, 10 December 2026. The numbers come from the
# forecast of version v08 (frozen on 8 December 2026).
#
# **What you will be able to do after this session**
#
# 1. Say what a simulated "world" is, and why the forecast needs many of them.
# 2. Build one world by hand: draw the unknowns, compute the true HRs, add the trial's noise, apply the stop rule.
# 3. Run 200,000 worlds and reproduce the forecast exactly: **68.9%** chance of an early stop and **87.2%** chance of a
#    MACE-4 win by the end.
# 4. Tell apart **power** (for one assumed true HR) and the **chance of success** (averaged over what we believe).
# 5. Change any input with a slider and see the forecast move; reproduce the main alternative scenarios.
#
# **Timetable**
#
# | Time | Part |
# |---|---|
# | 0:00-0:05 | Recap of Session 6 |
# | 0:05-0:20 | Part 1. What a world is |
# | 0:20-0:45 | Part 2. One world by hand |
# | 0:45-1:05 | Part 3. 200,000 worlds: the forecast |
# | 1:05-1:15 | Break |
# | 1:15-1:35 | Part 4. Power is not the chance of success |
# | 1:35-2:00 | Part 5. What if? Sliders and scenarios, and wrap-up |
#
# **Recap of Session 6.** At k = 1 the true interim MACE-4 HR is 0.800. k from five add-on trials is 0.59, which gives
# 0.877. The trial must observe 0.862 or lower (Session 4), and MACE-3 must cross too (Session 5).
#
# **Fast teaching runs and forecast runs.** A **forecast run** uses all 200,000 worlds and gives the forecast's numbers.
# A **fast teaching run** uses the first 20,000 worlds so that sliders respond quickly; its answers can differ from the
# forecast run by up to about 1 percentage point. Every result below says which it is.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import json  # read the values that the forecast saved
import numpy as np  # arithmetic on whole lists of numbers at once
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the course font
from scipy import stats  # the Normal curve
from IPython.display import display, Image, Markdown  # show tables, pictures and formatted text
for font_file in Path("fonts").glob("*.ttf"):  # every font file in the fonts folder
    font_manager.fontManager.addfont(str(font_file))  # make the font available to the charts
plt.style.use("prevail.mplstyle")  # the course chart style
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib; the base case; light grey; text; notes
LEDGER = pd.read_csv("data/inputs_ledger_v08.csv", dtype=str)  # the values that the forecast (version v08) saved
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # a look-up: name of a value -> the value
ALT = {n: json.loads(a) for n, a in zip(LEDGER.name, LEDGER.alternative)}  # each input's value in the measured-inputs scenario
CHECK = True  # True: stop if a number quoted in the text changes (for the course author)
SHOWN = set()  # source screenshots shown so far in this session
try:  # the sliders need the ipywidgets package
    import ipywidgets as widgets  # sliders and boxes
    HAVE_WIDGETS = True  # sliders can be shown
except ImportError:  # the package is not installed
    HAVE_WIDGETS = False  # no sliders: change the numbers in the code and run the cell again


def check(label, answer, correct, tol=0.0):  # say whether an exercise answer is right, without stopping the notebook
    if answer is None:  # nothing written yet
        print(f"{label}: no answer yet. Write it in the cell above, then run that cell and this one.")  # a reminder
        return  # stop here
    if isinstance(correct, (int, float)) and not isinstance(correct, bool):  # a number
        ok = abs(answer - correct) <= tol  # close enough
    else:  # text, True/False or a list
        ok = answer == correct  # exactly equal
    print(f"{label}: {'correct.' if ok else 'not yet. Read the hint, change your answer and run again.'}")  # the verdict


D4I, D4F, D3I = VALUE["d4_interim"], VALUE["d4_final"], VALUE["d3_interim"]  # 1,200 and 1,530 MACE-4 events; 640 MACE-3 events
C4, C3, CF, RHO = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"], VALUE["z_final_bar"], VALUE["corr_mace4_mace3"]  # the bars and the correlation (Session 5)
print(f"Setup done. Sliders available: {HAVE_WIDGETS}.")  # confirm

# %% [markdown]
# ## Part 1. What a world is (15 minutes)
#
# **The question.** Sessions 4 and 5 gave the chance of a stop **if** we knew the true HR. We do not. How do we get one
# chance that allows for everything we do not know?
#
# **The idea.** Make up many possible **worlds**. In each world:
#
# 1. **Draw the unknowns** from what we believe about them: does the drug work at all (90% yes)? How much of the statin
#    benefit does it deliver (k, centred on 1.0 with a spread of 0.25)? How far below the MACE-4 HR is the MACE-3 HR
#    (0.01 to 0.07)?
# 2. **Compute the true HRs** with Session 6's build.
# 3. **Add the trial's noise** (Sessions 4 and 5): Z = expected Z + Normal noise, for MACE-4 and MACE-3, correlated.
# 4. **Apply the rule:** stop if both cross; otherwise go on to the final.
#
# The forecast is the **share of worlds** that stop. This is Session 1's coin flips again: a long-run share.
#
# **How precise is a share from N worlds?** Its standard error is √(p(1 − p) / N). For p = 0.689 and N = 200,000:
# √(0.689 × 0.311 / 200,000) = **0.0010**, a tenth of a percentage point.

# %%
for n in [1000, 20000, 200000]:  # three numbers of worlds
    print(f"{n:>7,} worlds: standard error of a 68.9% share = {100 * np.sqrt(0.689 * 0.311 / n):.2f} percentage points")  # precision
if CHECK:  # course author's check
    assert abs(100 * np.sqrt(0.689 * 0.311 / 200000) - 0.10) < 0.005  # quoted above

# %% [markdown]
# **Where the 10% no-effect chance comes from.** It is a model judgment about the drug class: of the four earlier CETP inhibitors, torcetrapib (ILLUMINATE) raised events, dalcetrapib (dal-OUTCOMES) and evacetrapib (ACCELERATE) did nothing, and only anacetrapib (REVEAL) reduced events. The company's summary and the four trials' results are below. Where k = 1.0 ± 0.25 comes from is in Session 6 and the list at the end.

# %%
for shot in ["src_deck_cetp_trials.png", "src_illuminate_abstract.png", "src_dal_abstract.png", "src_accelerate_tab2.png", "src_reveal_abstract.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 15 (earlier CETP inhibitor outcome trials). Company statement; values checked against the trial papers in v03 step 07. (2) Barter PJ et al. Effects of torcetrapib in patients at high risk for coronary events (ILLUMINATE). N Engl J Med 2007;357:2109-22, abstract, page 2109. Peer-reviewed. (3) Schwartz GG et al. Effects of dalcetrapib in patients with a recent acute coronary syndrome (dal-OUTCOMES). N Engl J Med 2012;367:2089-99, abstract, page 2089. Peer-reviewed. (4) Lincoff AM et al. Evacetrapib and cardiovascular outcomes in high-risk vascular disease (ACCELERATE). N Engl J Med 2017;376:1933-42, Table 2, page 1939. Peer-reviewed. (5) REVEAL. N Engl J Med 2017;377:1217-27, abstract, page 1217. Peer-reviewed.

# %% [markdown]
# **What Part 1 showed.** A world is one draw of every unknown plus one trial result. The forecast is the share of
# worlds that stop. With 200,000 worlds the simulation error is 0.1 point; with 20,000 it is 0.3 point.

# %% [markdown]
# ## Part 2. One world by hand (25 minutes)
#
# **The ingredients from Session 6.** At k = 1 and worth 1, the true interim MACE-4 ln(HR) is −0.2225 (HR 0.800), and
# the ln(HR) of the 330 events added between the interim and the final is more negative (HR 0.718), because they come
# later in follow-up when the benefit is larger. The next cell rebuilds both from the ledger.

# %%
LDL0, MGDL = VALUE["baseline_ldl_mgdl"], VALUE["mgdl_per_mmol"]  # 103 mg/dL; 38.67 mg/dL per mmol/L
MIX = {"year 1": np.array(VALUE["mix_year1"]), "year 2": np.array(VALUE["mix_later"]), "year 3 on": np.array(VALUE["mix_later"])}  # event mix by period
RRCOL = {"year 1": "rr_year1", "year 2": "rr_year2", "year 3 on": "rr_year3on"}  # rate-ratio column by period
B_PERIOD = {p: float(np.sum(MIX[p] / MIX[p].sum() * np.log(VALUE["rr_by_type"][RRCOL[p]]))) for p in MIX}  # mixed ln(rate ratio) per mmol/L, by period
SHARE_INT = np.array(VALUE["share_interim_by_half_year"])  # share of interim events by half-year
SHARE_ADD = (np.array(VALUE["share_final_by_half_year"]) * D4F - SHARE_INT * D4I) / (D4F - D4I)  # share of the added events by half-year


def build_k1(ldl_path):  # ln(HR) at k = 1 and worth 1: interim events, and the events added by the final
    mmol = np.array(ldl_path) / 100 * LDL0 / MGDL  # LDL-C fall by half-year, mmol/L
    log_hr_half = np.array([0.0 if (h + 1) in VALUE["no_benefit_half_years"] else mmol[h] * B_PERIOD[p] for h, p in enumerate(VALUE["half_year_period"])])  # each half-year
    return float(np.sum(SHARE_INT * log_hr_half)), float(np.sum(SHARE_ADD * log_hr_half))  # event-weighted, interim and added


L4_INT_K1, L4_ADD_K1 = build_k1(VALUE["ldl_fall_pct_by_half_year"])  # the base case's LDL-C path
print(f"At k = 1: interim ln(HR) {L4_INT_K1:.4f} (HR {np.exp(L4_INT_K1):.3f}); added events ln(HR) {L4_ADD_K1:.4f} (HR {np.exp(L4_ADD_K1):.3f})")  # 0.800 and 0.718
if CHECK:  # course author's check
    assert abs(np.exp(L4_INT_K1) - 0.800) < 0.001 and abs(np.exp(L4_ADD_K1) - 0.718) < 0.0005  # quoted above

# %% [markdown]
# **One world, step by step.** We draw the unknowns with a generator and print every piece. Read each line, and check
# the arithmetic on paper for at least the true HR and Z4.
#
# **Predict first.** Before you run it: will this world stop?

# %%
one = np.random.default_rng(VALUE["toy_seed"] + 70)  # a generator for this single world
u_null, g_k, u_gap = one.random(), one.standard_normal(), one.random()  # the unknowns: works?, k, MACE-3 gap
e4, e3_own, e_add = one.standard_normal(3)  # the trial's noise: MACE-4, MACE-3's own part, the added events
works = u_null >= VALUE["p_no_benefit"]  # 1. the drug works unless the draw is below 0.10
k = max(VALUE["k"][0] + VALUE["k"][1] * g_k, 0.0)  # 2. k = 1.0 + 0.25 x (a Normal draw), not below 0
l4 = k * L4_INT_K1 if works else 0.0  # 3. true interim MACE-4 ln(HR)
gap = VALUE["mace3_gap"][0] + (VALUE["mace3_gap"][1] - VALUE["mace3_gap"][0]) * u_gap  # MACE-3 gap, 0.01 to 0.07
l3 = np.log(max(np.exp(l4) - gap, VALUE["mace3_hr_floor"])) if works else 0.0  # true interim MACE-3 ln(HR)
z4 = -l4 * np.sqrt(D4I) / 2 + e4  # 4. interim MACE-4 Z: expected Z + noise
z3 = -l3 * np.sqrt(D3I) / 2 + RHO * e4 + np.sqrt(1 - RHO ** 2) * e3_own  # interim MACE-3 Z: its noise shares a part with MACE-4's
stop = (z4 > C4) and (z3 > C3)  # 5. the stop rule
z_add = -(k * L4_ADD_K1 if works else 0.0) * np.sqrt(D4F - D4I) / 2 + e_add  # Z of the 330 added events
z_final = (np.sqrt(D4I) * z4 + np.sqrt(D4F - D4I) * z_add) / np.sqrt(D4F)  # 6. final Z (Session 5's formula)
print(f"1. works? draw {u_null:.3f} -> {works}")  # does the drug work in this world
print(f"2. k = 1.0 + 0.25 x {g_k:+.3f} = {k:.3f}")  # this world's k
print(f"3. true MACE-4 HR = exp({k:.3f} x {L4_INT_K1:.4f}) = {np.exp(l4):.3f}; MACE-3 HR = {np.exp(l4):.3f} - {gap:.3f} = {np.exp(l3):.3f}")  # the true HRs
print(f"4. Z4 = {-l4:.4f} x {np.sqrt(D4I):.2f} / 2 + ({e4:+.3f}) = {z4:.3f} (bar {C4:.3f}); Z3 = {z3:.3f} (bar {C3:.3f})")  # the interim Zs
print(f"   observed MACE-4 HR = exp(-2 x Z4 / √1200) = {np.exp(-2 * z4 / np.sqrt(D4I)):.3f}")  # what the trial would report
print(f"5. stop? {stop}")  # the decision
print(f"6. if it continues: final Z = {z_final:.3f} (bar {CF:.3f}) -> {'win' if z_final > CF else 'no win'} at the final")  # the final

# %% [markdown]
# **What Part 2 showed.** One world is a handful of draws and Sessions 4 to 6's arithmetic. Change the seed (`+ 70`) to
# see other worlds: some have no effect, some have a small k, and some are unlucky in the noise.

# %% [markdown]
# ## Part 3. 200,000 worlds: the forecast (20 minutes)
#
# **The question.** Do 200,000 worlds give the forecast's 68.9% and 87.2%?
#
# **How the forecast draws its numbers.** To give exactly the same worlds as the forecast, the draws must be made in
# the same order with the same seed (20261208): eight streams of numbers between 0 and 1, then five streams of Normal
# numbers, then one more, and the MACE-3 gap from a second generator. The base case uses only some of them; the others
# feed the alternative scenarios.

# %%
N_WORLDS, SEED = VALUE["n_worlds"], VALUE["seed"]  # 200,000 worlds; seed 20261208
rng = np.random.default_rng(SEED)  # the forecast's generator
U = {name: rng.random(N_WORLDS) for name in ["lam2", "date", "ratio", "l_late", "att", "m", "s3", "null"]}  # eight streams between 0 and 1, one number per world
G = {name: rng.standard_normal(N_WORLDS) for name in ["k", "e4", "e3", "e4_inc", "e3_inc"]}  # five Normal streams: k and the trial's noise
G["r3"] = rng.standard_normal(N_WORLDS)  # one more Normal stream (an alternative MACE-3 rule)
U_GAP = np.random.default_rng(SEED + 9).random(N_WORLDS)  # the MACE-3 gap, from its own generator
BASE = {"ldl_path": VALUE["ldl_fall_pct_by_half_year"], "k": VALUE["k"], "worth": VALUE["lipid_worth"], "p_no_benefit": VALUE["p_no_benefit"]}  # the base case's inputs


def run_forecast(settings, n=N_WORLDS):  # the forecast for these settings, using the first n worlds
    l4_k1, add_k1 = build_k1(settings["ldl_path"])  # Session 6's build for this LDL-C path
    works = U["null"][:n] >= settings["p_no_benefit"]  # 1. does the drug work?
    k = np.clip(settings["k"][0] + settings["k"][1] * G["k"][:n], 0, None)  # 2. k in each world
    worth = np.clip(settings["worth"][0] + settings["worth"][1] * stats.norm.ppf(U["m"][:n]), 0, 1)  # lipid worth (a fixed 1.0 in the base case)
    l4 = np.where(works, k * worth * l4_k1, 0.0)  # 3. true interim MACE-4 ln(HR)
    l_add = np.where(works, k * worth * add_k1, 0.0)  # true ln(HR) of the added events
    gap = VALUE["mace3_gap"][0] + (VALUE["mace3_gap"][1] - VALUE["mace3_gap"][0]) * U_GAP[:n]  # MACE-3 gap
    l3 = np.where(works, np.log(np.clip(np.exp(l4) - gap, VALUE["mace3_hr_floor"], None)), 0.0)  # true interim MACE-3 ln(HR)
    z4 = -l4 * np.sqrt(D4I) / 2 + G["e4"][:n]  # 4. interim MACE-4 Z
    z3 = -l3 * np.sqrt(D3I) / 2 + RHO * G["e4"][:n] + np.sqrt(1 - RHO ** 2) * G["e3"][:n]  # interim MACE-3 Z
    stop = (z4 > C4) & (z3 > C3)  # 5. stop for efficacy
    z_final = (np.sqrt(D4I) * z4 + np.sqrt(D4F - D4I) * (-l_add * np.sqrt(D4F - D4I) / 2 + G["e4_inc"][:n])) / np.sqrt(D4F)  # 6. final Z
    win = stop | (z_final > CF)  # a win at either look
    return pd.DataFrame({"works": works, "k": k, "true HR4": np.exp(l4), "true HR3": np.exp(l3), "Z4": z4, "Z3": z3, "stop": stop, "final Z": z_final, "win": win})  # one row per world


W = run_forecast(BASE)  # forecast run: all 200,000 worlds
display(W.head(6).round(3))  # six single worlds before adding up
P_STOP, P_WIN = W.stop.mean(), W.win.mean()  # the two headline chances
summary = pd.DataFrame([("Stop for efficacy at the interim", P_STOP), ("MACE-4 crosses at the interim", (W.Z4 > C4).mean()), ("MACE-3 crosses at the interim", (W.Z3 > C3).mean()),
                        ("MACE-4 win by the full analysis", P_WIN), ("Final win if the trial continues", W.win[~W.stop].mean())], columns=["outcome", "share of worlds"])  # the answer
display(summary.round(4))  # show it
print(f"Forecast run (200,000 worlds): stop {100 * P_STOP:.4f}%, win {100 * P_WIN:.4f}%. Forecast v08: {100 * VALUE['p_stop_interim']:.4f}% and {100 * VALUE['p_win_by_full_analysis']:.4f}%")  # the same
if CHECK:  # course author's check
    assert abs(P_STOP - VALUE["p_stop_interim"]) < 1e-6 and abs(P_WIN - VALUE["p_win_by_full_analysis"]) < 1e-6  # exactly the forecast

# %% [markdown]
# **What it shows.** The 200,000 worlds give exactly the forecast: **68.9%** chance of an early stop, **87.2%** chance
# of a MACE-4 win by the end. If the trial continues, the final win chance is 58.8%: the worlds that do not stop are
# mostly the ones with a smaller effect.
#
# **What Part 3 showed.** The whole forecast is about 20 lines of code, built from Sessions 3 to 6. You have now
# reproduced it yourself.
#
# **Break: 10 minutes.**

# %% [markdown]
# ## Part 4. Power is not the chance of success (20 minutes)
#
# **The question.** At the centre of the base case (k = 1, HR 0.80), Session 5 gave an 84.2% chance of a stop. Why is
# the forecast lower, 68.9%?
#
# **Two reasons.**
#
# 1. In 10% of worlds the drug does nothing; they almost never stop (0.25% of them do, by chance).
# 2. In the other 90%, k varies. A world with k = 0.6 has a true HR near 0.875 and a small chance of a stop; a world
#    with k = 1.4 has one near 0.73 and stops almost surely. Because the stop chance curve is steep and bends, losing on
#    low-k worlds costs more than gaining on high-k worlds.
#
# **By hand.** 68.9% = 0.9 × (average stop chance over the k worlds) + 0.1 × 0.25%. So the average over the worlds
# where the drug works is (68.9 − 0.025) / 0.9 = **76.5%**, less than 84.2%.
#
# **Words.** Power at one assumed effect is a **conditional** chance. The chance averaged over our beliefs about the
# effect is called **assurance** or **probability of success**. The forecast is an assurance.

# %%
works_share = W.works.mean()  # share of worlds where the drug works
stop_if_works = W.stop[W.works].mean()  # stop chance in those worlds
stop_if_not = W.stop[~W.works].mean()  # stop chance in no-effect worlds
print(f"Works in {100 * works_share:.1f}% of worlds; stop chance there {100 * stop_if_works:.1f}%; in no-effect worlds {100 * stop_if_not:.2f}%")  # the two parts
print(f"Check: {works_share:.3f} x {stop_if_works:.4f} + {1 - works_share:.3f} x {stop_if_not:.4f} = {works_share * stop_if_works + (1 - works_share) * stop_if_not:.4f}")  # adds back to 68.9%
if CHECK:  # course author's check
    assert abs(stop_if_works - 0.765) < 0.001 and abs(stop_if_not - 0.0025) < 0.0003  # quoted above

# %%
fig, (ax2, ax) = plt.subplots(2, 1, figsize=(6.5, 4.4), sharex=True)  # two panels: stop share on top, worlds below
bins = np.arange(0.66, 1.01, 0.01)  # HR bins
hr_w = W["true HR4"][W.works]  # true HR in worlds where the drug works
ax.hist(hr_w, bins=bins, color=GOLD, ec="white", lw=0.4, weights=np.full(len(hr_w), 100 / N_WORLDS))  # where the worlds are
mid = (bins[:-1] + bins[1:]) / 2  # bin centres
stop_by_bin = [W.stop[W.works & (W["true HR4"] >= lo) & (W["true HR4"] < hi)].mean() if ((W["true HR4"] >= lo) & (W["true HR4"] < hi) & W.works).sum() > 50 else np.nan for lo, hi in zip(bins[:-1], bins[1:])]  # share that stop in each bin
ax2.plot(mid, 100 * np.array(stop_by_bin), color=TEAL, lw=1.8)  # the stop curve
ax2.set_ylim(0, 105)  # 0 to 100%
for a in (ax, ax2):  # both panels
    a.axvline(VALUE["hr_needed"]["mace4_interim"], color=INK, ls="--", lw=0.9)  # the observed HR needed
ax2.text(VALUE["hr_needed"]["mace4_interim"] + 0.004, 85, "observed HR\nneeded: 0.862", fontsize=8)  # label
ax.set_xlabel("True interim MACE-4 HR in a world")  # x axis
ax.set_ylabel("Worlds where the drug\nworks, per 0.01 bin (%)")  # bottom axis
ax2.set_ylabel("Worlds in the bin\nthat stop (%)")  # top axis
ax2.set_title("The worlds spread around 0.80 (below); to the right of 0.862 few of them stop (above)")  # takeaway
plt.show()  # draw it

# %% [markdown]
# **What it shows.** Bottom, gold bars: where the base case's worlds put the true HR. Top, teal line: the share of
# worlds that stop at each true HR, which is Session 5's power curve. The forecast is the curve averaged over the bars.
#
# **A warning about the reported HR.** In worlds that stop, the **observed** HR is better than the true HR, because a
# stop happens more often when the noise is favourable. The next cell measures this.

# %%
obs_hr = np.exp(-2 * W.Z4 / np.sqrt(D4I))  # observed MACE-4 HR in each world
stopped = W.stop & W.works  # worlds that stop and where the drug works
ratio = np.exp(np.median(np.log(obs_hr[stopped] / W["true HR4"][stopped])))  # median of observed / true, in worlds that stop
print(f"Worlds that stop: median observed HR {np.median(obs_hr[W.stop]):.3f}; median true HR {np.median(W['true HR4'][stopped]):.3f}; observed / true {ratio:.3f}")  # the overstatement
if CHECK:  # course author's check
    assert abs(np.median(obs_hr[W.stop]) - VALUE["observed_hr4_if_stopped_pct"][1]) < 0.0005  # the forecast's 0.782

# %% [markdown]
# **What it shows.** If PREVAIL stops, the HR it reports will tend to be a little better than the truth. Session 8
# shows how a Bayesian reading corrects for this.
#
# **What Part 4 showed.** Power assumes one true effect. The forecast averages the power over the effects we think are
# possible, including no effect at all. That is why 84.2% at the centre becomes 68.9%.

# %% [markdown]
# ## Part 5. What if? Sliders and scenarios, and wrap-up (25 minutes)
#
# **The question.** How much does each input move the forecast?
#
# **The controls.** k (mean and spread), the LDL-C fall (held flat), the lipid worth, and the chance that the drug does
# nothing. Each change re-runs the first 20,000 worlds (a **fast teaching run**).

# %%
def show_forecast(k_mean=1.0, k_sd=0.25, fall_pct=36.5, worth=1.0, p_no_benefit=0.10, n=20000):  # a fast teaching run for these inputs
    settings = {"ldl_path": [fall_pct] * 14, "k": [k_mean, k_sd], "worth": [worth, 0.0], "p_no_benefit": p_no_benefit}  # the inputs
    w = run_forecast(settings, n)  # the worlds
    base = run_forecast(BASE, n)  # the base case on the same worlds
    fig, ax = plt.subplots(figsize=(6.5, 1.9))  # a short chart
    ax.barh([1, 0], [100 * base.stop.mean(), 100 * w.stop.mean()], color=[GOLD, NOTE], height=0.55)  # base case and this run
    for y, v in [(1, base.stop.mean()), (0, w.stop.mean())]:  # labels
        ax.text(100 * v + 1, y, f"{100 * v:.1f}%", va="center", fontsize=8)  # value
    ax.set_yticks([1, 0])  # two rows
    ax.set_yticklabels(["base case", "your inputs"])  # their names
    ax.set_xlim(0, 100)  # 0 to 100%
    ax.grid(axis="y", visible=False)  # no horizontal grid
    ax.set_xlabel("Chance of an early stop (%)")  # x axis
    ax.set_title(f"Fast teaching run ({n:,} worlds): stop {100 * w.stop.mean():.1f}%, win by the end {100 * w.win.mean():.1f}%")  # takeaway
    plt.show()  # draw it
    return round(100 * w.stop.mean(), 1), round(100 * w.win.mean(), 1)  # stop and win, %


print(show_forecast())  # the plain-Python way: try show_forecast(k_mean=0.59, k_sd=0.20)
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_forecast, k_mean=widgets.FloatSlider(value=1.0, min=0.0, max=1.5, step=0.01), k_sd=widgets.FloatSlider(value=0.25, min=0.0, max=0.6, step=0.01),  # k
                     fall_pct=widgets.FloatSlider(value=36.5, min=15, max=45, step=0.5), worth=widgets.FloatSlider(value=1.0, min=0.5, max=1.2, step=0.01),  # LDL-C fall and worth
                     p_no_benefit=widgets.FloatSlider(value=0.10, min=0.0, max=0.5, step=0.01), n=widgets.fixed(20000));  # chance of no effect

# %% [markdown]
# **The main alternative scenarios, as forecast runs.** These use all 200,000 worlds and the measured values from the
# forecast's ledger: k 0.59 ± 0.20 (Session 6), BROADWAY's LDL-C fade (30.9%, 29.2%, then 24.0%), and an apoB-centred
# worth of 0.78 ± 0.15. They reproduce the forecast's step 14.

# %%
SCEN = [  # label, change from the base case
    ("Base case", {}),  # no change
    ("k as the add-on trials delivered (0.59 ± 0.20)", {"k": ALT["k"]}),  # measured k
    ("LDL-C fades as in BROADWAY", {"ldl_path": VALUE["ldl_fall_pct_by_half_year_bw_fade"]}),  # measured LDL-C path
    ("Lipid worth centred on apoB (0.78 ± 0.15)", {"worth": ALT["lipid_worth"]}),  # apoB-based worth
    ("LDL-C fade and k 0.59 together", {"k": ALT["k"], "ldl_path": VALUE["ldl_fall_pct_by_half_year_bw_fade"]}),  # both measured values
]  # the scenarios
rows = []  # one row per scenario
for label, change in SCEN:  # each scenario
    w = run_forecast({**BASE, **change})  # forecast run
    rows.append({"scenario": label, "stop (%)": 100 * w.stop.mean(), "win by the end (%)": 100 * w.win.mean()})  # its result
SCEN_TABLE = pd.DataFrame(rows)  # the table
SCEN_TABLE["change in stop (points)"] = SCEN_TABLE["stop (%)"] - SCEN_TABLE["stop (%)"][0]  # against the base case
display(SCEN_TABLE.round(1))  # show it
print(SCEN_TABLE.round(1).to_string(index=False))  # the same as text
step14 = VALUE["one_at_a_time_stop_pct"]  # the forecast's own one-at-a-time results
if CHECK:  # course author's check
    for label, value in zip(SCEN_TABLE.scenario[1:], SCEN_TABLE["stop (%)"][1:]):  # each scenario
        key = next(k for k in step14 if k.split(" (")[0][:20] == label.split(" (")[0][:20] or (label.startswith("k as") and k.startswith("Benefit per mmol/L")) or (label.startswith("LDL-C fades") and k.startswith("LDL-C fades")))  # the matching row of step 14
        assert abs(value - step14[key]) < 0.01, (label, value, step14[key])  # the same as the forecast's step 14

# %% [markdown]
# **What it shows.** k is the input that matters most: 0.59 instead of 1.0 takes the stop chance from 68.9% to 30.7%.
# BROADWAY's LDL-C fade gives 38.7%, an apoB-based worth 48.5%, and the fade with k 0.59 together 12.3%. These are the
# forecast's own numbers (step 14), reproduced here.
#
# ### Your turn 1
#
# Use `show_forecast` with k = 0.8 (spread 0.25), everything else as in the base case. What is the chance of a stop in
# the fast teaching run? One decimal place.

# %%
my_answer_1 = None  # for example show_forecast(k_mean=0.8)[0]

# %%
K08 = float(round(100 * run_forecast({**BASE, "k": [0.8, 0.25]}, 20000).stop.mean(), 1))  # the right answer: a fast teaching run with k = 0.8
check("Your turn 1", my_answer_1, K08, tol=0.06)  # about 52.1%
if CHECK:  # course author's check
    assert abs(K08 - 52.1) < 0.05  # quoted below

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# About 52.1% (the forecast run gives 51.8%): halfway between the base case's k and the add-on trials' k, the stop
# chance is also roughly halfway.
#
# </details>
#
# ### Check yourself
#
# 1. What three things does a world draw before the trial's noise?
# 2. Why is the forecast (68.9%) lower than the power at the centre (84.2%)?
# 3. A fast teaching run gives 69.4% where the forecast run gives 68.9%. Is something wrong?
# 4. If PREVAIL stops and reports an HR of 0.78, is the true HR more likely above or below 0.78?
# 5. Which single input moves the forecast most?
#
# <details><summary>Show the answers</summary>
#
# 1. Whether the drug works, k, and the MACE-3 gap.
# 2. 10% of worlds have no effect, and low-k worlds lose more than high-k worlds gain.
# 3. No: with 20,000 worlds the simulation error is about 0.3 point, so 0.5 point apart is normal.
# 4. Above: stopping selects favourable noise, so the reported HR tends to be better than the truth.
# 5. k.
#
# </details>
#
# **Words from this session.** *World*: one draw of every unknown and one trial result. *Monte Carlo*: estimating a
# chance as a share of simulated worlds. *Assurance / probability of success*: power averaged over beliefs about the
# effect. *Scenario*: a different set of inputs.
#
# **What Session 7 showed.** The forecast draws 200,000 worlds, builds each world's true HRs, adds the trial's noise and
# applies the stop rule. You reproduced 68.9% and 87.2% exactly. The gap between power (84.2%) and the forecast comes
# from uncertainty about the effect, and k is the input that moves the answer most.

# %% [markdown]
# ## Sources of the PREVAIL numbers in this session
#
# **What this is.** Every PREVAIL input this session uses, in order: its value, the kind of statement it is, its source,
# and the screenshot of that source. A screenshot already shown earlier in the session is not repeated. Where there is
# no screenshot, the reason is given: the number is a calculation, a setting or a model choice, or its source is a call
# transcript, meeting notes or a press release that is not held as a document in this project. Broker notes are cited by
# date and never shown. The full list for the whole forecast is in the forecast's assumptions report (version v08).

# %%
SOURCES = pd.read_csv("data/sources_v08.csv").fillna("").set_index("input")  # every PREVAIL input: what, value, kind, source, screenshots
CITE = pd.read_csv("data/screenshot_citations.csv").set_index("file").citation  # the full citation of each screenshot
SOURCES_USED = [  # the PREVAIL inputs this session uses, in order of first use
    "n_worlds",
    "seed",
    "p_no_benefit",
    "k",
    "k_addon_trials",
    "mace3_gap",
    "mace3_hr_floor",
    "d4_interim",
    "d4_final",
    "d3_interim",
    "z4_interim_bar",
    "z3_interim_bar",
    "z_final_bar",
    "corr_mace4_mace3",
    "baseline_ldl_mgdl",
    "mgdl_per_mmol",
    "ldl_fall_pct_by_half_year",
    "ldl_fall_pct_by_half_year_bw_fade",
    "lipid_worth",
    "rr_by_type",
    "mix_year1",
    "mix_later",
    "half_year_period",
    "no_benefit_half_years",
    "share_interim_by_half_year",
    "share_final_by_half_year",
    "p_stop_interim",
    "p_win_by_full_analysis",
    "hr_needed",
    "observed_hr4_if_stopped_pct",
    "one_at_a_time_stop_pct",
    "toy_seed",
]  # end of the list
listed = []  # screenshots shown in this list
for name in SOURCES_USED:  # one input at a time
    row = SOURCES.loc[name]  # its row
    display(Markdown(f"**{row.what}** (`{name}`): {row.value}  \n*Kind:* {row.kind}. *Source:* {row.source}."))  # what it is, its value and its source
    for shot in [s for s in row.screenshots.split(";") if s]:  # each screenshot of this source
        if shot in SHOWN:  # shown earlier in the session
            display(Markdown(f"*Screenshot shown above:* {CITE[shot]}"))  # point back to it
            continue  # next screenshot
        display(Markdown(f"*Screenshot.* {CITE[shot]}"))  # its citation
        display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
        SHOWN.add(shot)  # remember it
        listed.append(shot)  # count it
    if row.no_screenshot:  # no screenshot for this input, or for part of it
        display(Markdown(f"*No screenshot{' for this part' if row.screenshots else ''}:* {row.no_screenshot}."))  # say why
wanted = {s for n in SOURCES_USED for s in SOURCES.loc[n].screenshots.split(";") if s}  # every screenshot these inputs have
print(f"{len(SOURCES_USED)} PREVAIL inputs listed; {len(wanted)} source screenshots, all shown in this session ({len(listed)} here, {len(wanted) - len(listed)} earlier)")  # the count
if CHECK:  # course author's check
    assert wanted <= SHOWN and all(Path("data/sources", s).exists() for s in wanted)  # every screenshot exists and was shown
