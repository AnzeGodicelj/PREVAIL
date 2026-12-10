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
# # Session 8: A Bayesian reading, and defending the forecast
#
# **PREVAIL teaching course, session 8 of 8 (2 hours).** Course version 1.1, 10 December 2026. The numbers come from the
# forecast of version v08 (frozen on 8 December 2026).
#
# **What you will be able to do after this session**
#
# 1. Say how a Bayesian probability ("the chance the drug works") differs from a p-value.
# 2. Combine a **prior** belief with trial data into a **posterior**, by hand and with sliders.
# 3. Read a possible PREVAIL interim result under several priors, including the forecast's own worlds.
# 4. List the forecast's assumptions by kind (measured, company statement, judgment) and name the two that carry it.
# 5. Stress-test the forecast, and build and defend your own scenario.
#
# **Timetable**
#
# | Time | Part |
# |---|---|
# | 0:00-0:05 | Recap of Session 7 |
# | 0:05-0:25 | Part 1. Two meanings of "probability" |
# | 0:25-0:50 | Part 2. Prior + data = posterior |
# | 0:50-1:05 | Part 3. Reading an interim result with the forecast's worlds |
# | 1:05-1:15 | Break |
# | 1:15-1:40 | Part 4. Defending the forecast: assumptions and stress tests |
# | 1:40-2:00 | Part 5. Your own scenario, and the end of the course |
#
# **Recap of Session 7.** 200,000 worlds give the forecast: 68.9% chance of an early stop, 87.2% chance of a win by the
# end. k is the input that moves it most. If the trial stops, the reported HR tends to be a little better than the
# truth.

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
C4, C3, CF, RHO = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"], VALUE["z_final_bar"], VALUE["corr_mace4_mace3"]  # the bars and the correlation
SE = 2 / np.sqrt(D4I)  # standard error of an observed interim ln(HR) (Session 4)
print(f"Setup done. Sliders available: {HAVE_WIDGETS}. SE of the interim ln(HR): {SE:.4f}")  # confirm

# %% [markdown]
# ## Part 1. Two meanings of "probability" (20 minutes)
#
# **The question.** A p-value of 0.01 is **not** "a 1% chance that the drug does nothing" (Session 3). Can we get that
# chance at all?
#
# **Two meanings.**
#
# - **Frequency:** the share of many repeats. Sessions 3 to 5: "if the drug did nothing, 1% of trials would give a
#   result this strong".
# - **Belief:** how sure we are about something we do not know, such as obicetrapib's true HR. The forecast already uses
#   this meaning: "the drug works in 90% of worlds" is a belief, written as a share of worlds.
#
# **Bayes' rule** turns a belief before the data (the **prior**) into a belief after the data (the **posterior**):
#
# P(belief | data) = P(data | belief) × P(belief) / P(data).
#
# **By hand, with the forecast's worlds.** Before the interim, the drug works in 90% of worlds. Suppose the trial stops.
# In worlds where the drug works, 76.5% stop; in no-effect worlds, 0.25% stop (Session 7). So
#
# P(works | stop) = 0.9 × 0.765 / (0.9 × 0.765 + 0.1 × 0.0025) = 0.6885 / 0.6887 = **99.96%**.
#
# A stop would turn a 90% belief into near-certainty that the drug works. It would say much less about **how well** it
# works. Parts 2 and 3 handle that.

# %%
p_works, p_stop_works, p_stop_not = 0.9, 0.7649, 0.0025  # prior, and the stop chances from Session 7
posterior_works = p_works * p_stop_works / (p_works * p_stop_works + (1 - p_works) * p_stop_not)  # Bayes' rule
print(f"P(works | stop) = {p_works} x {p_stop_works} / ({p_works} x {p_stop_works} + {1 - p_works:.1f} x {p_stop_not}) = {posterior_works:.4f}")  # 0.9996
if CHECK:  # course author's check
    assert abs(posterior_works - 0.9996) < 0.0001  # quoted above

# %% [markdown]
# **What Part 1 showed.** A p-value is a frequency under "no effect". A Bayesian probability is a belief, updated with
# Bayes' rule. The forecast's worlds are a prior written as a crowd of possible truths.

# %% [markdown]
# ## Part 2. Prior + data = posterior (25 minutes)
#
# **The question.** PREVAIL stops with an observed HR exactly at the bar, 0.862 (Z = 2.576). What should we believe
# about the true HR?
#
# **The rule for Normal beliefs.** Work on the ln(HR) scale. Describe the prior by a centre m₀ and a spread s₀. The data
# give an estimate y = ln(observed HR) with spread SE = 2 / √D. Each has a **weight** = 1 / spread²:
#
# - posterior weight = prior weight + data weight;
# - posterior centre = (prior weight × m₀ + data weight × y) / (posterior weight);
# - posterior spread = 1 / √(posterior weight).
#
# The data weight is D / 4 = **300** with 1,200 events. A prior with spread s₀ is "worth" 4 / s₀² events.
#
# **Three priors** (from the forecast's step 16):
#
# 1. **Flat:** no prior belief (weight 0). The posterior is the data alone.
# 2. **Sceptical:** centred on no effect (HR 1), with a 5% chance that the HR is below 0.80. Its spread is
#    ln(0.80) / −1.645 = 0.1357, worth 4 / 0.1357² = 217 events.
# 3. **Enthusiastic:** centred on the hoped-for 0.80, with the same spread.
#
# **By hand, sceptical prior.** Prior weight 1 / 0.1357² = 54.3. y = ln(0.862) = −0.1487, data weight 300. Posterior
# centre = (54.3 × 0 + 300 × −0.1487) / 354.3 = −0.1259, HR = **0.882**. Pulled from 0.862 toward 1.

# %%
S0 = np.log(0.80) / stats.norm.ppf(0.05)  # spread of the sceptical and enthusiastic priors: 0.1356
PRIORS = {"Flat (the data alone)": (0.0, np.inf), "Sceptical": (0.0, S0), "Enthusiastic": (np.log(0.80), S0)}  # centre and spread of each prior, on the ln(HR) scale


def update(m0, s0, y, se):  # Normal prior + Normal data -> Normal posterior
    w_prior = 0.0 if np.isinf(s0) else 1 / s0 ** 2  # prior weight (0 for a flat prior)
    w_data = 1 / se ** 2  # data weight
    centre = (w_prior * m0 + w_data * y) / (w_prior + w_data)  # weighted average of the two centres
    return centre, 1 / np.sqrt(w_prior + w_data)  # posterior centre and spread


y_bar = np.log(VALUE["hr_needed"]["mace4_interim"])  # ln of an observed HR exactly at the bar
rows = []  # one row per prior
for name, (m0, s0) in PRIORS.items():  # each prior
    centre, spread = update(m0, s0, y_bar, SE)  # its posterior
    rows.append({"prior": name, "prior worth (events)": 0 if np.isinf(s0) else 4 / s0 ** 2, "posterior HR": np.exp(centre),  # the posterior's centre
                 "95% interval": f"{np.exp(centre - 1.96 * spread):.3f} to {np.exp(centre + 1.96 * spread):.3f}", "P(HR < 1)": stats.norm.cdf(-centre / spread), "P(HR < 0.90)": stats.norm.cdf((np.log(0.9) - centre) / spread)})  # and its chances
READ = pd.DataFrame(rows)  # the readings
display(READ.round(4))  # show them
print(f"Prior spread {S0:.4f}, worth {4 / S0 ** 2:.0f} events; data worth {D4I / 4:.0f} events")  # 0.1357, 217, 300
if CHECK:  # course author's check
    assert abs(S0 - 0.1357) < 0.0001 and abs(1 / S0 ** 2 - 54.3) < 0.05 and abs(np.exp(update(0.0, S0, np.log(0.78), SE)[0]) - 0.810) < 0.0005  # quoted in the text
if CHECK:  # course author's check
    for name in ["Flat (the data alone)", "Sceptical", "Enthusiastic"]:  # each prior against the forecast's step 16
        row = READ.set_index("prior").loc[name]  # this prior's row
        assert abs(row["posterior HR"] - VALUE["posterior_hr_at_bar_by_prior"][name]) < 0.0005 and abs(row["P(HR < 1)"] - VALUE["p_benefit_at_bar_by_prior"][name]) < 0.0005  # the same as step 16

# %%
def show_posterior(prior_centre_hr=1.0, prior_worth_events=217, observed_hr=0.862, events=1200):  # chart: prior, data and posterior for an observed HR
    s0 = np.inf if prior_worth_events == 0 else 2 / np.sqrt(prior_worth_events)  # prior spread from its worth in events
    se = 2 / np.sqrt(events)  # data spread
    centre, spread = update(np.log(prior_centre_hr), s0, np.log(observed_hr), se)  # the posterior
    x = np.linspace(np.log(0.6), np.log(1.2), 400)  # ln(HR) values
    fig, ax = plt.subplots(figsize=(6.5, 3.0))  # one chart
    if not np.isinf(s0):  # a real prior
        ax.plot(np.exp(x), stats.norm.pdf(x, np.log(prior_centre_hr), s0), color=NOTE, ls="--", lw=1.2, label="prior")  # the prior
    ax.plot(np.exp(x), stats.norm.pdf(x, np.log(observed_hr), se), color=TEAL, lw=1.2, label="data (likelihood)")  # the data
    ax.plot(np.exp(x), stats.norm.pdf(x, centre, spread), color=GOLD, lw=2.0, label="posterior")  # the posterior
    ax.axvline(1.0, color=INK, lw=0.8)  # no effect
    ax.set_yticks([])  # density values are not needed
    ax.set_xlabel("True MACE-4 hazard ratio")  # x axis
    ax.legend(loc="upper left")  # which curve is which
    ax.set_title(f"Posterior HR {np.exp(centre):.3f}; P(HR < 1) = {stats.norm.cdf(-centre / spread):.4f}; P(HR < 0.90) = {stats.norm.cdf((np.log(0.9) - centre) / spread):.3f}")  # takeaway
    plt.show()  # draw it
    return round(float(np.exp(centre)), 4)  # posterior HR


show_posterior()  # the plain-Python way: try show_posterior(prior_centre_hr=0.8) or show_posterior(prior_worth_events=2000)
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_posterior, prior_centre_hr=widgets.FloatSlider(value=1.0, min=0.7, max=1.1, step=0.01), prior_worth_events=widgets.IntSlider(value=217, min=0, max=3000, step=50),  # the prior
                     observed_hr=widgets.FloatSlider(value=0.862, min=0.7, max=1.05, step=0.002), events=widgets.IntSlider(value=1200, min=100, max=3000, step=50));  # the data

# %% [markdown]
# **What it shows.** With 1,200 events the data are worth 300 events, more than either prior (217). So every prior gives
# P(HR < 1) above 99% for a result at the bar, while the best guess of the HR ranges from 0.852 to 0.882. A prior worth
# 2,000 events would dominate the data: try it.
#
# ### Your turn 1
#
# The trial stops with an observed HR of 0.78 (the forecast's median if it stops). What is the posterior HR under the
# sceptical prior? Use `update`. Three decimal places.

# %%
my_answer_1 = None  # for example np.exp(update(0.0, S0, np.log(0.78), SE)[0])

# %%
check("Your turn 1", my_answer_1, float(np.exp(update(0.0, S0, np.log(0.78), SE)[0])), tol=0.0006)  # about 0.810

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# About 0.810. Prior weight 1 / 0.1357² = 54.3; data weight 300; posterior centre (300 × ln 0.78) / 354.3 = −0.2104;
# e^(−0.2104) = 0.810. A sceptic would still believe in a clear benefit, a little smaller than reported.
#
# </details>
#
# **What Part 2 showed.** A posterior is a precision-weighted average of the prior and the data. With 1,200 events the
# data dominate a moderate prior, so the chance of benefit at the bar is above 99% under every prior tried; the size of
# the benefit still depends on the prior.

# %% [markdown]
# ## Part 3. Reading an interim result with the forecast's worlds (15 minutes)
#
# **The question.** The forecast's 200,000 worlds are a prior too: 10% no effect, and a spread of true HRs around 0.80.
# What does a result at the bar say under that prior?
#
# **The method.** Give each world a weight equal to how likely the observed result is in that world:
# weight = e^(−½ × ((y − true ln HR) / SE)²). Worlds whose truth is near the result get high weights. The posterior is
# the weighted crowd of worlds: its weighted median is the best guess, and the weighted share of worlds with a benefit
# is P(benefit). This is Bayes' rule done by counting.

# %%
SEED, N = VALUE["seed"], VALUE["n_worlds"]  # the forecast's seed and number of worlds
rng = np.random.default_rng(SEED)  # the forecast's generator
U = {name: rng.random(N) for name in ["lam2", "date", "ratio", "l_late", "att", "m", "s3", "null"]}  # the same eight streams as Session 7
G = {name: rng.standard_normal(N) for name in ["k", "e4", "e3", "e4_inc", "e3_inc"]}  # the same five Normal streams
works = U["null"] >= VALUE["p_no_benefit"]  # does the drug work in each world
k = np.clip(VALUE["k"][0] + VALUE["k"][1] * G["k"], 0, None)  # k in each world
true_log_hr = np.where(works, k * np.log(VALUE["hr4_interim_at_k1"]), 0.0)  # true interim ln(HR): k x ln(0.8005), or 0 where the drug does nothing


def read_with_worlds(observed_hr):  # weighted reading of one observed HR
    y = np.log(observed_hr)  # observed ln(HR)
    weight = np.exp(-0.5 * ((y - true_log_hr) / SE) ** 2)  # how well each world's truth fits the result
    order = np.argsort(true_log_hr)  # worlds from the best true HR to the worst
    running = np.cumsum(weight[order]) / weight.sum()  # running share of the weight
    median = np.exp(true_log_hr[order][np.searchsorted(running, 0.5)])  # weighted median true HR
    return median, weight[true_log_hr < 0].sum() / weight.sum(), weight  # best guess, P(benefit), weights


median_bar, p_benefit_bar, wts = read_with_worlds(VALUE["hr_needed"]["mace4_interim"])  # a result exactly at the bar
print(f"Result at the bar (0.862): posterior median true HR {median_bar:.3f}; P(benefit) {p_benefit_bar:.4f}")  # 0.830 and 0.9915
print(f"Prior (before the result): median true HR where the drug works {np.exp(np.median(true_log_hr[works])):.3f}; P(benefit) {works.mean():.3f}")  # 0.800 and 0.900
if CHECK:  # course author's check
    assert abs(median_bar - VALUE["posterior_hr_at_bar_by_prior"]["The base case's worlds"]) < 0.002 and abs(p_benefit_bar - VALUE["p_benefit_at_bar_by_prior"]["The base case's worlds"]) < 0.0005  # the same as step 16

# %% [markdown]
# **What it shows.** Under the forecast's own prior, a result at the bar means a true HR of about 0.830 (the worlds pull
# the 0.862 toward their centre of 0.80) and a 99.1% chance of benefit. A sceptic reads the same result as 0.882. **The
# difference between a standard and a Bayesian reading is the prior**, so a Bayesian answer must always say which prior
# it used.
#
# **What Part 3 showed.** The forecast's worlds work as a prior: weight each world by how well it fits the result, then
# count. With this prior a stop at the bar means a true HR near 0.83.
#
# **Break: 10 minutes.**

# %% [markdown]
# ## Part 4. Defending the forecast: assumptions and stress tests (25 minutes)
#
# **The question.** If someone challenges the 68.9%, what do you answer?
#
# **A defence has four parts.**
#
# 1. **Show the machinery is right.** Simple cases by hand (Sessions 3 and 4), the false-positive check (Session 5:
#    0.20% false stops, 2.46% false wins if the drug does nothing), and an exact reproduction (Session 7).
# 2. **Say what kind of statement each input is.** The next cell reads the forecast's assumption register.
# 3. **Name the inputs that carry the answer**, and how good the evidence for them is.
# 4. **Show a credible case that weakens or reverses the result**, and what would settle it.

# %%
REG = pd.read_csv("data/table_assumption_register_v08.csv")  # the forecast's assumption register (v08, step 19)
REG["kind (short)"] = REG.kind.str.extract(r"^(empirical|sponsor|model judgment|computed|method|setting)")[0].replace({"sponsor": "company statement or decision"})  # the leading word of each kind
display(REG["kind (short)"].value_counts().rename_axis("kind of statement").reset_index(name="assumptions"))  # counts by kind
key = REG[REG.name.isin(["k", "ldl_fall_pct_by_half_year", "lipid_worth", "p_no_benefit", "d4_interim", "z4_interim_bar"])][["what", "value", "kind", "if the alternative is used", "support"]]  # a few important rows
with pd.option_context("display.max_colwidth", 90):  # keep the texts readable
    display(key)  # the rows that matter most
if CHECK:  # course author's check
    counts = REG["kind (short)"].value_counts()  # counts by kind
    assert counts["model judgment"] == 14 and counts["company statement or decision"] == 10 and counts["empirical"] == 1 and len(REG) == 32  # quoted below

# %% [markdown]
# **What it shows.** Of 32 numbered assumptions, 14 are model judgments, 10 are company statements or decisions, and
# only 1 is a measured input (the statin rule). Two carry the answer: **k = 1.0** (a judgment; five add-on trials give
# 0.59) and a **flat 36.5% LDL-C fall** (a company statement; BROADWAY measured 24% at one year in everyone
# randomized). The assumptions report (v08) shows the source of each, with screenshots.
#
# **Stress tests.** The next cell re-runs the forecast (all 200,000 worlds) under three challenges: a drug that does
# nothing at all (the machinery must give a small number), the two weak inputs at their measured values (a credible case
# that reverses the result), and an optimistic case.

# %%
U_GAP = np.random.default_rng(SEED + 9).random(N)  # the MACE-3 gap, as in Session 7
G["r3"] = rng.standard_normal(N)  # keeps the stream order the same as the forecast (not used here)
MIX = {"year 1": np.array(VALUE["mix_year1"]), "year 2": np.array(VALUE["mix_later"]), "year 3 on": np.array(VALUE["mix_later"])}  # event mix by period
RRCOL = {"year 1": "rr_year1", "year 2": "rr_year2", "year 3 on": "rr_year3on"}  # rate-ratio column by period
B_PERIOD = {p: float(np.sum(MIX[p] / MIX[p].sum() * np.log(VALUE["rr_by_type"][RRCOL[p]]))) for p in MIX}  # mixed ln(rate ratio) per mmol/L
SHARE_INT = np.array(VALUE["share_interim_by_half_year"])  # share of interim events by half-year
SHARE_ADD = (np.array(VALUE["share_final_by_half_year"]) * D4F - SHARE_INT * D4I) / (D4F - D4I)  # share of the added events


def run_forecast(ldl_path, k_mean_sd, worth_mean_sd=(1.0, 0.0), p_no_benefit=0.10):  # Session 7's forecast, all 200,000 worlds
    mmol = np.array(ldl_path) / 100 * VALUE["baseline_ldl_mgdl"] / VALUE["mgdl_per_mmol"]  # LDL-C fall by half-year, mmol/L
    log_hr_half = np.array([0.0 if (h + 1) in VALUE["no_benefit_half_years"] else mmol[h] * B_PERIOD[p] for h, p in enumerate(VALUE["half_year_period"])])  # each half-year at k = 1
    w_ = U["null"] >= p_no_benefit  # does the drug work
    k_ = np.clip(k_mean_sd[0] + k_mean_sd[1] * G["k"], 0, None)  # k
    worth = np.clip(worth_mean_sd[0] + worth_mean_sd[1] * stats.norm.ppf(U["m"]), 0, 1)  # lipid worth
    l4 = np.where(w_, k_ * worth * np.sum(SHARE_INT * log_hr_half), 0.0)  # true interim MACE-4 ln(HR)
    l_add = np.where(w_, k_ * worth * np.sum(SHARE_ADD * log_hr_half), 0.0)  # true ln(HR) of the added events
    gap = VALUE["mace3_gap"][0] + (VALUE["mace3_gap"][1] - VALUE["mace3_gap"][0]) * U_GAP  # MACE-3 gap
    l3 = np.where(w_, np.log(np.clip(np.exp(l4) - gap, VALUE["mace3_hr_floor"], None)), 0.0)  # true MACE-3 ln(HR)
    z4 = -l4 * np.sqrt(D4I) / 2 + G["e4"]  # interim MACE-4 Z
    z3 = -l3 * np.sqrt(D3I) / 2 + RHO * G["e4"] + np.sqrt(1 - RHO ** 2) * G["e3"]  # interim MACE-3 Z
    stop = (z4 > C4) & (z3 > C3)  # stop rule
    z_final = (np.sqrt(D4I) * z4 + np.sqrt(D4F - D4I) * (-l_add * np.sqrt(D4F - D4I) / 2 + G["e4_inc"])) / np.sqrt(D4F)  # final Z
    return 100 * stop.mean(), 100 * (stop | (z_final > CF)).mean()  # stop %, win %


FLAT = VALUE["ldl_fall_pct_by_half_year"]  # the base case's flat 36.5%
FADE = VALUE["ldl_fall_pct_by_half_year_bw_fade"]  # BROADWAY's fade: 30.9%, 29.2%, then 24.0%
STRESS = pd.DataFrame([
    ("Base case", *run_forecast(FLAT, VALUE["k"])),  # the forecast
    ("The drug does nothing (null check)", *run_forecast(FLAT, VALUE["k"], p_no_benefit=1.0)),  # every world has HR 1
    ("Measured k (0.59 ± 0.20) and BROADWAY's LDL-C fade", *run_forecast(FADE, ALT["k"])),  # the credible reversing case
    ("Optimistic: k 1.2 ± 0.25, no no-effect worlds", *run_forecast(FLAT, [1.2, 0.25], p_no_benefit=0.0)),  # an optimistic case
], columns=["stress test", "stop (%)", "win by the end (%)"])  # one row per test
display(STRESS.round(2))  # show them
print(STRESS.round(2).to_string(index=False))  # the same as text
if CHECK:  # course author's check
    assert abs(STRESS["stop (%)"][0] - 100 * VALUE["p_stop_interim"]) < 1e-4 and STRESS["stop (%)"][1] < 0.3 and STRESS["win by the end (%)"][1] < 2.6  # machinery checks
    assert abs(STRESS["stop (%)"][2] - VALUE["one_at_a_time_stop_pct"]["LDL-C fade and k 0.59 together"]) < 0.01  # the forecast's 12.3%

# %% [markdown]
# **What it shows.**
#
# - **The null check passes:** if the drug does nothing, the machinery gives 0.20% stops and 2.52% wins by the end in
#   these 200,000 worlds. The exact value is 2.46% (Session 5); the difference is within twice the simulation error
#   (0.035 points).
# - **A credible reversing case:** with the measured k and BROADWAY's LDL-C fade, the stop chance falls from 68.9% to
#   **12.3%**, and the win by the end from 87.2% to 43.2%. This case uses only measured values, so it cannot be
#   dismissed.
# - **What would settle it:** PREVAIL's own LDL-C (or apoB) over time in everyone randomized would test the 36.5%;
#   only PREVAIL's outcome result can test k.
#
# **A fair one-paragraph defence** (adapt it with your own numbers): "The 68.9% rests on standard, checked machinery
# and on two inputs: full statin-like benefit per mmol/L (k = 1.0) and a 36.5% LDL-C fall held for the whole trial.
# Neither is measured: the add-on trials delivered k = 0.59, and BROADWAY's fall in everyone randomized was 24% at one
# year. With both at their measured values the stop chance is 12%. The base case is therefore an optimistic working
# assumption, and the honest range is wide."
#
# **What Part 4 showed.** A defence checks the machinery, sorts the inputs by kind, names the inputs that carry the
# answer and shows a credible case against it. For PREVAIL the machinery passes; the answer depends on two unmeasured
# inputs.

# %% [markdown]
# ## Part 5. Your own scenario, and the end of the course (20 minutes)
#
# **Your task.** Choose your own values for the four inputs below, with a reason for each. Run the cell. Then write three
# sentences in the white cell under it: your stop chance, the input you are least sure of, and what data would change
# your mind.
#
# Ideas: k between 0.59 (add-on trials) and 1.0 (base case), perhaps 0.66 (REVEAL, the CETP inhibitor that worked); an
# LDL-C fall from Session 2's dilution calculation (for example 34.7% with 8% drug-stopping a year); a lipid worth of
# 1.0 or 0.78; a no-effect chance of 10% or more.

# %%
MY_SCENARIO = {  # change these four values, with a reason for each in the comment
    "k_mean_sd": (0.8, 0.25),  # k: centre and spread; my reason: halfway between the add-on trials and the base case
    "ldl_fall_pct": 34.7,  # LDL-C fall held for the whole trial; my reason: Session 2 with 8% drug-stopping a year
    "worth_mean_sd": (1.0, 0.0),  # lipid worth: centre and spread; my reason: LDL-C is the scale of the statin evidence
    "p_no_benefit": 0.10,  # chance the drug does nothing; my reason: the base case's value
}  # your scenario
my_stop, my_win = run_forecast([MY_SCENARIO["ldl_fall_pct"]] * 14, MY_SCENARIO["k_mean_sd"], MY_SCENARIO["worth_mean_sd"], MY_SCENARIO["p_no_benefit"])  # forecast run, 200,000 worlds
print(f"My scenario (forecast run, 200,000 worlds): stop {my_stop:.1f}%, win by the end {my_win:.1f}%  |  base case: 68.9% and 87.2%")  # compare
if CHECK:  # course author's check
    assert abs(my_stop - 48.2) < 0.05  # the example scenario's stop chance, quoted below

# %% [markdown]
# **My forecast and why** (write here; double-click to edit):
#
# - My stop chance is ...% because ...
# - The input I am least sure of is ... because ...
# - I would change my mind if ...
#
# (The example values above, k 0.8 and a 34.7% fall, give a 48.2% stop chance.)
#
# ### Check yourself (whole course)
#
# 1. In one sentence each: risk set, log-rank score, hazard ratio, power, alpha, k, posterior.
# 2. Why does the number of events, not patients, set the precision?
# 3. Why does leaving the trial move the date but not the stop chance, while stopping the drug changes the stop chance?
# 4. Why is the forecast (68.9%) below the power at the centre (84.2%)?
# 5. What would you ask the company to publish to test the forecast before the interim?
#
# <details><summary>Show the answers</summary>
#
# 1. Risk set: the patients still followed and event-free just before an event. Log-rank score: expected minus observed
#    obicetrapib events, added over events. Hazard ratio: the ratio of event rates. Power: the chance of crossing a bar
#    for a given true effect. Alpha: the false-positive budget. k: the share of the statin benefit per mmol/L a drug
#    delivers. Posterior: the belief after combining a prior with the data.
# 2. Each event adds about 1/4 to the variance of the score; censored patients add nothing to it. So SE ≈ 2 / √D.
# 3. The analysis happens at a fixed number of events, whenever they arrive; stopping the drug dilutes the LDL-C fall
#    and so the true HR.
# 4. 10% of worlds have no effect, and k varies; the stop chance curve bends, so low-k worlds cost more than high-k
#    worlds gain.
# 5. LDL-C (or apoB) over time in everyone randomized, and the share of patients still on the drug.
#
# </details>
#
# **The course in one paragraph.** A trial result is built event by event from risk sets (Sessions 2 and 3). Its
# precision depends on the number of events, and a bar turns a true effect into a chance of crossing (Sessions 4 and 5).
# PREVAIL's true effect is built from the LDL-C fall through the statin rule and k (Session 6). Averaging over 200,000
# possible worlds gives the forecast, 68.9% (Session 7). The answer depends mostly on two unmeasured inputs, and a
# credible case with measured values gives 12% (Session 8).
#
# **What Session 8 showed.** A Bayesian reading turns a result into a belief about the true HR; it depends on the prior,
# which must be stated. Defending a forecast means checking the machinery, sorting the inputs by kind, naming the ones
# that carry the answer and showing a credible case against it.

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
    "d4_interim",
    "d4_final",
    "d3_interim",
    "z4_interim_bar",
    "z3_interim_bar",
    "z_final_bar",
    "corr_mace4_mace3",
    "hr_needed",
    "posterior_hr_at_bar_by_prior",
    "p_benefit_at_bar_by_prior",
    "seed",
    "n_worlds",
    "p_no_benefit",
    "k",
    "k_addon_trials",
    "hr4_interim_at_k1",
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
    "mace3_gap",
    "mace3_hr_floor",
    "p_stop_interim",
    "one_at_a_time_stop_pct",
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
