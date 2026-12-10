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
# # Session 6: From LDL-C to a hazard ratio
#
# **PREVAIL teaching course, session 6 of 8 (2 hours).** Course version 1.1, 10 December 2026. The numbers come from the
# forecast of version v08 (frozen on 8 December 2026).
#
# **What you will be able to do after this session**
#
# 1. Convert an LDL-C fall between mg/dL and mmol/L.
# 2. Use the statin rule ("about 22% fewer events per mmol/L") and say why it multiplies rather than adds.
# 3. Build PREVAIL's true interim hazard ratio of 0.80 from the LDL-C fall, the benefit by year, the event mix and the
#    timing of the events.
# 4. Say what **k** is, read it off a trial, and pool five trials into one estimate (0.59).
# 5. Move the key inputs with sliders and see the true HR change against the 0.862 the trial needs to observe.
#
# **Timetable**
#
# | Time | Part |
# |---|---|
# | 0:00-0:05 | Recap of Session 5 |
# | 0:05-0:20 | Part 1. Units: from mg/dL to mmol/L |
# | 0:20-0:40 | Part 2. The statin rule |
# | 0:40-1:05 | Part 3. Benefit grows with time; the event-weighted HR |
# | 1:05-1:15 | Break |
# | 1:15-1:40 | Part 4. k: how much of the statin benefit a drug delivers |
# | 1:40-2:00 | Part 5. All the inputs with sliders, and wrap-up |
#
# **Recap of Session 5.** At 1,200 events PREVAIL stops if MACE-4 Z > 2.576 (observed HR below 0.862) and MACE-3
# Z > 2.241. At a true MACE-4 HR of 0.80 the chance of a stop is 84%; at 0.85, 51%. This session asks: where does a
# "true HR of 0.80" come from?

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


print(f"Setup done. Sliders available: {HAVE_WIDGETS}.")  # confirm

# %% [markdown]
# ## Part 1. Units: from mg/dL to mmol/L (15 minutes)
#
# **The question.** PREVAIL's patients start at an LDL-C of 103 mg/dL (company slide), and the base case assumes
# obicetrapib lowers it by 36.5% more than placebo, for the whole trial (centre of the company's "35-40%"). How big is
# that fall in mmol/L, the unit of the statin rule?
#
# **By hand.** 103 × 0.365 = 37.6 mg/dL. One mmol/L of LDL-C is 38.67 mg/dL, so 37.6 / 38.67 = **0.97 mmol/L**.
#
# **Where the evidence disagrees.** BROADWAY measured a fall of 24% at day 365 in everyone randomized (the patients who
# stayed on the drug kept about 35%). Session 2 showed why: patients stop the drug. The base case's 36.5% is a company
# statement; the measured value is lower. Part 5 lets you try both.

# %%
LDL0 = VALUE["baseline_ldl_mgdl"]  # 103 mg/dL at baseline (company)
FALL = VALUE["ldl_fall_pct_by_half_year"][0]  # 36.5%: the base case's fall against placebo
MGDL = VALUE["mgdl_per_mmol"]  # 38.67 mg/dL per mmol/L
fall_mgdl = LDL0 * FALL / 100  # the fall in mg/dL
fall_mmol = fall_mgdl / MGDL  # the fall in mmol/L
print(f"{LDL0} mg/dL x {FALL}% = {fall_mgdl:.1f} mg/dL = {fall_mmol:.3f} mmol/L")  # 37.6 mg/dL = 0.972 mmol/L
if CHECK:  # course author's check
    assert abs(fall_mgdl - 37.6) < 0.05 and abs(fall_mmol - 0.97) < 0.005 and abs(fall_mmol - VALUE["ldl_fall_mmol"]) < 1e-3  # quoted above
for shot in ["src_deck_prevail_baseline.png", "src_deck_ldl_35_40.png", "src_broadway_tab2.png"]:  # the three sources
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 25
# (PREVAIL baseline lipids). Company statement. (2) The same presentation, slide 3 (LDL-C lowering of obicetrapib,
# "35-40%"). Company statement. (3) Nicholls SJ et al. BROADWAY. N Engl J Med 2025;393:51-62, Table 2, page 57
# (LDL-C at day 365, everyone randomized). Peer-reviewed.
#
# **What Part 1 showed.** The base case's fall is 0.97 mmol/L. The measured fall at one year in BROADWAY was lower.

# %% [markdown]
# ## Part 2. The statin rule (20 minutes)
#
# **The question.** In the statin trials, how much did each mmol/L of LDL-C lowering cut events?
#
# **The rule.** The Cholesterol Treatment Trialists (CTT, Lancet 2010; 26 trials, 170,000 patients) found about **22%
# fewer major vascular events per 1 mmol/L lower LDL-C**: a rate ratio of 0.78 per mmol/L.
#
# **Why it multiplies.** Each mmol/L takes 22% off what is left. Two mmol/L: 0.78 × 0.78 = 0.61, not 1 − 0.44 = 0.56.
# For any fall Δ (in mmol/L): rate ratio = 0.78^Δ = e^(Δ × ln 0.78). On the log scale the rule is a straight line:
# ln(HR) = Δ × ln(0.78). That is why the forecast works with ln(HR).
#
# **By hand.** 0.78^0.97 = e^(0.97 × −0.248) = e^(−0.241) = **0.785**. This is the "short rule". The forecast's answer is
# a little weaker, 0.80, because of Part 3.
#
# **Predict first.** Is 0.78^0.5 closer to 0.89 or to 0.61?

# %%
display(Image(filename="data/sources/src_ctt2010_abstract.png", width=600))  # CTT 2010 abstract
SHOWN.add("src_ctt2010_abstract.png")  # remember it for the source list at the end
for delta in [0.5, 0.97, 1.0, 2.0]:  # some LDL-C falls in mmol/L
    print(f"Fall {delta} mmol/L: 0.78 ** {delta} = {0.78 ** delta:.3f}  (ln HR = {delta * np.log(0.78):+.3f})")  # the rule
if CHECK:  # course author's check
    assert abs(0.78 ** fall_mmol - 0.785) < 0.0005 and abs(0.78 ** 2 - 0.608) < 0.0005  # quoted above

# %% [markdown]
# *Source.* Cholesterol Treatment Trialists' (CTT) Collaboration. Efficacy and safety of more intensive lowering of LDL
# cholesterol. Lancet 2010;376:1670-81, abstract. Peer-reviewed.
#
# **What Part 2 showed.** The statin rule is multiplicative: 0.78 per mmol/L, so 0.97 mmol/L gives 0.785 if the full
# benefit applied from day one.

# %% [markdown]
# ## Part 3. Benefit grows with time; the event-weighted HR (25 minutes)
#
# **The question.** Statin benefit is smaller in the first year than later. PREVAIL's interim counts events from every
# year of follow-up. What single HR does the interim see?
#
# **The evidence.** CTT's web appendix gives the rate ratio per mmol/L year by year: for major vascular events about
# 0.88 in year 1 and 0.72 to 0.77 later. In BROADWAY the curves parted only after about six months (company landmark
# analysis). The forecast therefore:
#
# 1. gives **no benefit in the first half-year**;
# 2. uses rate ratios per mmol/L by **kind of event** and **period** (year 1, year 2, year 3 on), checked against CTT;
# 3. weights the kinds of event by their share of MACE-4 (the **event mix**);
# 4. averages ln(HR) over the half-years, weighted by the **share of the interim's events** that happen in each
#    half-year of follow-up.
#
# **Toy example of step 4.** If 30% of events happen when the HR is 0.94 and 70% when it is 0.88, the trial sees
# e^(0.3 × ln 0.94 + 0.7 × ln 0.88) = **0.898**: closer to 0.88, because more events happen then.

# %%
display(Image(filename="data/sources/src_ctt2010_webfig1_by_year.png", width=600))  # CTT by year
display(Image(filename="data/sources/src_invday_slide89_landmark.png", width=600))  # BROADWAY landmark at 6 months
SHOWN.update(["src_ctt2010_webfig1_by_year.png", "src_invday_slide89_landmark.png"])  # remember both for the source list at the end
print(f"Toy: exp(0.3 ln 0.94 + 0.7 ln 0.88) = {np.exp(0.3 * np.log(0.94) + 0.7 * np.log(0.88)):.3f}")  # 0.898
if CHECK:  # course author's check
    assert abs(np.exp(0.3 * np.log(0.94) + 0.7 * np.log(0.88)) - 0.898) < 0.0005  # quoted above

# %% [markdown]
# *Sources.* (1) CTT Collaboration. Lancet 2010;376:1670-81, web appendix, Webfigure 1, page 4. Peer-reviewed.
# (2) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 89 (BROADWAY MACE-4, landmark analysis at 6 months).
# Company statement; post hoc.
#
# **The build, in code.** The next cell rebuilds the forecast's true interim HR from the ledger, half-year by half-year.
# Look at the table before the total.

# %% [markdown]
# **Where the event types and the mix come from.** The kinds of MACE-4 event follow the company's current definition (slide 87). The shares of each kind are a model choice; BROADWAY's MACE components (slide 21) are the check.

# %%
for shot in ["src_invday_slide87_endpoints.png", "src_deck_broadway_components.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 87 (change of the MACE-3 and MACE-4 definitions). Company statement. (2) NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 21 (BROADWAY MACE components). Company statement; exploratory endpoint.

# %%
TYPES = VALUE["event_types"]  # the five kinds of MACE-4 event
RR = pd.DataFrame(VALUE["rr_by_type"], index=TYPES)  # rate ratio per mmol/L by kind of event and period (ledger)
MIX = pd.DataFrame({"year 1": VALUE["mix_year1"], "later": VALUE["mix_later"]}, index=TYPES)  # share of each kind of event (ledger)
display(pd.concat([RR, MIX.add_prefix("mix ")], axis=1))  # the inputs side by side
PERIOD = VALUE["half_year_period"]  # period of each of the 14 half-years
SHARE_INT = np.array(VALUE["share_interim_by_half_year"])  # share of the interim's events in each half-year
column = {"year 1": "rr_year1", "year 2": "rr_year2", "year 3 on": "rr_year3on"}  # rate-ratio column for each period


def interim_log_hr(fall_pct=36.5, k=1.0, worth=1.0, no_benefit_half_years=len(VALUE["no_benefit_half_years"])):  # true interim MACE-4 ln(HR), built as in the forecast
    mmol = LDL0 * fall_pct / 100 / MGDL  # the LDL-C fall in mmol/L
    rows = []  # one row per half-year
    for h, period in enumerate(PERIOD):  # h = 0 is months 0-6
        mix = MIX["year 1"] if period == "year 1" else MIX["later"]  # the event mix of this period
        mixed_log_rr = float(np.sum(mix / mix.sum() * np.log(RR[column[period]])))  # mix-weighted ln(rate ratio) per mmol/L
        log_hr = 0.0 if h < no_benefit_half_years else k * worth * mmol * mixed_log_rr  # no benefit at first; then k x worth x mmol x ln(rate ratio)
        rows.append({"half-year": h + 1, "period": period, "share of interim events": SHARE_INT[h], "ln HR": log_hr, "HR": np.exp(log_hr)})  # one row
    table = pd.DataFrame(rows)  # the 14 half-years
    return float(np.sum(table["share of interim events"] * table["ln HR"])), table  # event-weighted ln(HR), and the table


LOG_HR_K1, BUILD = interim_log_hr()  # the base case at k = 1
display(BUILD.round(4))  # the half-years: no benefit in the first; growing benefit later
print(f"True interim MACE-4 HR at k = 1: exp({LOG_HR_K1:.4f}) = {np.exp(LOG_HR_K1):.3f}")  # 0.800
if CHECK:  # course author's check
    assert abs(np.exp(LOG_HR_K1) - VALUE["hr4_interim_at_k1"]) < 1e-4  # the forecast's 0.8005

# %%
fig, (ax_hr, ax_sh) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True)  # two panels, one above the other, same x axis
ax_hr.plot(BUILD["half-year"], BUILD["HR"], "o-", color=GOLD, lw=1.6)  # the true HR in each half-year
ax_hr.axhline(np.exp(LOG_HR_K1), color=GOLD, ls="--", lw=1.0)  # the event-weighted HR
ax_hr.text(14.3, np.exp(LOG_HR_K1) + 0.01, f"weighted: {np.exp(LOG_HR_K1):.3f}", fontsize=8, va="bottom")  # label above the line
ax_hr.set_ylim(0.65, 1.03)  # HR range
ax_hr.set_ylabel("True HR in\nthe half-year")  # top axis
ax_hr.set_title("Most interim events come early, when the benefit is smallest: the interim sees 0.80")  # takeaway
ax_sh.bar(BUILD["half-year"], 100 * BUILD["share of interim events"], color=GREY)  # where the interim's events are
ax_sh.set_ylabel("Share of interim\nevents (%)")  # bottom axis
ax_sh.set_xlabel("Half-year of follow-up (1 = months 0-6)")  # x axis
ax_sh.set_xlim(0.4, 16.5)  # room for the label on the right
plt.show()  # draw it

# %% [markdown]
# **What it shows.** The first half-year has the most events and no benefit. Later half-years have HRs near 0.75, but
# fewer of the interim's events. The weighted result is 0.800, weaker than the short rule's 0.785.
#
# ### Your turn 1
#
# Give the drug its benefit from day one: use `interim_log_hr(no_benefit_half_years=0)`. What is the true interim HR?
# Three decimal places. **Predict first:** above or below 0.800?

# %%
my_answer_1 = None  # for example np.exp(interim_log_hr(no_benefit_half_years=0)[0])

# %%
check("Your turn 1", my_answer_1, float(np.exp(interim_log_hr(no_benefit_half_years=0)[0])), tol=0.0006)  # about 0.782

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# About 0.782: lower (better), because the 18% of interim events in the first half-year now get a benefit too.
#
# </details>
#
# **What Part 3 showed.** The true interim HR is an average of ln(HR) over the interim's events. Because benefit grows
# with time and many events come early, the interim sees 0.80 at k = 1.
#
# **Break: 10 minutes.**

# %% [markdown]
# ## Part 4. k: how much of the statin benefit a drug delivers (25 minutes)
#
# **The question.** Does every LDL-C-lowering drug deliver the statin benefit per mmol/L?
#
# **The definition.** k is the share of the statin benefit delivered, on the log scale:
# ln(observed HR) = k × ln(HR the statin rule predicts for that trial). k = 1: full benefit. k = 0.5: half, on the log
# scale. The base case uses **k = 1.0** (a model judgment); the measured value from five add-on trials is lower.
#
# **Toy example.** A trial observed an HR of 0.88 where the statin rule predicted 0.80 (for its LDL-C fall and its
# length). k = ln 0.88 / ln 0.80 = **0.57**.
#
# **The five add-on trials** (drugs added to statins; their k values were computed in the forecast's v03 step 07 from
# each trial's HR, LDL-C fall and length): IMPROVE-IT (ezetimibe), FOURIER and VESALIUS-CV (evolocumab), ODYSSEY
# OUTCOMES (alirocumab), CLEAR Outcomes (bempedoic acid). Two more for reference: REVEAL (anacetrapib, a CETP inhibitor
# like obicetrapib) and BROADWAY (obicetrapib itself, only 114 events).
#
# **Pooling.** To combine trials we take a **weighted average**, with each trial weighted by its precision,
# 1 / SE². A trial with a narrow interval counts more. Here SE = (upper − lower) / (2 × 1.96).
#
# **Toy pooling.** k = 0.6 with SE 0.1 and k = 1.0 with SE 0.3: weights 100 and 11.1, so the pooled k is
# (100 × 0.6 + 11.1 × 1.0) / 111.1 = **0.64**: close to the precise trial.

# %%
print(f"Toy: k = ln 0.88 / ln 0.80 = {np.log(0.88) / np.log(0.80):.2f}; pooled = {(100 * 0.6 + (1 / 0.09) * 1.0) / (100 + 1 / 0.09):.2f}")  # 0.57 and 0.64
K = pd.DataFrame([(t, *v) for t, v in VALUE["k_addon_trials"].items()], columns=["trial", "k", "low", "high"])  # the five trials' k and 95% interval
K["SE"] = (K.high - K.low) / (2 * 1.96)  # standard error of each k
K["weight"] = 1 / K.SE ** 2  # precision
display(K.round(3))  # the table
pooled = float(np.sum(K.weight * K.k) / K.weight.sum())  # weighted average
pooled_se = float(1 / np.sqrt(K.weight.sum()))  # its standard error
print(f"Pooled k = {pooled:.3f} (95% interval {pooled - 1.96 * pooled_se:.3f} to {pooled + 1.96 * pooled_se:.3f})")  # 0.591 (0.448 to 0.733)
print(f"REVEAL (non-HDL-C): k = {VALUE['k_reveal_nonhdl']:.2f}; BROADWAY: k = {VALUE['k_broadway_implied'][0]:.2f} ({VALUE['k_broadway_implied'][1]:.2f} to {VALUE['k_broadway_implied'][2]:.2f})")  # the two CETP references
if CHECK:  # course author's check
    assert abs(pooled - VALUE["k_pooled_three_ways"]["classic"][0]) < 0.001 and abs(np.log(0.88) / np.log(0.80) - 0.57) < 0.005  # 0.591 and 0.57

# %% [markdown]
# **Where each trial's numbers come from.** The CTT interpretation that the benefit per mmol/L is the same for any drug that lowers LDL-C, then each add-on trial's LDL-C difference and hazard ratio, REVEAL's result, and BROADWAY's MACE result.

# %%
for shot in ["src_ctt2010_interpretation.png", "src_improveit_ldl.png", "src_fourier_ldl.png", "src_odyssey_ldl.png", "src_odyssey_tab2.png", "src_clear_abstract.png", "src_vesalius_abstract.png", "src_vesalius_ldl.png", "src_reveal_fig2.png", "src_broadway_mace.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) CTT Collaboration. Lancet 2010;376:1670-81, Summary (Interpretation), page 1670. Peer-reviewed. (2) Cannon CP et al. Ezetimibe added to statin therapy after acute coronary syndromes (IMPROVE-IT). N Engl J Med 2015;372:2387-97, abstract, page 2387. Peer-reviewed. Evidence for the alternative value. (3) FOURIER. N Engl J Med 2017;376:1713-22, abstract, page 1713. Peer-reviewed. Evidence for the alternative value. (4) Schwartz GG et al. Alirocumab and cardiovascular outcomes after acute coronary syndrome (ODYSSEY OUTCOMES). N Engl J Med 2018;379:2097-107, Results, page 2102 (LDL-C). Peer-reviewed. Evidence for the alternative value. (5) ODYSSEY OUTCOMES. N Engl J Med 2018;379:2097-107, Table 2, page 2103 (hazard ratio). Peer-reviewed. Evidence for the alternative value. (6) Nissen SE et al. Bempedoic acid and cardiovascular outcomes in statin-intolerant patients (CLEAR Outcomes). N Engl J Med 2023;388:1353-64, abstract, page 1353. Peer-reviewed. (7) Bohula EA et al. Evolocumab in patients without a previous myocardial infarction or stroke (VESALIUS-CV). N Engl J Med 2026;394:117-28, abstract, page 117. Peer-reviewed. (8) VESALIUS-CV. N Engl J Med 2026;394:117-28, Results (Lipid Data), page 120 (median baseline LDL-C). Peer-reviewed. (9) HPS3/TIMI55-REVEAL Collaborative Group. Effects of anacetrapib in patients with atherosclerotic vascular disease (REVEAL). N Engl J Med 2017;377:1217-27, Figure 2, page 1224. Peer-reviewed. Evidence for the alternative value. (10) BROADWAY. N Engl J Med 2025;393:51-62, Results, page 59 (MACE, exploratory). Peer-reviewed.

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.4))  # one chart
rows_plot = list(K[["trial", "k", "low", "high"]].itertuples(index=False)) + [("Pooled, five trials", pooled, pooled - 1.96 * pooled_se, pooled + 1.96 * pooled_se), ("REVEAL (CETP)", VALUE["k_reveal_nonhdl"], np.nan, np.nan)]  # rows of the chart
for y, (name, k_, lo, hi) in enumerate(reversed(rows_plot)):  # bottom to top
    colour = NOTE if name.startswith("Pooled") else INK  # the pooled row in dark grey (the measured value)
    if not np.isnan(lo):  # an interval exists
        ax.hlines(y, lo, hi, color=colour, lw=1.4)  # the 95% interval
    ax.plot(k_, y, "D" if name.startswith("Pooled") else "o", color=colour, ms=7, mfc="white" if name.startswith("Pooled") else colour)  # the estimate
    ax.text(-0.05, y, name, ha="right", va="center", fontsize=8)  # label
ax.axvline(1.0, color=GOLD, lw=2.0)  # the base case's k
ax.text(1.02, len(rows_plot) - 0.6, "base case: k = 1.0", fontsize=8)  # label
ax.set_xlim(0, 1.8)  # x range
ax.set_ylim(-0.6, len(rows_plot) - 0.2)  # y range
ax.set_yticks([])  # names are written beside the rows
ax.grid(axis="y", visible=False)  # no horizontal grid
ax.set_xlabel("k: share of the statin benefit per mmol/L delivered")  # x axis
ax.set_title("Add-on drugs delivered about 0.6 of the statin benefit; the base case assumes 1.0")  # takeaway
plt.show()  # draw it

# %% [markdown]
# **What it shows.** Four of the five add-on trials sit between 0.5 and 0.7; CLEAR Outcomes is near 1.0 with a wide
# interval. Pooled, k = 0.59 (0.45 to 0.73). REVEAL, the one CETP inhibitor that cut events, gives 0.66. BROADWAY's own
# estimate (3.8, from −2.3 to 9.8) is too uncertain to help. The base case's k = 1.0 is a judgment that obicetrapib
# differs from these drugs; the assumptions report rates that argument "weak".
#
# **What Part 4 showed.** k measures how much of the statin benefit a drug delivers. Pooled across five add-on trials it
# is 0.59, well below the base case's 1.0. k is the input that moves the forecast most (Session 7).

# %% [markdown]
# ## Part 5. All the inputs with sliders, and wrap-up (20 minutes)
#
# **The question.** How do the LDL-C fall, k, the lipid worth and the delay together move the true interim HR, and
# where does it sit against the 0.862 the trial must observe?
#
# **Lipid worth** is the value of a mmol/L lowered by obicetrapib compared with one lowered by a statin (base case 1.0;
# an apoB-based view gives about 0.78). It multiplies the same way as k.
#
# **MACE-3.** The forecast sets the MACE-3 HR 0.01 to 0.07 below the MACE-4 HR (a working rule; six trials showed gaps
# of 0.00 to 0.06). Session 7 draws it at random in each world.

# %% [markdown]
# **Where the lipid worth comes from.** The base case's worth of 1.0 is a model judgment. The company's own explanation of BROADWAY's result and the genetic study of CETP variants (which follow apoB, not LDL-C) are below.

# %%
for shot in ["src_deck_explaining_21pct.png", "src_ference2017_fig4.png"]:  # the source screenshots for the numbers above
    display(Image(filename=f"data/sources/{shot}", width=560))  # the screenshot
    SHOWN.add(shot)  # remember it, so the source list at the end of the session does not repeat it

# %% [markdown]
# *Sources, in the order shown.* (1) NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 23 ("Explaining BROADWAY's observed 21% MACE reduction"). Company statement; hypothetical calculation. (2) Ference BA et al. Association of genetic variants related to CETP inhibitors and statins with lipoprotein levels and cardiovascular risk. JAMA 2017;318:947-56, Figure 4, page 954. Peer-reviewed. Evidence for the alternative value.

# %%
NEEDED = VALUE["hr_needed"]["mace4_interim"]  # observed MACE-4 HR needed at the interim: 0.862


def show_true_hr(fall_pct=36.5, k=1.0, worth=1.0, no_benefit_half_years=1):  # chart: the true interim HR and the chance that MACE-4 crosses
    log_hr, table = interim_log_hr(fall_pct, k, worth, no_benefit_half_years)  # the build
    hr = np.exp(log_hr)  # the true interim HR
    p_cross = stats.norm.cdf(-log_hr * np.sqrt(VALUE["d4_interim"]) / 2 - VALUE["z4_interim_bar"])  # chance MACE-4 crosses at this true HR (Session 4)
    fig, ax = plt.subplots(figsize=(6.5, 1.9))  # a short chart
    ax.axvline(NEEDED, color=INK, ls="--", lw=1.0)  # the observed HR needed
    ax.text(NEEDED + 0.004, 0.25, "observed HR\nneeded: 0.862", fontsize=8)  # label
    ax.plot(hr, 0, "o", color=GOLD, ms=12, mec="white")  # the true HR
    ax.set_xlim(0.65, 1.02)  # x range
    ax.set_ylim(-0.5, 0.6)  # y range
    ax.set_yticks([])  # no y axis
    ax.grid(axis="y", visible=False)  # no horizontal grid
    ax.spines["left"].set_visible(False)  # no left line
    ax.set_xlabel("True interim MACE-4 hazard ratio")  # x axis
    ax.set_title(f"Fall {fall_pct:.1f}%, k {k:.2f}, worth {worth:.2f}: true HR {hr:.3f}; MACE-4 crosses {100 * p_cross:.0f}% of the time")  # takeaway
    plt.show()  # draw it
    return round(hr, 4)  # the true HR


show_true_hr()  # the plain-Python way: try show_true_hr(fall_pct=24) or show_true_hr(k=0.59)
if HAVE_WIDGETS:  # the slider way
    widgets.interact(show_true_hr, fall_pct=widgets.FloatSlider(value=36.5, min=15, max=45, step=0.5), k=widgets.FloatSlider(value=1.0, min=0, max=1.5, step=0.01),  # LDL-C fall and k
                     worth=widgets.FloatSlider(value=1.0, min=0.5, max=1.2, step=0.01), no_benefit_half_years=widgets.IntSlider(value=1, min=0, max=4));  # worth and delay

# %%
CASES = pd.DataFrame([  # a few combinations
    ("Base case", 36.5, 1.0, 1.0),  # the forecast's centre
    ("BROADWAY's one-year fall (24%)", 24.0, 1.0, 1.0),  # measured LDL-C, full k
    ("k from the add-on trials (0.59)", 36.5, 0.59, 1.0),  # measured k
    ("apoB-based worth (0.78)", 36.5, 1.0, 0.78),  # lower worth
    ("Fall 24% and k 0.59", 24.0, 0.59, 1.0),  # both measured values
], columns=["case", "fall (%)", "k", "worth"])  # one row per case
CASES["true interim HR"] = [np.exp(interim_log_hr(f, k_, w)[0]) for f, k_, w in zip(CASES["fall (%)"], CASES.k, CASES.worth)]  # the build for each
CASES["MACE-4 crosses (%)"] = 100 * stats.norm.cdf(-np.log(CASES["true interim HR"]) * np.sqrt(VALUE["d4_interim"]) / 2 - VALUE["z4_interim_bar"])  # Session 4's power
display(CASES.round(3))  # the table
if CHECK:  # course author's check
    assert abs(np.exp(interim_log_hr(no_benefit_half_years=0)[0]) - 0.782) < 0.0005 and abs(np.exp(interim_log_hr(fall_pct=34.7)[0]) - 0.809) < 0.0005  # the two exercise answers
    assert abs(CASES["true interim HR"][1] - 0.864) < 0.0005 and abs(CASES["true interim HR"][2] - 0.877) < 0.0005 and abs(CASES["true interim HR"][4] - 0.917) < 0.0005  # quoted below

# %% [markdown]
# **What it shows.** At the base case the true HR (0.800) sits well below the 0.862 the trial must observe. With
# BROADWAY's one-year LDL-C fall (24%) it is 0.864, and with the add-on trials' k (0.59) it is 0.877: both on the wrong
# side of 0.862, where crossing is less likely than not. With both, 0.917. Session 7 turns this into the chance of a
# stop, allowing for the uncertainty in each input.
#
# ### Your turn 2
#
# Session 2 showed that 8% of patients stopping the drug each year, with a 40% fall on treatment, gives a fall of about
# 34.7% in the whole arm. What is the true interim HR with that fall and k = 1? Three decimal places.

# %%
my_answer_2 = None  # for example np.exp(interim_log_hr(fall_pct=34.7)[0])

# %%
check("Your turn 2", my_answer_2, float(np.exp(interim_log_hr(fall_pct=34.7)[0])), tol=0.0006)  # about 0.809

# %% [markdown]
# <details><summary>Show the answer</summary>
#
# About 0.809. A realistic amount of drug-stopping moves the true HR by about 0.01, much less than k or BROADWAY's
# one-year fall do.
#
# </details>
#
# ### Check yourself
#
# 1. Why is 0.78^2 = 0.61 and not 0.56?
# 2. Why does the interim see a weaker HR (0.80) than the short rule (0.785)?
# 3. A trial observed 0.90 where the statin rule predicted 0.80. What is its k?
# 4. Why does a trial with a narrow interval get more weight when pooling?
# 5. Which input moves the true HR more: k from 1.0 to 0.59, or drug-stopping of 8% a year?
#
# <details><summary>Show the answers</summary>
#
# 1. Each mmol/L takes 22% off what is left, so the effects multiply.
# 2. Many interim events come early, when the benefit is small or absent.
# 3. ln 0.90 / ln 0.80 = 0.47.
# 4. Its estimate is more precise; the weight is 1 / SE².
# 5. k: 0.800 to 0.877, against 0.800 to 0.809.
#
# </details>
#
# **Words from this session.** *mmol/L*: 38.67 mg/dL of LDL-C. *Statin rule*: rate ratio 0.78 per mmol/L. *Event mix*:
# shares of the kinds of event. *Event-weighted HR*: the average of ln(HR) over the events of an analysis. *k*: share of
# the statin benefit delivered. *Lipid worth*: value of a mmol/L lowered by this drug compared with a statin.
#
# **What Session 6 showed.** The base case turns a 0.97 mmol/L fall into a true interim HR of 0.80 through the statin
# rule, a six-month delay, benefit that grows by year and the timing of the interim's events. The decisive input is k:
# the base case assumes 1.0; five add-on trials give 0.59, which moves the true HR to 0.877, above the 0.862 the trial
# must observe.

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
    "baseline_ldl_mgdl",
    "ldl_fall_pct_by_half_year",
    "ldl_fall_pct_by_half_year_bw_fade",
    "mgdl_per_mmol",
    "ldl_fall_mmol",
    "rr_by_type",
    "no_benefit_half_years",
    "event_types",
    "mix_year1",
    "mix_later",
    "half_year_period",
    "share_interim_by_half_year",
    "hr4_interim_at_k1",
    "k",
    "k_addon_trials",
    "k_pooled_three_ways",
    "k_reveal_nonhdl",
    "k_broadway_implied",
    "lipid_worth",
    "mace3_gap",
    "hr_needed",
    "d4_interim",
    "z4_interim_bar",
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
