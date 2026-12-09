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
# # PREVAIL step 18: The trial populations behind the LDL-C rule, and which is closest to PREVAIL
#
# **Version v08, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Three questions about the trials that the LDL-C rule comes from. What, besides LDL-C,
# set their event rates and their benefit per mmol/L? Which population is closest to PREVAIL's? And how can one allow for
# baseline differences other than LDL-C? It changes no forecast number.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** The forecast borrows a rule from other trials: "each mmol/L of LDL-C lowering cuts
# events by about a fifth". Those trials enrolled different patients from PREVAIL. A difference between populations can
# matter in two ways, and they must be kept apart.
#
# - It can change **how often events happen** in the placebo arm. This moves the calendar: the date at which PREVAIL
#   reaches 1,200 events. It does not move the chance of a win, because PREVAIL's analyses are triggered by a count of
#   events (step 01).
# - It can change **how well the drug works**, as a hazard ratio. Only this moves the chance of a win.
#
# **Words used here.**
#
# - **Prognostic factor:** something that changes the event rate in both arms alike (age, diabetes, a recent heart
#   attack). **Effect modifier:** something that changes the hazard ratio itself. To carry a hazard ratio from one
#   population to another, only effect modifiers need an adjustment.
# - **Placebo event rate:** events per 100 patients per year in the placebo arm. Here: the share of placebo patients
#   with a primary-endpoint event, divided by the median follow-up in years. This is a rough rate (it reads slightly
#   low in long trials) and each trial counts different events.
# - **k:** the share of the statin-trial benefit per mmol/L that a trial delivered (step 07).
# - **Standardized distance:** a difference divided by the spread of that feature across the trials, so that years
#   of age, mg/dL and percentage points can be averaged.
# - **Meta-regression:** a straight-line fit across trials, each trial weighted by its precision.
#
# **Python used here** (step 00, Section 3): tables, arrays, a loop. Nothing new.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # lets pandas read a table typed in as text
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # the Normal curve
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display, Image  # show tables and source screenshots

THIS_STEP = "18"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
W = np.load("outputs/worlds_base_case.npz")  # the base case's 200,000 worlds (step 11)
D4I, D3I, D4F = VALUE["d4_interim"], VALUE["d3_interim"], VALUE["d4_final"]  # event counts (step 01)
C4, C3, CF = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"], VALUE["z_final_bar"]  # the three bars (step 10)
print(f"Ledger: {len(LEDGER)} rows; worlds: {len(W['stop']):,}; stop chance {W['stop'].mean():.1%}")  # confirm

# %% [markdown]
# ## Step 18. The populations behind the LDL-C rule
#
# **The question.** Did anything besides LDL-C set the event rate, or the benefit per mmol/L, in the trials the
# forecast leans on? Which of those populations is most like PREVAIL's? Can other baseline differences be allowed for?
#
# **Why it matters.** The base case applies the statin rule in full (k = 1.0). The add-on trials delivered less
# (k = 0.59 on average). If their populations explain the shortfall, and PREVAIL's population is different, the base
# case is easier to defend. If not, it is harder.
#
# **What we do.** Section 1 puts the baseline tables of eight trials and PREVAIL side by side. Section 2 looks at the
# placebo event rate. Section 3 looks at k. Section 4 ranks the populations by closeness to PREVAIL. Section 5 lists
# the ways to adjust and says which the forecast uses.
#
# ## Section 1. The populations, side by side
#
# **The question.** Who was in each trial, and how often did placebo patients have an event?
#
# **What we do.** We type one row per trial from Table 1 and the main result of each paper (screenshots below). The
# PREVAIL row is from the company's slides; no baseline paper for PREVAIL is in this project.
#
# **Toy example: a rough rate.** If 11.3% of placebo patients have an event over a median of 26 months (2.17 years),
# the rough rate is 11.3 / 2.17 = 5.2 per 100 patients per year.

# %%
print(f"Toy: 11.3 / (26 / 12) = {11.3 / (26 / 12):.1f} per 100 patients per year")  # the toy line
POP = pd.read_csv(io.StringIO("""trial|drug|who|years|age|diabetes|prior_mi|ldl|events|n|pct_paper|endpoint
IMPROVE-IT|ezetimibe|acute coronary syndrome in the last 10 days|6.0|63.6|27.3|20.7 before the index event|93.8|2742|9077|34.7 (7-year estimate)|CV death, MI, unstable angina, coronary revascularization after day 30, stroke
FOURIER|evolocumab|stable: earlier MI, stroke or leg-artery disease|2.167|62.5|36.5|81.3|92|1563|13780|11.3|CV death, MI, stroke, unstable angina, coronary revascularization
ODYSSEY OUTCOMES|alirocumab|acute coronary syndrome 1-12 months earlier|2.8|58.6|29.1|19.5 before the index event|92|1052|9462|11.1|coronary death, MI, ischaemic stroke, unstable angina
CLEAR Outcomes|bempedoic acid|statin-intolerant; 30% without earlier cardiovascular disease|3.383|65.5|46.3|not in Table 1 (51% coronary disease)|139.0|927|6978|13.3|CV death, MI, stroke, coronary revascularization
VESALIUS-CV|evolocumab|no earlier MI or stroke; atherosclerosis or high-risk diabetes|4.6|66|58|0 (by design)|122|907|6128|16.2 (5-year estimate)|coronary death, MI, ischaemic stroke, ischaemia-driven arterial revascularization
REVEAL|anacetrapib|stable vascular disease on atorvastatin|4.1|67|37.2|not in Table 1 (88% coronary disease)|61|1803|15224|11.8|coronary death, MI, coronary revascularization
ACCELERATE|evacetrapib|high-risk vascular disease; 31% with a recent acute coronary syndrome|2.333|65.0|67.9|60.1|81.1|776|6054|12.8|CV death, MI, stroke, coronary revascularization, unstable angina
BROADWAY|obicetrapib|cardiovascular disease (88%) or familial hypercholesterolaemia, on maximum therapy|1.0|65.3|39.8|57 (company slide)|98.4|||5.2|coronary death, MI, stroke, coronary revascularization
"""), sep="|")  # placebo (control) arm of each trial: Table 1 and the main result of each paper
POP["pct"] = np.where(POP.events.notna(), 100 * POP.events / POP.n, POP.pct_paper.str.split().str[0].astype(float))  # share of placebo patients with a primary event
POP["rate"] = POP.pct / POP.years  # rough events per 100 patients per year
PREVAIL = {"age": 65.0, "diabetes": 49.0, "prior_mi": 50.0, "ldl": float(VALUE["baseline_ldl_mgdl"])}  # company: Investor Day slide 95; investor presentation slide 25
display(POP[["trial", "drug", "who", "years", "age", "diabetes", "prior_mi", "ldl", "pct", "rate"]].round({"years": 1, "pct": 1, "rate": 1}))  # the table
print(f"PREVAIL (company slides): age {PREVAIL['age']:.0f}, diabetes {PREVAIL['diabetes']:.0f}%, earlier MI {PREVAIL['prior_mi']:.0f}%, LDL-C {PREVAIL['ldl']:.0f} mg/dL; blinded rate {100 * VALUE['lambda1_per_py']:.1f} per 100 patient-years in year 1, {100 * VALUE['lambda2_per_py'][0]:.1f}-{100 * VALUE['lambda2_per_py'][2]:.1f} after (both arms; step 01)")  # the PREVAIL row
pop = POP.set_index("trial")  # look-up by trial
if CHECK:  # stop if a typed number disagrees with the paper's own percentage
    for t in ("FOURIER", "ODYSSEY OUTCOMES", "CLEAR Outcomes", "REVEAL", "ACCELERATE"):  # trials whose paper prints the simple share
        assert abs(pop.pct[t] - float(pop.pct_paper[t])) < 0.06, (t, pop.pct[t])  # count / patients = printed percentage
    assert abs(pop.rate["FOURIER"] - 5.2) < 0.05 and abs(pop.rate["REVEAL"] - 2.9) < 0.05 and abs(pop.rate["ACCELERATE"] - 5.5) < 0.05, pop.rate.round(2).to_dict()  # quoted below
    assert PREVAIL["ldl"] == 103 and VALUE["prevail_diabetes_share"][0] <= PREVAIL["diabetes"] / 100 <= VALUE["prevail_diabetes_share"][1]  # 49% lies inside step 17's 40-50%

# %%
display(Image(filename="sources/src_invday_slide95_cvot_rates.png", width=620))  # PREVAIL against other trials (company)
display(Image(filename="sources/src_fourier_tab1.png", width=560))  # FOURIER Table 1
display(Image(filename="sources/src_odyssey_tab1.png", width=560))  # ODYSSEY OUTCOMES Table 1
display(Image(filename="sources/src_improveit_tab1.png", width=560))  # IMPROVE-IT Table 1
display(Image(filename="sources/src_clear_tab1.png", width=560))  # CLEAR Outcomes Table 1
display(Image(filename="sources/src_vesalius_tab1.png", width=560))  # VESALIUS-CV Table 1
display(Image(filename="sources/src_reveal_tab1.png", width=560))  # REVEAL Table 1
display(Image(filename="sources/src_accelerate_tab1.png", width=560))  # ACCELERATE Table 1
display(Image(filename="sources/src_broadway_baseline.png", width=560))  # BROADWAY Table 1 (lipid rows)

# %% [markdown]
# *Sources, in the order shown.* (1) NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 95: PREVAIL age 65, LDL-C
# 103 mg/dL, diabetes 49%, earlier MI 50%; BROADWAY earlier MI 57%. Company statement. (2) FOURIER. N Engl J Med
# 2017;376:1713-22, Table 1, page 1716. (3) ODYSSEY OUTCOMES. N Engl J Med 2018;379:2097-107, Table 1, page 2101; mean
# LDL-C 92 mg/dL in Results. (4) IMPROVE-IT. N Engl J Med 2015;372:2387-97, Table 1, page 2390. (5) CLEAR Outcomes. N
# Engl J Med 2023;388:1353-64, Table 1, page 1356. (6) VESALIUS-CV. N Engl J Med 2026;394:117-28, Table 1, page 121;
# median LDL-C 122 mg/dL in Results. (7) REVEAL. N Engl J Med 2017;377:1217-27, Table 1, page 1220; mean LDL-C 61 mg/dL
# in the abstract. (8) ACCELERATE. N Engl J Med 2017;376:1933-42, Table 1, page 1937. (9) BROADWAY. N Engl J Med
# 2025;393:51-62, Table 1, page 55; placebo MACE 5.2% in Results, page 59. All peer-reviewed except (1). Placebo
# event counts and follow-up are from each paper's abstract or Results (step 07 shows those screenshots). The
# tables are cropped; the rows used are visible.
#
# **What it shows.** The eight populations differ in much more than LDL-C. Three trials needed a recent acute coronary
# syndrome (IMPROVE-IT, ODYSSEY OUTCOMES, part of ACCELERATE). One excluded earlier MI or stroke (VESALIUS-CV). One
# took statin-intolerant patients, 30% of them without earlier disease (CLEAR Outcomes). Diabetes runs from 27% to 68%.
# Each trial also counts different events.
#
# **A correction to step 17.** Step 17 took PREVAIL's diabetes share (40-50%) from the user. The company's slide 95
# gives 49% and an earlier MI in 50%. Both are company statements.
#
# **What Section 1 showed.** The trials behind the LDL-C rule enrolled different kinds of patients and counted
# different events. PREVAIL's own baseline is known only from company slides.

# %% [markdown]
# ## Section 2. What set the placebo event rate, besides LDL-C
#
# **The question.** Do placebo event rates follow baseline LDL-C across these trials? If not, what do they follow?
#
# **Why it matters.** The event rate decides when PREVAIL reaches its 1,200 events, and the company has said the
# blinded rate after year 1 is lower than expected (step 01).
#
# **What we do.** We plot each trial's rough placebo rate against its baseline LDL-C. Then we use three trials that
# report two endpoints in the same patients, to see what the choice of endpoint alone does.
#
# **Toy example.** In FOURIER's placebo arm, 1,563 patients had a primary event (five kinds of event) and 1,013 had a
# "hard" event (CV death, MI or stroke). The wide endpoint counts 1,563 / 1,013 = 1.54 times as many patients.

# %%
WIDE = pd.DataFrame([("FOURIER", 1563, 1013, "adds unstable angina and coronary revascularization"), ("CLEAR Outcomes", 927, 663, "adds coronary revascularization"), ("VESALIUS-CV", 907, 443, "adds ischaemia-driven arterial revascularization")], columns=["trial", "wide", "hard", "what the wide endpoint adds"])  # placebo patients with an event, two endpoints of the same trial (abstracts)
WIDE["wide / hard"] = WIDE.wide / WIDE.hard  # how many times more patients the wide endpoint counts
display(WIDE.round(2))  # the endpoint table
corr = float(np.corrcoef(POP.ldl, POP.rate)[0, 1])  # correlation of baseline LDL-C and placebo rate across the eight trials
acs = POP.who.str.contains("acute coronary")  # trials that enrolled after a recent acute coronary syndrome
print(f"Correlation of baseline LDL-C with the placebo rate, eight trials: {corr:+.2f}")  # close to zero or negative
print(f"Mean rough rate: {POP.rate[acs].mean():.1f} per 100 patient-years in the {acs.sum()} trials with recent acute coronary syndromes, {POP.rate[~acs].mean():.1f} in the other {(~acs).sum()}")  # recent events against stable disease
print(f"Diabetes raises the control-arm rate {VALUE['diabetes_rate_ratio'][0]:.2f} to {VALUE['diabetes_rate_ratio'][1]:.2f} times (step 17)")  # from step 17
if CHECK:  # stop if a quoted number moves
    assert abs(WIDE["wide / hard"][0] - 1.54) < 0.005 and abs(WIDE["wide / hard"][1] - 1.40) < 0.005 and abs(WIDE["wide / hard"][2] - 2.05) < 0.005, WIDE["wide / hard"].round(3).tolist()  # quoted below
    assert abs(corr + 0.09) < 0.01, corr  # no positive relation
    assert abs(POP.rate[acs].mean() - 4.8) < 0.05 and abs(POP.rate[~acs].mean() - 4.1) < 0.05, (POP.rate[acs].mean(), POP.rate[~acs].mean())  # quoted below

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.9))  # one chart
for row in POP.itertuples():  # one marker per trial
    own = row.trial == "BROADWAY"  # obicetrapib's own trial
    recent = "acute coronary" in row.who  # enrolled after a recent acute coronary syndrome
    ax.plot(row.ldl, row.rate, "o", ms=7, color=TEAL if own else INK, mfc="white" if recent else (TEAL if own else INK), mew=1.4, zorder=3)  # open marker = recent acute coronary syndrome
    dx, dy, ha = {"FOURIER": (-2.5, 0.0, "right"), "ODYSSEY OUTCOMES": (-2.5, 0.0, "right"), "BROADWAY": (2.5, 0.12, "left"), "IMPROVE-IT": (2.5, -0.14, "left")}.get(row.trial, (2.5, 0.0, "left"))  # label offsets
    ax.text(row.ldl + dx, row.rate + dy, row.trial, fontsize=8, va="center", ha=ha, color=INK)  # direct label
ax.plot([PREVAIL["ldl"]] * 2, [100 * VALUE["lambda2_per_py"][0], 100 * VALUE["lambda1_per_py"]], color=GOLD, lw=5, solid_capstyle="butt", zorder=2)  # PREVAIL's blinded rate, both arms: after year 1 (low) to year 1
ax.text(PREVAIL["ldl"] + 2.5, 3.55, "PREVAIL, blinded,\nboth arms (step 01)", fontsize=8, va="center", color=INK)  # label
ax.plot([], [], "o", ms=7, color=INK, mfc="white", mew=1.4, label="Enrolled after a recent acute coronary syndrome")  # legend entry
ax.plot([], [], "o", ms=7, color=INK, label="Stable disease")  # legend entry
ax.legend(loc="lower left")  # which marker is which
ax.set_xlim(50, 160)  # x range
ax.set_ylim(2.0, 6.2)  # y range
ax.set_xlabel("Baseline LDL-C (mg/dL)")  # x axis
ax.set_ylabel("Placebo primary events\nper 100 patients per year (rough)")  # y axis
ax.set_title("Placebo event rates do not follow baseline LDL-C across trials")  # takeaway
fig.savefig(FIG_DIR / "fig01_rate_vs_ldl.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_rate_vs_ldl.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Rough placebo event rate (primary endpoint of each trial) against baseline LDL-C. Open markers: the
# trial enrolled patients after a recent acute coronary syndrome (ACCELERATE: 31% of patients). Teal: obicetrapib's own
# trial. Gold bar: PREVAIL's blinded rate for both arms together, from after year 1 (low case) to year 1. Each trial
# counts different events, so the heights are not like for like. Observed. Source: Section 1.
#
# **What it shows.**
#
# - **Rates do not rise with LDL-C across trials.** The two trials with the highest baseline LDL-C (CLEAR Outcomes,
#   VESALIUS-CV) have low rates, because many of their patients had no earlier event.
# - **A recent acute coronary syndrome goes with a higher rate.** The three trials that enrolled after one average
#   4.8 per 100 patients per year (4.0 to 5.5); the five others average 4.1 (2.9 to 5.2). The ranges overlap, because
#   the endpoints differ too.
# - **The endpoint matters as much as the patients.** In the same patients, a wide endpoint counted 1.40 times
#   (CLEAR Outcomes), 1.54 times (FOURIER) and 2.05 times (VESALIUS-CV) as many patients as the hard endpoint.
# - **Diabetes** raises the rate 1.2 to 1.65 times (step 17).
#
# **Not checked in this project.** The research report of 9 December 2026 lists further drivers of the rate from the
# TIMI Risk Score for Secondary Prevention (Bohula and others, Circulation 2016): heart failure, high blood pressure,
# age 75 or more, earlier stroke, earlier bypass surgery, leg-artery disease, kidney function and smoking. That paper
# is not in the project files, so its weights are not used here.
#
# **What this means for PREVAIL.** These factors move the date of the interim, not its result: the interim comes at a
# fixed number of events. They also explain why a company comparison of rates across trials (slide 95) is rough.
#
# **What Section 2 showed.** Across these trials the placebo rate follows the kind of patient (recent event or
# stable, with or without diabetes) and the events counted, not baseline LDL-C.

# %% [markdown]
# ## Section 3. What set the benefit per mmol/L (k), besides the LDL-C difference
#
# **The question.** The five add-on trials delivered between 0.51 and 1.01 of the statin benefit per mmol/L (step 07).
# Does anything about the trials or their patients explain who delivered more?
#
# **Why it matters.** k is the input that moves the forecast most (step 14). If a patient feature explains k, and
# PREVAIL has that feature, the forecast should use it.
#
# **What we do.** We put each trial's k beside four features: how the LDL-C difference was measured, the follow-up,
# baseline LDL-C and diabetes. Then we fit a weighted straight line of k on baseline LDL-C (a meta-regression) and
# read off k at PREVAIL's 103 mg/dL.
#
# **Already inside k.** Step 07 computes k against the statin rule year by year over each trial's own follow-up. So a
# short trial is not marked down for being short: the lag is already allowed for.
#
# **Toy example: a weighted slope.** Two trials: k = 0.6 at 90 mg/dL and k = 1.0 at 140 mg/dL. The line through them
# rises (1.0 − 0.6) / (140 − 90) = 0.008 per mg/dL, or 0.08 per 10 mg/dL. With five trials the line is fitted, and
# each trial counts in proportion to 1 / (its standard error)².

# %%
print(f"Toy: slope = (1.0 - 0.6) / (140 - 90) x 10 = {(1.0 - 0.6) / (140 - 90) * 10:.2f} per 10 mg/dL")  # the toy line
KTAB = pd.DataFrame([(t, v[0], v[1], v[2]) for t, v in VALUE["k_addon_trials"].items()], columns=["trial", "k", "k_low", "k_high"])  # k and its 95% interval (step 07)
KTAB["se"] = (KTAB.k_high - KTAB.k_low) / (2 * 1.96)  # standard error of each k
KTAB["LDL-C difference measured"] = KTAB.trial.map({"IMPROVE-IT": "time-weighted average", "FOURIER": "at 48 weeks", "ODYSSEY OUTCOMES": "average over the trial", "CLEAR Outcomes": "time-averaged", "VESALIUS-CV": "at 48 weeks"})  # as in step 07
KTAB = KTAB.merge(POP[["trial", "years", "ldl", "diabetes", "who"]], on="trial")  # add the population features of Section 1
display(KTAB[["trial", "k", "k_low", "k_high", "LDL-C difference measured", "years", "ldl", "diabetes", "who"]].round(2))  # the table
w = 1 / KTAB.se ** 2  # weight of each trial: its precision
x = KTAB.ldl - PREVAIL["ldl"]  # baseline LDL-C, counted from PREVAIL's 103 mg/dL
x_bar, k_bar = np.sum(w * x) / np.sum(w), np.sum(w * KTAB.k) / np.sum(w)  # weighted means
sxx = np.sum(w * (x - x_bar) ** 2)  # weighted spread of baseline LDL-C
slope = np.sum(w * (x - x_bar) * (KTAB.k - k_bar)) / sxx  # weighted slope: change in k per mg/dL
slope_se = 1 / np.sqrt(sxx)  # its standard error
k_at_prevail = k_bar - slope * x_bar  # the line's value at 103 mg/dL (x = 0)
k_at_prevail_se = np.sqrt(1 / np.sum(w) + x_bar ** 2 / sxx)  # its standard error
SLOPE10 = (10 * slope, 10 * (slope - 1.96 * slope_se), 10 * (slope + 1.96 * slope_se))  # slope per 10 mg/dL with its 95% interval
K_AT = (k_at_prevail, k_at_prevail - 1.96 * k_at_prevail_se, k_at_prevail + 1.96 * k_at_prevail_se)  # k at PREVAIL's baseline with its 95% interval
print(f"Weighted line: k changes by {SLOPE10[0]:+.3f} per 10 mg/dL of baseline LDL-C (95% interval {SLOPE10[1]:+.3f} to {SLOPE10[2]:+.3f})")  # the slope
print(f"k at PREVAIL's {PREVAIL['ldl']:.0f} mg/dL: {K_AT[0]:.2f} (95% interval {K_AT[1]:.2f} to {K_AT[2]:.2f}); pooled k without the line: {k_bar:.2f}")  # the prediction
if CHECK:  # stop if a quoted number moves
    assert abs(SLOPE10[0] + 0.003) < 0.001 and abs(SLOPE10[1] + 0.094) < 0.002 and abs(SLOPE10[2] - 0.087) < 0.002, SLOPE10  # quoted below
    assert abs(K_AT[0] - 0.59) < 0.005 and abs(K_AT[1] - 0.45) < 0.005 and abs(K_AT[2] - 0.74) < 0.005 and abs(k_bar - 0.59) < 0.005, K_AT  # quoted below

# %% [markdown]
# *Sources.* k: step 07 (each trial's hazard ratio and LDL-C difference; screenshots there). Population features:
# Section 1.
#
# **What it shows.** Nothing in the table lines up with k.
#
# - **Baseline LDL-C.** The line is flat: k changes by −0.003 per 10 mg/dL (95% interval −0.09 to +0.09). At PREVAIL's
#   103 mg/dL it reads k = 0.59 (0.45 to 0.74), the same as the plain average. The interval of the slope is wide. Five
#   trials cannot rule out a rise of 0.09 per 10 mg/dL, or a fall of the same size.
# - **How the LDL-C difference was measured.** A difference taken at week 48 is larger than the average over the
#   trial, so it makes k look smaller. The two trials measured at week 48 do have the lowest and third-lowest k (0.51,
#   0.61). But two of the three trials with an averaged difference are no higher (0.58, 0.70). The pattern is in the
#   expected direction and small against the intervals.
# - **CLEAR Outcomes**, the one trial at k = 1, differs from the others in several ways at once: no statin, 30% of
#   patients without earlier disease, the highest LDL-C. Its k cannot be tied to one feature, and its interval (0.30
#   to 1.70) includes 0.59.
# - **Follow-up and diabetes** show no order either: the longest trials have k of 0.70 and 0.51.
#
# **Not checked in this project.** The research report of 9 December 2026 cites three pooled analyses that found the
# same relative benefit per mmol/L at every baseline LDL-C level (CTT, Lancet 2010; Sabatine and others, JAMA
# Cardiology 2018; Wang and others, Lancet Diabetes & Endocrinology 2020) and one that found a larger benefit on deaths
# at a baseline of 100 mg/dL or more (Navarese and others, JAMA 2018). Of these only CTT 2010 is in the project
# files. Step 17 used it for diabetes: no difference in benefit per mmol/L.
#
# **What Section 3 showed.** No trial or patient feature explains which add-on trial delivered more per mmol/L. Read
# at PREVAIL's baseline LDL-C, the five trials still give k = 0.59.

# %% [markdown]
# ## Section 4. Which population is closest to PREVAIL
#
# **The question.** Which of the eight trials enrolled patients most like PREVAIL's, in a trial most like PREVAIL?
#
# **Why it matters.** If one trial were a close match, its k and its event rate would be the natural guide.
#
# **What we do.** Two measures. (1) A standardized distance on the three numbers known for every trial and for PREVAIL:
# age, baseline LDL-C and the share with diabetes. (2) A count of six yes-or-no design features shared with PREVAIL:
# stable disease (no recent acute coronary syndrome needed); most patients on a statin; most patients with established
# cardiovascular disease; coronary revascularization counted in the primary endpoint; median follow-up of 2.5 years or
# more; a CETP inhibitor.
#
# **Toy example: a standardized distance.** FOURIER's patients were 62.5 years old and PREVAIL's are 65. The eight
# trials' ages have a spread (SD) of about 2.7 years. The distance on age is |62.5 − 65| / 2.7 = 0.94.

# %%
FEATURES = pd.read_csv(io.StringIO("""trial|stable|statin|established|revasc|long|cetp
IMPROVE-IT|0|1|1|1|1|0
FOURIER|1|1|1|1|0|0
ODYSSEY OUTCOMES|0|1|1|0|1|0
CLEAR Outcomes|1|0|0|1|1|0
VESALIUS-CV|1|1|0|1|1|0
REVEAL|1|1|1|1|1|1
ACCELERATE|0|1|1|1|0|1
BROADWAY|1|1|1|1|0|1
"""), sep="|")  # 1 = shared with PREVAIL; from Section 1 (who, endpoint, years) and the drug class
nums = ["age", "ldl", "diabetes"]  # the three numbers known for every trial and for PREVAIL
spread = POP[nums].std()  # spread (SD) of each across the eight trials
gaps = (POP[nums] - pd.Series(PREVAIL)[nums]).abs() / spread  # standardized gap to PREVAIL, feature by feature
print(f"Toy: |62.5 - 65| / {spread['age']:.1f} = {abs(62.5 - 65) / spread['age']:.2f}")  # the toy line
CLOSE = pd.DataFrame({"trial": POP.trial, "age gap": gaps.age, "LDL-C gap": gaps.ldl, "diabetes gap": gaps.diabetes, "distance": gaps.mean(axis=1)})  # mean of the three gaps
CLOSE = CLOSE.merge(FEATURES.assign(shared=FEATURES.iloc[:, 1:].sum(axis=1))[["trial", "shared"]], on="trial")  # design features shared with PREVAIL, of six
CLOSE["k"] = CLOSE.trial.map({**{t: v[0] for t, v in VALUE["k_addon_trials"].items()}, "REVEAL": VALUE["k_reveal_nonhdl"], "BROADWAY": VALUE["k_broadway_implied"][0]})  # k where step 07 has one
CLOSE = CLOSE.sort_values("distance").reset_index(drop=True)  # closest in numbers first
display(CLOSE.round(2))  # the closeness table
close = CLOSE.set_index("trial")  # look-up by trial
if CHECK:  # stop if a quoted fact moves
    assert CLOSE.trial[0] == "BROADWAY" and CLOSE.trial.iloc[-1] == "ODYSSEY OUTCOMES", CLOSE.trial.tolist()  # closest and furthest in numbers
    assert close.shared["REVEAL"] == 6 and close.shared["BROADWAY"] == 5 and close.shared["FOURIER"] == 4, close.shared.to_dict()  # quoted below
    assert np.allclose(close.distance[["BROADWAY", "VESALIUS-CV", "CLEAR Outcomes", "FOURIER", "REVEAL"]], [0.32, 0.60, 0.63, 0.76, 1.12], atol=0.006), close.distance.round(3).to_dict()  # quoted below
    assert abs(spread["age"] - 2.7) < 0.05 and abs(gaps.age[POP.trial == "FOURIER"].iloc[0] - 0.94) < 0.006  # the toy line

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))  # one chart
order = CLOSE.iloc[::-1]  # closest at the top
ax.barh(order.trial, order.distance, color=[TEAL if t == "BROADWAY" else INK for t in order.trial], height=0.55)  # distance bars
for row in order.itertuples():  # one label per bar
    ax.text(row.distance + 0.03, row.trial, f"{row.distance:.2f}; shares {row.shared} of 6 design features", fontsize=8, va="center", color=INK)  # distance and shared features
ax.set_xlim(0, 2.6)  # room for the labels
ax.set_xlabel("Standardized distance from PREVAIL on age, baseline LDL-C and diabetes (0 = the same)")  # x axis
ax.set_title("BROADWAY is closest to PREVAIL; no large outcome trial is close on every count")  # takeaway
fig.savefig(FIG_DIR / "fig02_closeness.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_closeness.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** Distance of each trial population from PREVAIL's: the mean of three standardized gaps (age, baseline
# LDL-C, share with diabetes). Labels: the distance, and how many of six design features the trial shares with PREVAIL.
# Teal: obicetrapib's own trial. Observed baseline values; the distance is a modelling choice. Source: Section 1.
#
# **What it shows.**
#
# - **BROADWAY is the closest population** (distance 0.32) and shares five of six design features. It lacks only
#   length: one year and 114 events.
# - **No large outcome trial is close on every count.** VESALIUS-CV and CLEAR Outcomes are next in numbers (0.60,
#   0.63), but they enrolled a different kind of patient: no earlier MI or stroke in one, statin-intolerant patients
#   in the other.
# - **FOURIER** is the closest large trial of stable patients with earlier events on statins (0.76; four features).
#   Its patients were younger with less diabetes, and it ran 2.2 years.
# - **REVEAL** shares all six design features, including the drug class, but its patients started at an LDL-C of 61
#   mg/dL (distance 1.12).
# - **The k of these candidates:** FOURIER 0.61, REVEAL 0.66, VESALIUS-CV 0.51, CLEAR Outcomes 1.01, and BROADWAY 3.8
#   with an interval from −2.3 to 9.8 (step 07). Choosing the closest population does not settle k. BROADWAY points
#   above 1 and is far too small to fix it; the closest large trials point to 0.5-0.7, except CLEAR Outcomes.
#
# **What Section 4 showed.** BROADWAY is the most comparable population and is too small to fix k. No large trial
# matches PREVAIL in both patients and design; the nearest ones, FOURIER and REVEAL, delivered k of 0.61 and 0.66.

# %% [markdown]
# ## Section 5. Ways to allow for other baseline differences
#
# **The question.** Can the forecast allow for baseline differences other than LDL-C, and does it?
#
# **The rule that sorts the methods.** A prognostic factor needs an adjustment only when one forecasts the event
# rate or the calendar. An effect modifier needs one when one carries a hazard ratio to a new population.
#
# | Method | What it adjusts | What it needs | Used in this forecast? |
# |---|---|---|---|
# | Fixed event counts | Nothing: it makes the event rate irrelevant to the result | The planned counts | Yes. The stop chance uses 1,200 and 1,530 events, whatever the rate (step 01) |
# | Re-weighting subgroup results to PREVAIL's mix | The hazard ratio, for one effect modifier at a time | Hazard ratios by subgroup in other trials; PREVAIL's share | Yes, for diabetes (step 17): worth 0 to about 9 points of stop chance |
# | Meta-regression across trials | The hazard ratio or k, as a line against a trial feature | k and the feature for each trial | Tried in Section 3 for baseline LDL-C: too few trials to settle it |
# | Matching the closest population | The hazard ratio or k, by choosing whose result to borrow | Baseline tables | Section 4: no close large trial |
# | A risk score (for example the TIMI score for secondary prevention) | The event rate only | The score's items for PREVAIL's patients | No: PREVAIL's values are not public, and the rate does not enter the result |
# | Matching-adjusted comparison with patient-level data | The hazard ratio, for several effect modifiers at once | Patient-level data of one trial | No: needs the sponsor's data |
#
# *Source for the last two rows.* The research report of 9 December 2026 (Bohula and others, Circulation 2016;
# Phillippo and others, NICE Decision Support Unit Technical Support Document 18, 2016). Neither is in the project
# files; they are named as methods, and no number is taken from them.
#
# **Toy example: re-weighting.** Suppose a drug's hazard ratio is 0.90 times as large with diabetes as without, and a
# trial moves from 35% to 49% of patients with diabetes. On the log scale the trial's hazard ratio is multiplied by
# 0.90 raised to the power (0.49 − 0.35): 0.90^0.14 = 0.985. A hazard ratio of 0.800 becomes 0.788.

# %%
print(f"Toy: 0.90 ** (0.49 - 0.35) = {0.90 ** 0.14:.3f}; 0.800 x {0.90 ** 0.14:.3f} = {0.800 * 0.90 ** 0.14:.3f}")  # the toy line
if CHECK:  # stop if the toy line moves
    assert abs(0.90 ** 0.14 - 0.985) < 0.0005 and abs(0.800 * 0.90 ** 0.14 - 0.788) < 0.0005  # quoted above

# %% [markdown]
# **What it shows.** The forecast already neutralizes the largest class of baseline differences, the prognostic ones,
# by using fixed event counts. For effect modifiers it has one worked adjustment (diabetes, step 17), whose evidence is
# weak. For k, the input that matters most, neither a line across trials nor the closest population gives a reason to
# move from the five-trial average toward 1.0.
#
# **What Section 5 showed.** Baseline differences that change the event rate do not change the stop chance. Those that
# could change the hazard ratio can be allowed for by re-weighting, and the evidence for any such effect is thin.

# %% [markdown]
# ### Check yourself
#
# 1. PREVAIL has more patients with diabetes than BROADWAY. Does that alone change the chance of a stop?
# 2. Why can a trial with a higher baseline LDL-C have a lower placebo event rate?
# 3. Why is REVEAL not simply "the most comparable trial", although it shares all six design features?
#
# <details>
# <summary>Answers</summary>
#
# 1. No. Diabetes raises the event rate, so the events come sooner. The interim is at a fixed count of events. The
#    chance changes only if the hazard ratio differs with diabetes (step 17).
# 2. Because other things set the rate: whether the patients had an earlier event, how recent it was, and which events
#    the endpoint counts. CLEAR Outcomes and VESALIUS-CV had high LDL-C and many patients without an earlier event.
# 3. Its patients started at an LDL-C of 61 mg/dL against PREVAIL's 103, its endpoint leaves out stroke, and its drug
#    lowered LDL-C far less in absolute terms. It is close in design and far in lipids.
#
# </details>

# %% [markdown]
# ### Try one change
#
# **Predict first:** if the distance of Section 4 left out diabetes and used only age and baseline LDL-C, would
# FOURIER move closer to PREVAIL or further away?

# %%
two = gaps[["age", "ldl"]].mean(axis=1)  # distance on age and baseline LDL-C only
TRY = pd.DataFrame({"trial": POP.trial, "three features": gaps.mean(axis=1), "age and LDL-C only": two}).sort_values("age and LDL-C only").reset_index(drop=True)  # both distances
display(TRY.round(2))  # compare
try_ = TRY.set_index("trial")  # look-up by trial
print(f"FOURIER: {try_['three features']['FOURIER']:.2f} with three features, {try_['age and LDL-C only']['FOURIER']:.2f} with two")  # the answer
if CHECK:  # stop if the answer below stops being true
    assert try_["age and LDL-C only"]["FOURIER"] < try_["three features"]["FOURIER"] and TRY.trial[0] == "BROADWAY"  # FOURIER moves closer; BROADWAY stays first

# %% [markdown]
# **Answer.** Closer: FOURIER's largest gap is its lower share with diabetes. BROADWAY stays the closest either way.
# The ranking depends on which features one counts, which is why Section 4 gives the gaps one by one.

# %% [markdown]
# ## Save to the ledger

# %%
rows = pd.DataFrame([
    ("prevail_baseline_company", {"age": PREVAIL["age"], "ldl_mgdl": PREVAIL["ldl"], "diabetes_pct": PREVAIL["diabetes"], "prior_mi_pct": PREVAIL["prior_mi"]}, "PREVAIL baseline values", "company statement", "Investor Day 5 Aug 2026, slide 95; investor presentation 4 Nov 2026, slide 25", "same"),
    ("placebo_rate_per_100py", {t: round(float(r), 2) for t, r in zip(POP.trial, POP.rate)}, "rough placebo primary-endpoint rate per 100 patients per year", "modelled from observed values", "trial papers (Step 18 table)", "same"),
    ("endpoint_width_ratio", {t: round(float(r), 3) for t, r in zip(WIDE.trial, WIDE["wide / hard"])}, "placebo patients with a wide-endpoint event / with a hard event", "observed", "FOURIER, CLEAR Outcomes, VESALIUS-CV abstracts", "same"),
    ("k_slope_per_10_mgdl_baseline_ldl", [round(float(v), 4) for v in SLOPE10], "change in k per 10 mg/dL of baseline LDL-C and 95% interval (five trials)", "modelled (exploratory)", "Step 18; k from Step 07", "not used"),
    ("k_at_prevail_baseline_ldl", [round(float(v), 3) for v in K_AT], "k read from the five-trial line at 103 mg/dL and 95% interval", "modelled (exploratory)", "Step 18", "not used"),
    ("population_distance", {t: round(float(d), 3) for t, d in zip(CLOSE.trial, CLOSE.distance)}, "standardized distance from PREVAIL on age, LDL-C and diabetes", "modelled from observed values", "Step 18", "same"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # this step's ledger rows
rows.insert(0, "step", THIS_STEP)  # which step wrote them
rows["value"] = rows["value"].map(json.dumps)  # values as text
rows["alternative"] = rows["alternative"].map(json.dumps)  # alternatives as text
POP.drop(columns=["pct_paper"]).round(2).to_csv("outputs/table_trial_populations.csv", index=False)  # the population table, for the reader
ledger_file = Path("outputs/inputs_ledger.csv")  # the ledger file
old = pd.read_csv(ledger_file, dtype=str)  # the ledger so far
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's old rows
ledger.to_csv(ledger_file, index=False)  # write the ledger back
display(rows)  # show the new rows

# %% [markdown]
# **What Step 18 showed.** (1) Placebo event rates in these trials followed the kind of patient and the events
# counted, not baseline LDL-C. These things move PREVAIL's calendar, not its result. (2) Nothing measured across the
# five add-on trials explains their k; the line against baseline LDL-C is flat with a wide interval. (3) BROADWAY is
# the closest population; among the large trials FOURIER and REVEAL are closest, each in a different way. (4) The
# forecast allows for differences in event rate by using fixed event counts, and for diabetes by re-weighting (step
# 17). No adjustment found here supports moving k toward 1.0. The forecast stays as frozen.
