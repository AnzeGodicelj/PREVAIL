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
# # PREVAIL: an independent forecast of the interim and full analyses
#
# **Main report, version v02.** Frozen on 8 December 2026 (replaces v01 of the same day). No PREVAIL outcome data are
# public on this date.
#
# PREVAIL (ClinicalTrials.gov NCT05202509) tests obicetrapib 10 mg once a day against placebo in 9,541 adults with
# atherosclerotic cardiovascular disease. This report forecasts two events:
#
# - the independent data monitoring committee (DSMB) review of the interim analysis, expected in 1Q 2027;
# - the full analysis, expected at the end of 2027 if the trial continues.
#
# **What changed in version 02.** Five changes to v01; the forecast numbers changed.
#
# 1. **MACE-3 against MACE-4 now comes from six outcome trials** (new Section 5.6). In FOURIER, VESALIUS-CV, CLEAR
#    Outcomes, IMPROVE-IT, REVEAL and ACCELERATE, the 3-point hazard ratio was 0 to 0.06 below the 4-point one. v01
#    built MACE-3 from CTT event types instead, which made it slightly weaker than MACE-4, against this evidence.
# 2. **The CTT benefit per mmol/L now has its own value for each follow-up year** (Section 5.2), from the CTT 2010 web
#    appendix. v01 took years 0-1 and 1-2 from a company slide and used the year 1-2 value for all later years. The
#    delivery factor k is recalibrated on the same table: 0.59 instead of 0.64.
# 3. **The lipid worth is centred on the apoB reading** (Section 5.1). Ference et al. (JAMA 2017) found that CETP
#    variants on a statin-like background lowered risk in proportion to apoB, not LDL-C. The worth is now 0.78 ± 0.15
#    (cut at 1.0) instead of evenly 0.71 to 1.00 (mean 0.86).
# 4. **The company's "35-40% LDL-C lowering" is an upper scenario** in Section 11 (investor presentation 4 Nov 2026,
#    slide 3).
# 5. **The two cases of 3 December 2026 are named scenarios** in the appendix (Section A10), with a step-by-step bridge
#    from this forecast to each. They are not inputs to the main forecast.
#
# The stop chance went from 10.5% (v01) to 11.9%; the chance of a MACE-4 win by the full analysis fell from 42.6% to
# 39.3%. Changes 1, 2 and 3 in turn give 13.6% / 42.6%, 14.8% / 45.2% and 11.9% / 39.3% (Section 12). Version v01
# stays on record (appendix, Section A1).
#
# **New conditional result.** PREVAIL's DSMB also has futility criteria (10-Q), but they are not public. If they work
# like dal-OUTCOMES' rule, a futility stop at the interim (37.7%) is about three times as likely as an efficacy stop,
# and a "continue" raises the chance of a final win to 53.5% (Section 10; appendix A7b). This is not part of the main
# forecast.
#
# The analysis remains independent: every input comes from a primary source (a peer-reviewed paper, a company document
# or the trial registry) or is marked "modelling choice".
#
# **How to read this report.** Each section starts with one question. A toy example with small round numbers comes
# before each real calculation. Each number states its unit, what it counts and its range. Each number is also marked
# *observed* (measured in a trial), *modelled* (an output of this model) or *assumed* (a modelling choice).

# %% [markdown]
# ## Section 0. Settings and tools
#
# **The question.** Which settings control every number in this report?
#
# **Why it matters.** A reader must be able to change one assumption and re-run the report. All settings are here,
# each with its source. The code below also defines the small tools that draw charts and show source screenshots.
#
# **What we do.** We set the random seeds, the number of simulated worlds and the colours. We load the font.
# We define three tools: `show_plot` saves and shows a chart and prints its caption; `show_source` shows a
# screenshot of a source page; `check` stops the run if a number quoted in the text moves.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # read small text tables typed into this notebook
import json  # save results for the appendix and the preview
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # Normal and Poisson distributions
from scipy.optimize import brentq  # find the value where a function crosses zero
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the font that ships with the report
from IPython.display import display, Markdown, Image  # show tables, captions and screenshots

VERSION = "v02"  # version of this delivery
AS_OF = "2026-12-08"  # freeze date; no PREVAIL outcome data are public on this date
SEED = 20261208  # seed for the model's random numbers (modelling choice)
TOY_SEED = 7  # separate seed for toy examples, so toys never move the model's numbers (modelling choice)
N_WORLDS = 200_000  # number of simulated possible worlds; Monte Carlo error on a probability is below 0.25 points
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values

PLUM = "#442142"  # Velvet Plum: placebo, in every chart
TEAL = "#3F8373"  # Verdigris Teal: obicetrapib, in every chart
GOLD = "#B4A87D"  # Stone Gold: both arms pooled, MACE-4, or a third series
TEXT = "#000000"  # text colour
NOTE = "#585858"  # notes colour
BACK = "#8F8F8F"  # background data colour
GRID = "#DDDEDF"  # gridline colour

FIG_DIR = Path("figures_main")  # folder for this notebook's charts
OUT_DIR = Path("outputs")  # folder for saved results
SRC_DIR = Path("sources")  # folder with the source screenshots
FIG_DIR.mkdir(exist_ok=True)  # make the chart folder if it is missing
OUT_DIR.mkdir(exist_ok=True)  # make the results folder if it is missing

import logging  # control warning messages
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # hide font-fallback notes
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it with matplotlib
installed = {f.name for f in font_manager.fontManager.ttflist}  # font families on this computer
FONTS = [f for f in ["Roboto Condensed", "Arial", "DejaVu Sans"] if f in installed]  # Roboto Condensed, then Arial as the fallback
plt.rcParams.update({  # one style for all charts
    "font.family": FONTS,  # Roboto Condensed first
    "font.size": 9,  # base text size in points
    "figure.figsize": (6.5, 3.7),  # chart size in inches, as the brief asks
    "figure.dpi": 110,  # screen resolution for the notebook view
    "axes.edgecolor": TEXT,  # axis line colour
    "axes.labelcolor": TEXT,  # axis label colour
    "axes.spines.top": False,  # no top frame
    "axes.spines.right": False,  # no right frame
    "axes.grid": True,  # light gridlines
    "grid.color": GRID,  # gridline colour
    "grid.linewidth": 0.6,  # thin gridlines
    "xtick.color": TEXT,  # tick label colour
    "ytick.color": TEXT,  # tick label colour
    "legend.frameon": False,  # no box around legends
})

FIG_NO = 0  # running figure number
pd.set_option("display.max_colwidth", None)  # show full text in table cells
pd.set_option("display.width", 200)  # wide plain-text tables


def show_plot(name, legend, source):
    """Save the current chart as PNG (300 dpi) and PDF, show it, and print its numbered caption and source."""
    global FIG_NO  # the figure counter lives outside this function
    FIG_NO += 1  # next figure number
    fig = plt.gcf()  # the chart that the cell just drew
    stem = FIG_DIR / f"fig{FIG_NO:02d}_{name}"  # file name without extension, named by figure number
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")  # PNG at 300 dpi
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")  # PDF copy
    plt.show()  # show the chart in the notebook
    plt.close(fig)  # free the memory
    display(Markdown(f"**Figure {FIG_NO}.** {legend}\n\nSource: {source}"))  # caption as copyable text


def show_source(file, caption):
    """Show a cropped screenshot of a source page with a caption that names the document and page."""
    from PIL import Image as PILImage  # read the screenshot size
    px = PILImage.open(SRC_DIR / file).width  # width in pixels (crops are rendered at 216 or 144 pixels per inch)
    display(Image(filename=str(SRC_DIR / file), width=min(620, int(px * 0.45))))  # about the printed size, at most the page width
    display(Markdown(f"*Source.* {caption}"))  # the caption under it


def check(name, value, quoted, tol):
    """Stop the run if `value` differs from the number quoted in the text by more than `tol`."""
    if CHECK_MODE == "record":  # recording mode: only print
        print(f"CHECK {name}: computed {value:.4f}, quoted {quoted}")  # show both numbers
        return  # do not stop
    assert abs(value - quoted) <= tol, f"{name}: computed {value:.4f} but the text quotes {quoted}"  # stop if moved


toy_rng = np.random.default_rng(TOY_SEED)  # random stream for toy examples only
print(f"Version {VERSION}, frozen {AS_OF}, {N_WORLDS:,} worlds, seed {SEED}")  # confirm the settings

# %% [markdown]
# ## Section 1. The trial and the question
#
# **The question.** What is PREVAIL, and what exactly do we forecast?
#
# **Why it matters.** The forecast must use the trial's current design. The design changed in 2026, and the registry
# record is out of date. A wrong endpoint or a wrong stopping rule would make every later number wrong.
#
# **What we do.** We list each design fact with its value, its source and its status. Status is one of:
# peer-reviewed, conference, company statement, registry entry, read off a chart, or modelling choice.
#
# Some terms first, in plain words:
#
# - **CETP inhibitor:** a drug that blocks the protein that moves cholesterol between HDL and LDL particles.
#   Obicetrapib is one. It lowers LDL cholesterol (LDL-C) and raises HDL cholesterol.
# - **MACE-4 (4-point MACE), the primary endpoint:** the first of coronary heart disease (CHD) death, non-fatal heart
#   attack (myocardial infarction, MI), fatal or non-fatal ischaemic stroke, or any coronary revascularization
#   (a stent or a bypass operation).
# - **MACE-3 (3-point MACE), the key secondary endpoint:** the first of CHD death, non-fatal MI or ischaemic stroke.
#   Every MACE-3 event is also a MACE-4 event.
# - **Event:** a patient's first MACE. Later events in the same patient do not count.
#
# **Toy example: an outcomes trial in 10 patients.** Put 5 patients on a drug and 5 on placebo. Follow them for
# 2 years. Two placebo patients and one drug patient have a heart attack. The trial counts 3 events. The question
# is whether "2 against 1" is a real drug effect or luck. With 3 events, luck explains it easily. PREVAIL needs
# about a thousand events for the same question. The code prints this toy.

# %%
toy_events_placebo = 2  # toy: heart attacks among 5 placebo patients
toy_events_drug = 1  # toy: heart attacks among 5 drug patients
toy_total = toy_events_placebo + toy_events_drug  # toy: all events
toy_share_drug = toy_events_drug / toy_total  # toy: share of events on the drug arm
toy_p_luck = stats.binom.cdf(toy_events_drug, toy_total, 0.5)  # chance of 1 or fewer drug events of 3 if the drug does nothing
print(f"Toy trial: {toy_total} events, {toy_events_drug} on the drug ({toy_share_drug:.0%}).")  # print the toy count
print(f"Chance of a split this good or better by luck alone: {toy_p_luck:.0%}")  # print the luck chance

# %% [markdown]
# **How the numbers here are made.** The facts below are typed in from the sources. Nothing is computed except
# the unit conversions. The registry record (status "UNKNOWN", completion date "2026-11", old endpoint text)
# is older than the company's 2026 statements, so the company statements take priority where they differ.

# %%
FACTS = pd.read_csv(io.StringIO("""fact|value|unit|status|source
Patients randomized (1:1)|9541|patients|company statement|NewAmsterdam investor presentation 4 Nov 2026, slide 25; registry enrolment 9541
Enrolment start|March 2022|month|company statement|Press release 7 May 2026 ('commenced ... in March 2022'); registry start date 7 Feb 2022
Enrolment complete|April 2024|month|company statement|Press release 7 May 2026 ('completed enrollment ... in April 2024')
Baseline LDL-C (blinded mean)|103|mg/dL|company statement|Investor presentation 4 Nov 2026, slide 25
Baseline apoB / non-HDL-C (blinded mean)|97 / 133|mg/dL|company statement|Investor presentation 4 Nov 2026, slide 25
Baseline Lp(a) (blinded median)|38|nmol/L|company statement|Investor presentation 4 Nov 2026, slide 25
Primary endpoint|MACE-4 with all coronary revascularization|definition|company statement|Investor Day 5 Aug 2026, slide 87 (change from urgent to total revascularization)
Key secondary endpoint|MACE-3: CHD death, non-fatal MI, fatal and non-fatal ischaemic stroke|definition|company statement|Investor Day 5 Aug 2026, slide 87
Original event target|about 950 (about 1,000 for a 20% reduction)|MACE events|company statement|Investor Day 5 Aug 2026, slide 88; Goldman Sachs conference transcript 9 Jun 2026 (00:03:44)
Aim of the extension to end 2027|power for a 15% MACE-4 reduction|-|company statement|Investor Day 5 Aug 2026, slide 88
Interim trigger|reached in 4Q 2026 (expected)|quarter|company statement|Press release 4 Nov 2026; transcript 30 Nov 2026 ('hit that trigger ... this quarter')
Interim stopping rule (MACE-4)|p < 0.01|p-value (sidedness not stated)|company statement|Transcript 30 Nov 2026 ('a p-value less than 0.01')
Interim stopping rule (MACE-3)|must also be significant; threshold not public but lower than MACE-4's ('not as much as the four point')|-|company statement|Goldman Sachs conference transcript 9 Jun 2026 (00:15:08-00:15:55)
Who decides|DSMB, on pre-specified p-value rules for efficacy or futility, with discretion not to stop|-|company statement|PREVAIL update call 7 May 2026 (00:34:57); 10-Q for Q3 2026, page 17
Interim events|more than 950; exact count not disclosed ('We have not said the numbers')|MACE-4 events|company statement|Investor Day slide 88 ('>950'); transcript 30 Nov 2026; the figure 1,200 was the moderator's arithmetic
Extra events from interim to final|25-30%|percent|company statement|Transcript 30 Nov 2026
Median follow-up at interim|almost 3.5 (minimum about 2.5)|years|company statement|Transcript 30 Nov 2026; Investor Day slide 88
Median follow-up at end 2027|about 4.5 (minimum about 3.5)|years|company statement|Investor Day 5 Aug 2026, slide 88
Completion if not stopped|end of 2027|date|company statement|Press releases 7 May and 4 Nov 2026
If the trial continues|only the continuation is disclosed ('we won't know anything other than that')|-|company statement|PREVAIL update call 7 May 2026 (00:26:46); fireside chat after AHA 2026 (undated)
Registry primary outcome|'MACE ... 30 months after last participant randomized'|-|registry entry|ClinicalTrials.gov NCT05202509, status UNKNOWN, completion '2026-11' (out of date)
"""), sep="|")  # one row per design fact
display(FACTS)  # show the table

# %% [markdown]
# The table shows the design facts that every later section uses. All are company statements made in 2026 or
# registry entries; the quotes come from the call transcripts and the Q3 2026 10-Q. One conflict: the 10-Q (page 17)
# still lists cardiovascular death and total stroke in the MACE endpoint, while the Investor Day (slide 87) sets out the
# 2026 change to CHD death and ischaemic stroke in detail. We follow the Investor Day.

# %%
show_source("src_deck_prevail_baseline.png",
            "NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 25 (BROADWAY against PREVAIL "
            "design and blinded baseline lipids). Company statement.")  # baseline and design screenshot
show_source("src_invday_slide87_endpoints.png",
            "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 87 (change of the MACE-3 and MACE-4 definitions). "
            "Company statement.")  # endpoint screenshot
show_source("src_invday_slide88_events.png",
            "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 88 (event numbers, follow-up and the extension to "
            "end 2027). Company statement.")  # events screenshot

# %% [markdown]
# **What it shows.** PREVAIL is an event-driven, 1:1 trial in 9,541 patients (company statement). The primary
# endpoint is MACE-4 with all coronary revascularizations. The interim analysis needs MACE-4 at p < 0.01 and a
# significant MACE-3. The exact event count at the interim is not public; the company says more than 950. The extra
# events by the final are 25-30%. The company extended the trial to end 2027 so that it has power for a 15% MACE-4
# reduction.
#
# **What Section 1 showed.** PREVAIL compares obicetrapib with placebo in 9,541 patients. The primary endpoint is
# MACE-4, which counts all coronary revascularizations since 2026. A stop at the interim needs MACE-4 at p < 0.01
# and a significant MACE-3. The event count and the MACE-3 threshold are not public, so the model must estimate them.

# %% [markdown]
# ## Section 2. The event-driven design: how many events, and when
#
# **The question.** How many MACE-4 and MACE-3 events will the interim and the full analysis include?
#
# **Why it matters.** In an event-driven trial, the number of events, not the number of patients, sets the power and
# the timing. **Power** is the chance that a trial detects an effect of a given size. The predefined event numbers are
# not public, so we estimate them from the public event rates. Every later chance depends on these counts.
#
# **What we do.** We follow each monthly group of enrolled patients from its enrolment date. Each patient has a
# yearly chance of a first MACE-4 event. The **event rate** is the number of first events per 100 patient-years
# (one patient-year is one patient followed for one year). We use the blinded year-1 rate that the company showed,
# and a lower rate after year 1, because the company said the year 1-to-year 2 rate was "lower than expected".
# Some patients die of other causes or leave the trial; we remove them at 2% a year. We add up the expected events
# at each calendar date.
#
# **Toy example: an event-driven trial.** 1,000 patients have 5 events per 100 patient-years. The trial stops
# when it has 100 events. In year 1 it gets about 50 events, in year 2 about 48 (fewer patients remain event-free).
# So it needs just over 2 years. If the rate were 4 per 100 patient-years, it would need about 2.6 years.
# The event target fixes the evidence; the rate only fixes the date.

# %%
toy_patients = 1000  # toy: patients enrolled on day 0
for toy_rate in (0.05, 0.04):  # toy: two yearly event rates (5 and 4 per 100 patient-years)
    toy_years = -np.log(1 - 100 / toy_patients) / toy_rate  # toy: years until 100 of 1,000 have had an event
    print(f"Rate {toy_rate*100:.0f} per 100 patient-years: 100 events after {toy_years:.2f} years")  # toy result

# %% [markdown]
# **Toy example: the luck of the draw in a count of events.** If a model expects 100 events, the real count still
# varies. The count follows a Poisson distribution (the pattern of counts of rare, independent events). Its exact
# 95% range is about 80 to 120. For PREVAIL, this luck is small next to our ignorance of the event rate.

# %%
toy_low, toy_high = stats.poisson.ppf([0.025, 0.975], 100)  # toy: central 95% range of a Poisson count with mean 100
print(f"Expected 100 events: 95% of counts fall between {toy_low:.0f} and {toy_high:.0f}")  # toy result

# %% [markdown]
# Now the real inputs. The blinded year-1 MACE-4 rate is read off the company's bar chart: 4.5 events per
# 100 patient-years, both arms pooled (95% range shown by the company: about 4.1 to 5.0). The rate after year 1 is
# not public; we draw it evenly between 3.0 and 4.2 per 100 patient-years (modelling choice: 7% to 33% below year 1).

# %%
show_source("src_deck_blinded_rate.png",
            "NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 26 (BROADWAY and PREVAIL year-1 "
            "MACE-4 rates, blinded). Company statement; values read off a chart.")  # blinded rate screenshot

# %%
# Read-off of slide 26 (bar chart, PREVAIL bar): pixel positions in a 1536 x 864 render of the slide.
AXIS_ZERO_PX, AXIS_SIX_PX = 603, 287  # pixel rows of the 0% and 6% gridlines (read off a chart)
BAR_TOP_PX, CI_TOP_PX, CI_LOW_PX = 366, 342, 388  # pixel rows of the bar top and the error-bar ends (read off a chart)
px_per_point = (AXIS_ZERO_PX - AXIS_SIX_PX) / 6  # pixels per 1 percentage point
LAMBDA1 = (AXIS_ZERO_PX - BAR_TOP_PX) / px_per_point / 100  # year-1 blinded MACE-4 rate, events per patient-year
LAMBDA1_CI = [(AXIS_ZERO_PX - p) / px_per_point for p in (CI_LOW_PX, CI_TOP_PX)]  # company's 95% range, per 100 PY
READ_ERROR = 1 / px_per_point  # reading error: one pixel, in percentage points
print(f"Year-1 blinded MACE-4 rate: {LAMBDA1*100:.2f} per 100 patient-years "
      f"(company 95% range {LAMBDA1_CI[0]:.2f}-{LAMBDA1_CI[1]:.2f}; reading error ±{READ_ERROR:.2f})")  # print reading
check("lambda1", LAMBDA1 * 100, 4.5, 0.05)  # the text quotes 4.5

N_PATIENTS = 9541  # patients randomized (company statement)
ENROL_MONTHS = pd.date_range("2022-03-01", "2024-04-01", freq="MS") + pd.Timedelta(days=14)  # mid-month enrolment dates, Mar 2022 to Apr 2024
COHORT_SIZE = N_PATIENTS / len(ENROL_MONTHS)  # equal monthly groups (modelling choice: even enrolment)
MU_LOSS = 0.02  # yearly rate of death from other causes or leaving the trial (modelling choice)
LAM2_LO, LAM2_HI = 0.030, 0.042  # range of the MACE-4 rate after year 1, per patient-year (modelling choice)
LAM2_STEP = 0.0005  # grid step for the rate after year 1
LAM2_GRID = np.round(np.arange(LAM2_LO, LAM2_HI + LAM2_STEP / 2, LAM2_STEP), 5)  # grid of later rates
DATE_GRID = pd.date_range("2022-03-01", "2028-12-31", freq="D")  # every calendar day of the trial
print(f"{len(ENROL_MONTHS)} monthly enrolment groups of {COHORT_SIZE:.0f} patients")  # confirm the cohorts


def first_event_chance(T, lam1, lam2, mu):
    """Chance (0-1) that a patient has a first MACE-4 event within T years.

    lam1 = yearly event rate in year 1, lam2 = yearly rate later, mu = yearly rate of other exits.
    T, lam1 and lam2 may be arrays of the same shape (whole-array arithmetic)."""
    a1 = lam1 + mu  # total exit rate in year 1
    in_year1 = lam1 / a1 * (1 - np.exp(-a1 * np.minimum(T, 1.0)))  # events in year 1
    a2 = lam2 + mu  # total exit rate after year 1
    after = np.exp(-a1) * lam2 / a2 * (1 - np.exp(-a2 * np.clip(T - 1.0, 0, None)))  # events after year 1
    return in_year1 + np.where(T > 1.0, after, 0.0)  # add the two parts


# Follow-up time (years) of each enrolment group on each calendar day: shape (days, groups).
FOLLOW_UP = np.clip((DATE_GRID.values[:, None] - ENROL_MONTHS.values[None, :]) / np.timedelta64(1, "D") / 365.25, 0, None)
YEAR_EDGES = np.arange(0, 7)  # follow-up year bins: 0-1, 1-2, ..., 5-6 years
COUNT_GRID = np.zeros((len(LAM2_GRID), len(DATE_GRID)))  # expected MACE-4 events: later rate x calendar day
YEAR_GRID = np.zeros((len(LAM2_GRID), len(DATE_GRID), 6))  # expected events split by follow-up year
for j, lam2 in enumerate(LAM2_GRID):  # one later rate at a time
    cum = first_event_chance(FOLLOW_UP, LAMBDA1, lam2, MU_LOSS)  # chance of an event by each day, each group
    COUNT_GRID[j] = COHORT_SIZE * cum.sum(axis=1)  # expected events on each day, all groups
    for y in range(6):  # each follow-up year bin
        lo = first_event_chance(np.minimum(FOLLOW_UP, YEAR_EDGES[y]), LAMBDA1, lam2, MU_LOSS)  # events before the bin
        hi = first_event_chance(np.minimum(FOLLOW_UP, YEAR_EDGES[y + 1]), LAMBDA1, lam2, MU_LOSS)  # events by its end
        YEAR_GRID[j, :, y] = COHORT_SIZE * (hi - lo).sum(axis=1)  # expected events inside the bin

I_WIN0 = DATE_GRID.get_loc(pd.Timestamp("2026-11-01"))  # first day of the interim cutoff window (modelling choice)
I_WIN1 = DATE_GRID.get_loc(pd.Timestamp("2026-12-31"))  # last day of the window: 4Q 2026 (company statement)
I_END27 = DATE_GRID.get_loc(pd.Timestamp("2027-12-31"))  # end of 2027
j_mid = len(LAM2_GRID) // 2  # middle of the later-rate range (3.6 per 100 patient-years)
d_mid_window = COUNT_GRID[:, [I_WIN0, I_WIN1]]  # events at the start and end of the window, every later rate
print(f"Expected MACE-4 events in the interim window: {d_mid_window.min():.0f} to {d_mid_window.max():.0f}")  # range
print(f"Middle later rate ({LAM2_GRID[j_mid]*100:.2f}/100 PY): {COUNT_GRID[j_mid, I_WIN0]:.0f} on 1 Nov 2026, "
      f"{COUNT_GRID[j_mid, I_WIN1]:.0f} on 31 Dec 2026, {COUNT_GRID[j_mid, I_END27]:.0f} on 31 Dec 2027")  # milestones

# %% [markdown]
# **How the numbers here are made.** For each of 26 monthly enrolment groups (March 2022 to April 2024, equal sizes,
# a modelling choice), we compute each patient's chance of a first MACE-4 event by every calendar day. The year-1
# rate is 4.5 per 100 patient-years; the later rate runs over a grid from 3.0 to 4.2. Summing over groups gives the
# expected events on each day. Section 9 draws one later rate and one interim date (1 November to 31 December 2026)
# for each simulated world, and reads the interim count off this grid. The final count is the interim count times a
# draw between 1.25 and 1.30 (company statement), and the final date is when the grid reaches that count.

# %%
fig, ax = plt.subplots()  # one chart
dates = DATE_GRID[::7]  # weekly points for a smooth line
low95, low80, mid, high80, high95 = np.percentile(COUNT_GRID[:, ::7], [2.5, 10, 50, 90, 97.5], axis=0)  # band over later rates
ax.fill_between(dates, low95, high95, color=GOLD, alpha=0.25, lw=0)  # 95% band
ax.fill_between(dates, low80, high80, color=GOLD, alpha=0.5, lw=0)  # 80% band
ax.plot(dates, mid, color=TEXT, lw=1.2)  # middle line
for when in ("2026-11-01", "2026-12-31", "2027-12-31"):  # date markers
    ax.axvline(pd.Timestamp(when), color=NOTE, ls="--", lw=0.8)  # dashed reference line
ax.text(pd.Timestamp("2026-10-15"), 1880, "Interim window\n(Nov-Dec 2026)", color=NOTE, ha="right", va="top", fontsize=8)  # label of the window
ax.text(pd.Timestamp("2028-01-20"), 300, "End of\n2027", color=NOTE, ha="left", va="bottom", fontsize=8)  # label of the end of 2027
ax.axhline(950, color=NOTE, ls="--", lw=0.8)  # original event target
ax.text(pd.Timestamp("2022-05-01"), 980, "Original target, about 950 events (old endpoint)", color=NOTE, fontsize=8)  # label
ax.set_ylabel("Expected MACE-4 events, both arms (count)")  # y axis
ax.set_xlabel("Calendar date")  # x axis
ax.set_ylim(0, 1900)  # y range
show_plot("event_accrual",
          "PREVAIL reaches about 1,065 to 1,360 MACE-4 events in the 4Q 2026 interim window. The black line is the "
          "expected cumulative number of first MACE-4 events in both arms (n = 9,541) for the middle later rate "
          "(3.6 per 100 patient-years). The dark gold band covers the middle 80% and the light band 95% of the later-rate "
          "grid (3.0 to 4.2 per 100 patient-years; this is a range of model inputs, not of chance). Dashed vertical lines "
          "mark the interim window (1 November to 31 December 2026) and the end of 2027. The dashed horizontal line is "
          "the original target of about 950 events, set for the old endpoint. Modelled.",
          "Model in Section 2; year-1 rate from investor presentation 4 Nov 2026, slide 26; enrolment dates from "
          "press release 7 May 2026; 950 events from Investor Day 5 Aug 2026, slide 88.")  # save and caption

# %%
fu_at = (pd.Timestamp("2026-12-01") - ENROL_MONTHS) / pd.Timedelta(days=365.25)  # follow-up of each group on 1 Dec 2026
MEDIAN_FU_DEC1 = float(np.median(fu_at))  # median follow-up, years
MIN_FU_DEC1 = float(fu_at.min())  # minimum follow-up, years
print(f"On 1 Dec 2026: median follow-up {MEDIAN_FU_DEC1:.2f} years, minimum {MIN_FU_DEC1:.2f} years")  # print
check("median_fu", MEDIAN_FU_DEC1, 3.7, 0.05)  # quoted below
check("min_fu", MIN_FU_DEC1, 2.6, 0.05)  # quoted below
d_window = COUNT_GRID[:, I_WIN0:I_WIN1 + 1]  # expected events, all later rates, all days in the window
check("events_window_low", d_window.min(), 1065, 5)  # quoted below
check("events_window_high", d_window.max(), 1360, 5)  # quoted below

# %% [markdown]
# **What it shows.** In the 4Q 2026 window, the model expects about 1,065 to 1,360 MACE-4 events (modelled; the
# range comes from the later-rate grid and the date, not from chance). On 1 December 2026, the median follow-up is
# about 3.7 years and the minimum 2.6 years (modelled from even enrolment). The company said "almost 3.5 years",
# which suggests enrolment was a little heavier in the later months. The moderator's figure of 1,200 sits inside our
# range. The count luck (about ±70 events, Poisson 95% range) is smaller than the range from the unknown later rate.
#
# **What would change this view.** A disclosed event target, or a disclosed year-2 rate, would replace the range.
#
# **What Section 2 showed.** The interim will likely include about 1,065 to 1,360 MACE-4 events. The final will
# include 25-30% more, about 1,330 to 1,770. In an event-driven trial, a lower event rate delays the analysis but does
# not weaken it, because the analysis waits for its event count.

# %% [markdown]
# ## Section 3. From patient records to a hazard ratio and a test
#
# **The question.** How does a trial turn each patient's record into one test of "obicetrapib works"?
#
# **Why it matters.** The interim rule is a p-value from this test. To forecast the rule, we must know how the test
# behaves when the drug works and when it does not.
#
# **What we do.** Three steps. (1) The **hazard ratio (HR)**: how fast events happen on obicetrapib, compared with
# placebo. HR 0.80 means events come 20% slower. (2) **Kaplan-Meier**: a way to draw the share of patients still
# event-free over time when some patients leave early. Leaving early without an event is **censoring**. (3) The
# **log-rank test**: at each event, it compares who had the event with who could have had it. The people who could
# have had it are the **risk set**: everyone still followed and still event-free just before that moment.
#
# **Toy example: a hazard ratio.** On placebo, 10 events happen per 100 patient-years. On the drug, 8 happen.
# HR = 8 / 10 = 0.80. The drug arm has events at 80% of the placebo speed.

# %%
toy_rate_placebo = 10 / 100  # toy: events per patient-year on placebo
toy_rate_drug = 8 / 100  # toy: events per patient-year on the drug
print(f"Toy hazard ratio = {toy_rate_drug:.2f} / {toy_rate_placebo:.2f} = {toy_rate_drug / toy_rate_placebo:.2f}")  # toy HR

# %% [markdown]
# **Toy example: Kaplan-Meier and censoring with four people.** We use four fictional participants. All start at
# month 0.
#
# | Person | Arm | Last month seen | What happened |
# |---|---|---|---|
# | A | Placebo | 1 | First event |
# | B | Obicetrapib | 2 | Left event-free (censored) |
# | C | Placebo | 3 | First event |
# | D | Obicetrapib | 4 | Left event-free (censored) |
#
# Kaplan-Meier for both arms together: at month 1, 4 people are at risk and 1 has an event, so 3/4 stay event-free.
# B leaves at month 2 without an event; B is no longer in the risk set but does not count as an event. At month 3,
# 2 people (C and D) are at risk and 1 has an event, so the event-free share becomes 3/4 × 1/2 = 3/8 = 0.375.
# Censoring shrinks the risk set but never counts as an event.
#
# **Toy example: the log-rank test with the same four people.** At each event, the expected number of obicetrapib
# events, if the drug does nothing, is the obicetrapib share of the risk set.
#
# - Month 1: risk set A, B, C, D. Obicetrapib share 2/4. Expected obicetrapib events E = 0.5. Observed O = 0.
#   Variance = 0.5 × 0.5 = 0.25 (one event that lands on obicetrapib with chance p has variance p × (1 − p)).
# - Month 3: risk set C, D. Share 1/2. E = 0.5, O = 0, variance 0.25.
#
# Score E − O = 1.0 (positive means fewer events on obicetrapib than expected). Its variance is 0.50. The
# standardized score is Z = 1.0 / √0.50 = 1.41. The square root turns a variance (events squared) back into events.
# **Controlled edit:** censor B at month 4 instead of month 2. Prediction: month 1 does not change; at month 3 the
# risk set is B, C, D, with 2 of 3 on obicetrapib. Then E − O = 1/2 + 2/3 = 7/6 and the variance is
# 1/4 + 2/9 = 17/36. The code checks both versions by hand.

# %%
def logrank(time, event, treated):
    """Log-rank score for obicetrapib. Inputs are arrays: follow-up time, 1 = event / 0 = censored, 1 = obicetrapib.

    Returns E - O (expected minus observed obicetrapib events; positive = benefit), its variance and Z.
    Assumes no tied event times (true for continuous times)."""
    order = np.argsort(time, kind="stable")  # sort patients by follow-up time
    e, a = event[order], treated[order]  # events and arms in time order
    at_risk = len(time) - np.arange(len(time))  # people still followed just before each time
    treated_at_risk = np.cumsum(a[::-1])[::-1]  # obicetrapib patients still followed just before each time
    share = treated_at_risk / at_risk  # obicetrapib share of each risk set
    expected = np.sum(e * share)  # expected obicetrapib events if the drug does nothing
    observed = np.sum(e * a)  # observed obicetrapib events
    variance = np.sum(e * share * (1 - share))  # variance of the score, summed over events
    return expected - observed, variance, (expected - observed) / np.sqrt(variance)  # score, variance, Z


toy_time = np.array([1.0, 2.0, 3.0, 4.0])  # toy: last month seen for A, B, C, D
toy_event = np.array([1, 0, 1, 0])  # toy: 1 = event, 0 = censored
toy_arm = np.array([0, 1, 0, 1])  # toy: 1 = obicetrapib, 0 = placebo
score, var, z = logrank(toy_time, toy_event, toy_arm)  # toy: run the test
print(f"Four people: E - O = {score:.3f}, variance = {var:.3f}, Z = {z:.3f}")  # toy result
check("toy_score", score, 1.0, 1e-9)  # hand value 1
check("toy_var", var, 0.5, 1e-9)  # hand value 0.50
toy_time_edit = np.array([1.0, 4.0, 3.0, 4.0001])  # toy edit: B censored at month 4 (D a moment later, no ties)
score_e, var_e, z_e = logrank(toy_time_edit, toy_event, toy_arm)  # toy: run again
print(f"B censored at month 4: E - O = {score_e:.4f} (7/6 = {7/6:.4f}), variance = {var_e:.4f} (17/36 = {17/36:.4f})")  # toy edit
check("toy_score_edit", score_e, 7 / 6, 1e-9)  # hand value 7/6
check("toy_var_edit", var_e, 17 / 36, 1e-9)  # hand value 17/36

# %% [markdown]
# **Toy example: why the uncertainty of a log HR is 2/√D.** With 1:1 randomization and a modest effect, each event
# lands on obicetrapib with a chance near 1/2. Its variance is near 1/2 × 1/2 = 1/4. With D events, the score's
# variance is about D/4. The estimated log hazard ratio is about −score / (D/4), so its standard error is
# √(1 / (D/4)) = 2/√D. With D = 100 events, the standard error is 0.20; with 1,200 events it is 0.058.
# So the test statistic is about Z ≈ −ln(HR) × √D / 2, plus noise with a standard deviation of 1.

# %%
for toy_D in (100, 1200):  # toy: two event counts
    print(f"D = {toy_D}: standard error of log HR = 2/sqrt(D) = {2 / np.sqrt(toy_D):.3f}")  # toy SE

# %% [markdown]
# **The real step: one simulated PREVAIL-sized trial, patient by patient.** We now apply the same test to 9,541
# simulated patients. Each patient gets an enrolment month, a placebo hazard (4.5 per 100 patient-years in year 1,
# 3.6 later), a drug effect (HR 0.85, a round value for this demonstration only), other exits at 2% a year, and
# censoring at 1 December 2026. The table shows five patient records. Then we run the log-rank test and compare its
# Z with the shortcut Z ≈ −ln(HR) × √D / 2.
#
# **How the numbers here are made.** One random draw per patient, from the model's own random stream. The trial's
# actual result will differ; this only shows that the shortcut and the full test agree.

# %%
demo_rng = np.random.default_rng(SEED + 1)  # random stream for this demonstration
DEMO_HR = 0.85  # demonstration effect only (not a forecast)
arm = np.tile([1, 0], N_PATIENTS // 2 + 1)[:N_PATIENTS]  # alternate arms, 1:1
enrol = ENROL_MONTHS.values[demo_rng.integers(0, len(ENROL_MONTHS), N_PATIENTS)]  # each patient's enrolment month
admin = (np.datetime64("2026-12-01") - enrol) / np.timedelta64(1, "D") / 365.25  # years until the data cutoff
lam1_i = LAMBDA1 * np.where(arm == 1, DEMO_HR, 1.0)  # year-1 hazard of each patient
lam2_i = LAM2_GRID[j_mid] * np.where(arm == 1, DEMO_HR, 1.0)  # later hazard of each patient
u = demo_rng.random(N_PATIENTS)  # uniform draw that sets the event time
h1 = -np.log(u)  # cumulative hazard the patient reaches at the event
t_event = np.where(h1 < lam1_i, h1 / lam1_i, 1 + (h1 - lam1_i) / lam2_i)  # event time from a two-piece hazard
t_exit = demo_rng.exponential(1 / MU_LOSS, N_PATIENTS)  # time of death from other causes or leaving
t_obs = np.minimum.reduce([t_event, t_exit, admin])  # time last seen
had_event = (t_event <= np.minimum(t_exit, admin)).astype(int)  # 1 if the event came first
records = pd.DataFrame({"patient": np.arange(1, 6), "arm": np.where(arm[:5] == 1, "obicetrapib", "placebo"),
                        "enrolled": pd.to_datetime(enrol[:5]).strftime("%b %Y"), "years_followed": t_obs[:5].round(2),
                        "event": had_event[:5]})  # first five patient records
display(records)  # show them
demo_score, demo_var, demo_z = logrank(t_obs, had_event, arm)  # run the log-rank test on all patients
demo_D = had_event.sum()  # number of events
shortcut_z = -np.log(DEMO_HR) * np.sqrt(demo_D) / 2  # the shortcut's expected Z
print(f"Events: {demo_D}; log-rank Z = {demo_z:.2f}; shortcut expected Z = {shortcut_z:.2f} (noise SD 1)")  # compare
print(f"Variance of the score {demo_var:.1f} against D/4 = {demo_D/4:.1f}")  # information check
check("demo_info_ratio", demo_var / (demo_D / 4), 1.0, 0.01)  # variance is D/4 within 1%

# %%
fig, ax = plt.subplots()  # one chart
for a_val, colour, label in [(0, PLUM, "Placebo"), (1, TEAL, "Obicetrapib")]:  # one curve per arm
    m = arm == a_val  # patients in this arm
    tt, ee = t_obs[m], had_event[m]  # their times and events
    order = np.argsort(tt)  # sort by time
    tt, ee = tt[order], ee[order]  # sorted
    at_risk = len(tt) - np.arange(len(tt))  # risk set size just before each time
    surv = np.cumprod(1 - ee / at_risk)  # Kaplan-Meier event-free share
    ax.step(tt, 100 * (1 - surv), where="post", color=colour, lw=1.4)  # cumulative incidence in percent
    ax.text(tt[-1] + 0.03, 100 * (1 - surv[-1]), label, color=colour, va="center", fontsize=8.5)  # direct label
ticks = [0, 1, 2, 3, 4]  # years with numbers at risk
for k_t, tk in enumerate(ticks):  # numbers at risk under the axis
    for row, (a_val, colour) in enumerate([(0, PLUM), (1, TEAL)]):  # one row per arm
        n_risk = int(np.sum((t_obs >= tk) & (arm == a_val)))  # patients still followed and event-free at tk
        ax.text(tk, -4.2 - 1.6 * row, f"{n_risk:,}", color=colour, ha="center", fontsize=7.5)  # print the number
ax.text(-0.3, -4.2, "At risk:", color=NOTE, fontsize=7.5, ha="right")  # label for the at-risk rows
ax.set_xlim(-0.9, 5.2)  # x range, room for the at-risk label
ax.set_ylim(-8, 18)  # leave room for the numbers at risk
ax.set_yticks([0, 5, 10, 15])  # y ticks
ax.set_xlabel("Years since randomization")  # x axis
ax.set_ylabel("Patients with a first MACE-4 event (%)")  # y axis
ax.axhline(0, color=TEXT, lw=0.6)  # base line
show_plot("simulated_trial_km",
          "In one simulated PREVAIL-sized trial with a true HR of 0.85, the curves separate slowly and the test gives "
          f"Z = {demo_z:.2f}. Kaplan-Meier cumulative incidence of a first MACE-4 event, placebo (plum) and obicetrapib "
          f"(teal), for 9,541 simulated patients censored on 1 December 2026; {demo_D:,} events. Numbers under the axis "
          "are patients still at risk at each year. One random draw; a demonstration of the test, not a forecast.",
          "Simulation in Section 3; hazards from Section 2.")  # save and caption

# %% [markdown]
# **What it shows.** The full patient-level log-rank test and the shortcut agree: the score's variance equals D/4
# within 1%, and the shortcut's expected Z is within the noise of the test's Z. So the rest of the report can use
# the shortcut Z ≈ −ln(HR) × √D / 2 + noise, with noise drawn from a standard Normal distribution.
#
# **What would change this view.** Strongly unequal arms or large ties would break the D/4 rule. PREVAIL has 1:1
# randomization and continuous event times, so neither applies.
#
# **What Section 3 showed.** Each event adds "expected minus observed" obicetrapib events to a running score; each
# risk set adds about 1/4 to its variance. With D events, the test statistic is about −ln(HR) × √D / 2 plus noise of
# standard deviation 1. A simulated 9,541-patient trial confirms this shortcut.

# %% [markdown]
# ## Section 4. The 2026 endpoint change
#
# **The question.** What did widening "urgent coronary revascularization" to "all coronary revascularization" add,
# and does revascularization respond to LDL-C lowering like the other parts of MACE?
#
# **Why it matters.** More events give more power. But if elective procedures respond less to the drug, they dilute
# the hazard ratio.
#
# **What we do.** We take two primary sources. FOURIER (evolocumab) reports urgent and elective revascularizations
# separately in its placebo arm. The Cholesterol Treatment Trialists' (CTT) 2010 meta-analysis reports the risk
# reduction for each type of event per 1 mmol/L of LDL-C lowered.
#
# **Toy example: adding a softer event type.** A trial has 100 hard events with HR 0.80, and adds 30 elective
# procedures with HR 0.90. The composite then has 130 events with a log HR of about
# (100 × ln 0.80 + 30 × ln 0.90) / 130 = ln 0.82. Power rises with √130 / √100 = 1.14, and the effect falls from
# 20% to 18%. The net change in Z is 1.14 × ln 0.822 / ln 0.80 = 1.00: more events and a weaker effect give
# about the same power.

# %%
toy_lhr = (100 * np.log(0.80) + 30 * np.log(0.90)) / 130  # toy: event-weighted log HR of the wider composite
toy_gain = np.sqrt(130 / 100) * toy_lhr / np.log(0.80)  # toy: ratio of expected Z, wider against narrower
print(f"Toy: composite HR = {np.exp(toy_lhr):.3f}; expected Z changes by a factor {toy_gain:.2f}")  # toy result

# %%
show_source("src_fourier_tab2.png",
            "Sabatine MS et al. Evolocumab and clinical outcomes in patients with cardiovascular disease (FOURIER). "
            "N Engl J Med 2017;376:1713-22, Table 2, page 1718. Peer-reviewed.")  # FOURIER table screenshot

# %%
FOURIER_URGENT, FOURIER_ELECTIVE, FOURIER_ANY_REVASC = 547, 504, 965  # placebo patients with each revascularization (Table 2, p.1718)
FOURIER_HR_URGENT, FOURIER_HR_ELECTIVE = 0.73, 0.83  # hazard ratios for urgent and elective revascularization (Table 2)
FOURIER_CTTC = 1512  # placebo patients with coronary death, MI, stroke or any coronary revascularization (Table 2)
FOURIER_MI, FOURIER_STROKE = 639, 262  # placebo patients with MI and with stroke (Table 2)
elective_only = FOURIER_ANY_REVASC - FOURIER_URGENT  # placebo patients whose only revascularizations were elective
overlap = FOURIER_CTTC / (FOURIER_MI + FOURIER_STROKE + FOURIER_ANY_REVASC)  # share of component counts that are first events
added_low = elective_only * overlap / FOURIER_CTTC  # added events, if electives were first events as often as others
added_high = elective_only / (FOURIER_CTTC - elective_only)  # added events, if every elective-only patient was a first event
print(f"Elective-only revascularization patients in FOURIER placebo: {elective_only}")  # print
print(f"Events added by counting elective procedures: about {added_low:.0%} to {added_high:.0%} of the narrower count")  # range
check("added_low", added_low, 0.22, 0.01)  # quoted below
check("added_high", added_high, 0.38, 0.01)  # quoted below

# %%
show_source("src_ctt2010_abstract.png",
            "Cholesterol Treatment Trialists' (CTT) Collaboration. Efficacy and safety of more intensive lowering of LDL "
            "cholesterol. Lancet 2010;376:1670-81, Summary (Findings), page 1670. Peer-reviewed.")  # CTT screenshot

# %% [markdown]
# **How the numbers here are made.** In FOURIER's placebo arm, 965 patients had any coronary revascularization and
# 547 had an urgent one, so at most 418 had only elective ones. If all 418 were first events, they would add 38% to the
# narrower count; if they were first events as often as other components (81% of component counts were first events),
# they would add 22%. CTT 2010 gives 0.76 per mmol/L for any coronary revascularization and 0.76 for major coronary
# events (statin against control, Figure 2, page 1674; summary 0.78 for all major vascular events).
#
# **What it shows.** Counting all revascularizations adds about 22% to 38% MACE-4 events (modelled from FOURIER
# placebo counts). The company later said "about 20%" (Goldman Sachs conference transcript, 9 June 2026), a little
# below this range. Revascularization responds to LDL-C lowering like coronary
# events in CTT. In FOURIER, the elective HR (0.83) was weaker than the urgent HR (0.73). The model therefore gives
# revascularization its own CTT values by year (Section 5), not the coronary values.
#
# **What would change this view.** PREVAIL's own split of urgent and elective procedures, if published.
#
# **What Section 4 showed.** The 2026 change adds about 20-38% more MACE-4 events. Revascularization responds to
# LDL-C lowering about as much as heart attacks over the long run, though elective procedures responded a little
# less in FOURIER. The change raises power for MACE-4; it does nothing for MACE-3.

# %% [markdown]
# ## Section 5. The expected effect: from lipid lowering to a hazard ratio
#
# **The question.** What hazard ratio should we expect for MACE-4 and MACE-3, given how much obicetrapib lowers
# atherogenic lipids?
#
# **Why it matters.** The chance of a stop depends mostly on the true hazard ratio. This section builds its
# distribution from evidence, in four steps: (5.1) the lipid difference that obicetrapib keeps in PREVAIL; (5.2) the
# CTT relationship between LDL-C lowering and risk, with its lag; (5.3) how much of that relationship newer add-on
# drugs delivered; (5.4) a check against the CETP-inhibitor trials.
#
# ### 5.1 The lipid difference obicetrapib keeps
#
# **What we do.** We use BROADWAY, the 1-year trial of obicetrapib in 2,530 similar patients. Its Table 2 gives the
# placebo-adjusted change in LDL-C, apolipoprotein B (apoB, one protein per atherogenic particle) and non-HDL-C at
# each visit, in everyone randomized (so it already includes patients who stopped the drug).
#
# **Toy example: one patient's LDL-C difference.** A patient starts at 103 mg/dL. A 30% placebo-adjusted fall is
# 31 mg/dL. Divided by 38.67 mg/dL per mmol/L, that is 0.80 mmol/L.

# %%
toy_ldl, toy_fall = 103.0, 0.30  # toy: baseline LDL-C (mg/dL) and placebo-adjusted fall (fraction)
MGDL_PER_MMOL = 38.67  # unit conversion for cholesterol, mg/dL per mmol/L
print(f"Toy: {toy_ldl:.0f} mg/dL x {toy_fall:.0%} = {toy_ldl*toy_fall:.1f} mg/dL = {toy_ldl*toy_fall/MGDL_PER_MMOL:.2f} mmol/L")  # toy

# %%
show_source("src_broadway_tab2.png",
            "Nicholls SJ et al. Safety and efficacy of obicetrapib in patients at high cardiovascular risk (BROADWAY). "
            "N Engl J Med 2025;393:51-62, Table 2, page 57. Peer-reviewed.")  # BROADWAY Table 2 screenshot

# %%
BROADWAY = pd.read_csv(io.StringIO("""lipid,day,diff_pp,low95,high95
LDL-C,30,-36.6,-39.1,-34.2
LDL-C,84,-32.6,-35.8,-29.5
LDL-C,180,-32.7,-36.0,-29.4
LDL-C,270,-30.2,-33.6,-26.8
LDL-C,365,-24.0,-27.9,-20.1
apoB,84,-18.9,-20.8,-17.1
apoB,180,-18.3,-20.4,-16.2
apoB,365,-13.8,-16.2,-11.4
non-HDL-C,84,-29.4,-31.9,-27.0
non-HDL-C,180,-28.3,-30.9,-25.7
non-HDL-C,365,-23.0,-26.1,-20.0
"""))  # BROADWAY NEJM 2025 Table 2, p.57: placebo-adjusted least-squares mean % change, everyone randomized (observed)
ldl = BROADWAY[BROADWAY.lipid == "LDL-C"]  # LDL-C rows
days = np.r_[0, ldl.day.values]  # visit days with day 0 added
vals = -np.r_[ldl.diff_pp.values[0], ldl.diff_pp.values]  # day-0 value set to the day-30 value (modelling choice: full effect within 30 days)
LDL_YEAR1 = float(np.trapezoid(vals, days) / 365)  # time-averaged LDL-C fall over year 1, percent
apo = BROADWAY[BROADWAY.lipid == "apoB"].set_index("day").diff_pp  # apoB rows by day
APOB_RATIO_OBI = float(np.mean([apo[d] / ldl.set_index("day").diff_pp[d] for d in (84, 180, 365)]))  # apoB fall / LDL-C fall
APOB_RATIO_REF = 44 / 55  # apoB fall / LDL-C fall with evolocumab at 48 weeks (VESALIUS-CV, p.120; observed)
M_LOW = APOB_RATIO_OBI / APOB_RATIO_REF  # LDL-C worth, relative to the reference drugs, if apoB carries the benefit
BASE_LDL_MMOL = 103 / MGDL_PER_MMOL  # PREVAIL blinded mean baseline LDL-C, mmol/L (company statement)
L_LATE_LO, L_LATE_HI = 24.0, 30.2  # LDL-C fall after year 1 before extra attrition: BROADWAY day 365 and day 270 (modelling choice)
ATT_LO, ATT_HI = 0.0, 0.04  # extra yearly loss of effect after year 1 from stopping the drug or drop-in (modelling choice)
print(f"Year-1 time-averaged LDL-C fall: {LDL_YEAR1:.1f}% (placebo-adjusted)")  # print
print(f"apoB fall / LDL-C fall: obicetrapib {APOB_RATIO_OBI:.2f}, evolocumab {APOB_RATIO_REF:.2f}; ratio {M_LOW:.2f}")  # print
check("ldl_year1", LDL_YEAR1, 31.5, 0.1)  # quoted below
check("apob_ratio", APOB_RATIO_OBI, 0.57, 0.005)  # quoted below
check("m_low", M_LOW, 0.71, 0.005)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
offsets = {"LDL-C": -6, "non-HDL-C": 0, "apoB": 6}  # small day offsets so the marks do not overlap
colours = {"LDL-C": TEAL, "non-HDL-C": GOLD, "apoB": TEXT}  # one colour per lipid
for lipid, grp in BROADWAY.groupby("lipid", sort=False):  # one series per lipid
    x = grp.day + offsets[lipid]  # shifted days
    ax.vlines(x, -grp.high95, -grp.low95, color=colours[lipid], lw=0.9)  # thin line = 95% confidence interval
    ax.plot(x, -grp.diff_pp, "o", color=colours[lipid], ms=4.5)  # dot = estimate
    ax.plot(x, -grp.diff_pp, "-", color=colours[lipid], lw=0.8, alpha=0.6)  # connecting line
    nudge = {"LDL-C": 1.3, "non-HDL-C": -1.3, "apoB": 0}[lipid]  # keep end labels apart
    ax.text(x.iloc[-1] + 9, -grp.diff_pp.iloc[-1] + nudge, lipid, color=colours[lipid], va="center", fontsize=8.5)  # direct label
ax.axhline(LDL_YEAR1, color=NOTE, ls="--", lw=0.8)  # year-1 average reference
ax.text(415, LDL_YEAR1 + 0.6, f"LDL-C year-1 average {LDL_YEAR1:.1f}%", color=NOTE, fontsize=8, ha="right")  # its label
ax.set_xlim(0, 420)  # x range
ax.set_ylim(0, 42)  # y range
ax.set_xlabel("Day after randomization in BROADWAY")  # x axis
ax.set_ylabel("Placebo-adjusted fall (%)")  # y axis
show_plot("broadway_lipid_path",
          "Obicetrapib's placebo-adjusted fall in LDL-C fades from 37% at day 30 to 24% at day 365, and apoB falls "
          "about 0.57 times as much as LDL-C. Dots are least-squares mean differences (obicetrapib minus placebo) in "
          "BROADWAY, everyone randomized (n = 2,530; 1,686 obicetrapib, 844 placebo); thin vertical lines are 95% "
          "confidence intervals. Teal = LDL-C (measured by preparative ultracentrifugation), gold = non-HDL-C, "
          "black = apoB. The dashed line is the time-averaged LDL-C fall over year 1 used in the model. Observed.",
          "Nicholls SJ et al. N Engl J Med 2025;393:51-62, Table 2, page 57.")  # save and caption

# %% [markdown]
# **How the numbers here are made.** Year 1 uses BROADWAY's time-averaged LDL-C fall, 31.5% (observed; the day-30
# value is used from day 0, a modelling choice). After year 1, each world draws a fall between 24.0% (BROADWAY day 365)
# and 30.2% (day 270), then loses 0% to 4% of it each year (modelling choice for more stopping and drop-in over 4
# years). The difference in mmol/L is the fall times PREVAIL's blinded baseline, 103 mg/dL = 2.66 mmol/L.
#
# **Which lipid number carries the benefit?** In BROADWAY, apoB fell 0.57 times as much as LDL-C (observed). For
# evolocumab, apoB fell 0.80 times as much (44% against 55%, VESALIUS-CV). If apoB, not LDL-C, carries the benefit,
# each point of obicetrapib's LDL-C fall is worth 0.57 / 0.80 = 0.71 of a point of a PCSK9 inhibitor's (the
# **lipid worth**). Ference et al. (JAMA 2017) tested this with genetics. People who inherit CETP variants together with
# statin-like HMGCR variants have the same LDL-C fall but a smaller apoB fall, like a CETP inhibitor added to a statin;
# their lower risk matched the apoB fall, not the LDL-C fall. In a second test, variants with discordant LDL-C and apoB
# effects gave the same risk cut per 10 mg/dL of apoB as ordinary LDL-C variants (odds ratio 0.772 against 0.788), but
# only about half the risk cut per 10 mg/dL of LDL-C (0.916 against 0.831). We therefore centre the lipid worth on the
# apoB reading and keep Ference's uncertainty: worth = 0.71 × (per-apoB benefit of discordant variants / per-apoB
# benefit of LDL-C variants), with that ratio drawn from its estimate and standard error (cut at 1.0, LDL-C at face
# value). Lp(a) lowering (34% in BROADWAY) is left out: at PREVAIL's median Lp(a) of 38 nmol/L the absolute fall is
# small, and the size of its benefit is not established.

# %%
show_source("src_vesalius_ldl.png",
            "Bohula EA et al. Evolocumab in patients without a previous myocardial infarction or stroke (VESALIUS-CV). "
            "N Engl J Med 2026;394:117-28, Results (Lipid Data), page 120. Peer-reviewed. The same paragraph gives "
            "-55% for LDL-C and -44% for apoB at 48 weeks.")  # VESALIUS LDL screenshot
show_source("src_ference2017_fig4.png",
            "Ference BA et al. Association of genetic variants related to CETP inhibitors and statins with lipoprotein "
            "levels and cardiovascular risk. JAMA 2017;318:947-56, Figure 4, page 954. Peer-reviewed.")  # Ference screenshot
FERENCE = pd.read_csv(io.StringIO("""score,per,odds_ratio,low95,high95
discordant variants (21),10 mg/dL lower LDL-C,0.916,0.890,0.943
LDL-C variants (36),10 mg/dL lower LDL-C,0.831,0.816,0.847
discordant variants (21),10 mg/dL lower apoB,0.772,0.701,0.844
LDL-C variants (36),10 mg/dL lower apoB,0.788,0.769,0.807
"""))  # Ference 2017 JAMA, Figure 4 p.954: odds ratio of coronary heart disease (observed, genetic)
display(FERENCE)  # show the table
se = lambda lo, hi: (np.log(hi) - np.log(lo)) / (2 * 1.96)  # standard error of a log odds ratio from its 95% CI
b_disc, b_ldl = np.log(FERENCE.odds_ratio[2]), np.log(FERENCE.odds_ratio[3])  # log odds ratios per 10 mg/dL apoB
s_disc, s_ldl = se(FERENCE.low95[2], FERENCE.high95[2]), se(FERENCE.low95[3], FERENCE.high95[3])  # their standard errors
APOB_RATIO_FER = float(b_disc / b_ldl)  # per-apoB benefit of discordant variants relative to LDL-C variants
APOB_RATIO_FER_SE = float(APOB_RATIO_FER * np.sqrt((s_disc / b_disc) ** 2 + (s_ldl / b_ldl) ** 2))  # its standard error (delta method)
LDL_RATIO_FER = float(np.log(FERENCE.odds_ratio[0]) / np.log(FERENCE.odds_ratio[1]))  # per-LDL-C benefit, discordant / LDL-C variants
WORTH_MEAN = M_LOW * APOB_RATIO_FER  # centre of the lipid worth
WORTH_SD = M_LOW * APOB_RATIO_FER_SE  # spread of the lipid worth
print(f"Per-apoB benefit ratio {APOB_RATIO_FER:.2f} (SE {APOB_RATIO_FER_SE:.2f}); per-LDL-C ratio {LDL_RATIO_FER:.2f}")  # print
print(f"Lipid worth: mean {WORTH_MEAN:.2f}, SD {WORTH_SD:.2f}, cut at 1.0")  # print
check("fer_apob_ratio", APOB_RATIO_FER, 1.09, 0.005)  # quoted below
check("fer_apob_se", APOB_RATIO_FER_SE, 0.21, 0.005)  # quoted below
check("fer_ldl_ratio", LDL_RATIO_FER, 0.47, 0.005)  # quoted below
check("worth_mean", WORTH_MEAN, 0.78, 0.005)  # quoted below
check("worth_sd", WORTH_SD, 0.15, 0.005)  # quoted below

# %% [markdown]
# **What it shows.** Per 10 mg/dL of apoB, the discordant variants cut risk 1.09 times as much (in log terms) as
# ordinary LDL-C variants (standard error 0.21): the same, within error. Per 10 mg/dL of LDL-C they cut it only 0.47
# times as much. So risk follows apoB. The lipid worth in each world is drawn from a Normal distribution with mean
# 0.71 × 1.09 = 0.78 and standard deviation 0.71 × 0.21 = 0.15, cut at 1.0 (observed inputs; the formula is a
# modelling choice). In v01 the worth ran evenly from 0.71 to 1.00 (mean 0.86).
#
# **The company's view.** Management argues that non-HDL-C, not apoB, best predicts a CETP inhibitor's benefit,
# because REVEAL's result tracked its non-HDL-C fall (fireside chat after the AHA 2026 meeting; company statement). The
# code below shows that in BROADWAY non-HDL-C fell 1.15 to 1.22 times as many mg/dL as LDL-C. We have no matching
# non-HDL-C figures for the five add-on trials, so the non-HDL-C reading cannot be put on the same scale as k. It would
# sit near or above LDL-C at face value (worth 1.0), which Section 11 shows. Ference's genetic data favour apoB, so the
# main forecast keeps the apoB centre.

# %%
BW_NONHDL_BASE, BW_LDL_BASE = 125.0, 98.0  # BROADWAY blinded baseline means, mg/dL (Investor Day 5 Aug 2026, slide 93; company statement)
bw = BROADWAY.set_index(["lipid", "day"]).diff_pp  # placebo-adjusted % change by lipid and day
NONHDL_RATIO = {day: float(bw["non-HDL-C", day] * BW_NONHDL_BASE / (bw["LDL-C", day] * BW_LDL_BASE)) for day in (84, 365)}  # mg/dL fall, non-HDL-C over LDL-C
print(f"Non-HDL-C fall / LDL-C fall in mg/dL: day 84 {NONHDL_RATIO[84]:.2f}, day 365 {NONHDL_RATIO[365]:.2f}")  # print
check("nonhdl_84", NONHDL_RATIO[84], 1.15, 0.005)  # quoted above
check("nonhdl_365", NONHDL_RATIO[365], 1.22, 0.005)  # quoted above
# %% [markdown]
# ### 5.2 The CTT relationship and its lag
#
# **What we do.** CTT 2010 pooled 26 statin trials (about 170,000 patients). Each 1 mmol/L of LDL-C lowering cut the
# yearly rate of major vascular events by 22% (rate ratio 0.78 per mmol/L). The benefit builds up: in year 0-1 the
# rate ratio per mmol/L was 0.88 for major vascular events, and in year 1-2 it was 0.77; from year 2 on it was 0.72 to
# 0.77. We use the CTT values for each event type and each year from the CTT 2010 web appendix (Webfigure 1).
#
# **Toy example: the LDL-to-risk relationship with a lag.** A drug lowers LDL-C by 0.5 mmol/L. In year 1 the rate
# ratio is 0.88^0.5 = 0.94; in later years 0.77^0.5 = 0.88. A trial whose events fall 30% in year 1 and 70% later sees
# a hazard ratio of exp(0.3 × ln 0.94 + 0.7 × ln 0.88) = 0.90.

# %%
toy_d = 0.5  # toy: LDL-C lowering, mmol/L
toy_hr_y1, toy_hr_late = 0.88 ** toy_d, 0.77 ** toy_d  # toy: rate ratios in year 1 and later
toy_hr = np.exp(0.3 * np.log(toy_hr_y1) + 0.7 * np.log(toy_hr_late))  # toy: event-weighted hazard ratio
print(f"Toy: year 1 {toy_hr_y1:.3f}, later {toy_hr_late:.3f}, trial HR {toy_hr:.3f}")  # toy result

# %%
show_source("src_ctt2010_webfig1_by_year.png", "CTT Collaboration. Lancet 2010;376:1670-81, web appendix, Webfigure 1 "
            "(effects on major vascular events per mmol/L reduction in LDL cholesterol, by year), page 4. Peer-reviewed.")  # screenshot
CTT = pd.read_csv(io.StringIO("""event_type,y0_1,y1_2,y2_3,y3_4,y4_5,y5plus
major coronary event (CHD death or non-fatal MI),0.84,0.78,0.67,0.71,0.79,0.71
coronary revascularization,0.88,0.75,0.72,0.64,0.70,0.73
stroke,0.96,0.77,0.83,0.79,0.87,0.82
major vascular event,0.88,0.77,0.73,0.72,0.77,0.76
"""))  # rate ratio per 1 mmol/L LDL-C lowering by year since randomization: CTT 2010 web appendix, Webfigure 1, p.4 (observed)
MVE_LOW = np.array([0.84, 0.73, 0.69, 0.68, 0.72, 0.69])  # lower 95% limits for major vascular events, same figure
MVE_HIGH = np.array([0.93, 0.82, 0.78, 0.77, 0.83, 0.85])  # upper 95% limits for major vascular events, same figure
display(CTT)  # show the table
YEARS = ["y0_1", "y1_2", "y2_3", "y3_4", "y4_5", "y5plus"]  # the six year columns
BETA = {key: np.log(CTT.loc[i, YEARS].values.astype(float)) for i, key in enumerate(["mce", "rev", "stroke", "mve"])}  # log RR per mmol/L by year
BETA_V01 = {key: np.r_[b[0], np.repeat(b[1], 5)] for key, b in BETA.items()}  # v01 shortcut: year 1-2 value for all later years


def ctt_beta(kind, lag=True, table="by_year"):
    """Log rate ratio per mmol/L for event type `kind` in follow-up years 0-1 ... 5+ (array of 6).

    lag=False gives year 0-1 the year 1-2 value; table="v01" uses the year 1-2 value for all later years."""
    b = (BETA if table == "by_year" else BETA_V01)[kind].copy()  # the chosen table
    if not lag:  # no lag: year 1 like year 2
        b[0] = b[1]  # replace the year-1 value
    return b  # six values


def event_year_weights(T):
    """Share of a trial's events in follow-up years 0-1 ... 5+ for median follow-up T years.

    Assumes follow-up spread evenly from 0.5 T to 1.5 T and a constant event rate (modelling choice)."""
    F = np.linspace(0.5 * T, 1.5 * T, 2001)  # possible follow-up times
    expo = [np.mean(np.clip(F - y, 0, 1)) for y in range(5)] + [np.mean(np.clip(F - 5, 0, None))]  # person-time in each year
    return np.array(expo) / np.sum(expo)  # shares that add to 1

# %%
fig, ax = plt.subplots()  # one chart
xpos = np.arange(6)  # one position per follow-up year
ax.vlines(xpos, MVE_LOW, MVE_HIGH, color=TEXT, lw=0.9)  # thin line = 95% CI, major vascular events
ax.plot(xpos, CTT.loc[3, YEARS].values.astype(float), "o", color=TEXT, ms=5.5)  # dot = major vascular events
for i, (marker, name) in enumerate([("s", "Major coronary event"), ("^", "Coronary revascularization"), ("v", "Stroke")]):  # event types
    vals = CTT.loc[i, YEARS].values.astype(float)  # this type's rate ratios
    ax.plot(xpos + 0.15 * (i - 1) + 0.3, vals, marker, mfc="white", mec=NOTE, ms=4, ls="none")  # open marker, set to the right of the dot
    ax.text(5.55, vals[-1], name, color=NOTE, fontsize=7, va="center")  # direct label at the right
ax.text(5.55, MVE_LOW[-1] - 0.035, "Major vascular event\n(dot, 95% CI)", color=TEXT, fontsize=7, va="center")  # label
ax.axhline(0.78, color=GOLD, ls="--", lw=0.8)  # all years together
ax.text(-0.35, 0.786, "All years together: 0.78", color=GOLD, fontsize=7.5)  # its label
ax.axhline(1.0, color=NOTE, lw=0.6)  # no-effect line
ax.set_xticks(xpos, ["0-1", "1-2", "2-3", "3-4", "4-5", "5+"])  # year labels
ax.set_xlim(-0.4, 7.3)  # x range, room for labels
ax.set_ylim(0.6, 1.02)  # y range
ax.set_xlabel("Year since randomization")  # x axis
ax.set_ylabel("Rate ratio per 1 mmol/L lower LDL-C")  # y axis
show_plot("ctt_lag",
          "LDL-C lowering cuts events less in year 1 than in later years, and the later benefit does not fade. Black dots: "
          "CTT 2010 rate ratio per 1 mmol/L lower LDL-C for major vascular events in each year since randomization, with "
          "95% confidence intervals (thin lines). Open grey markers: major coronary events (squares), coronary "
          "revascularization (up-triangles) and stroke (down-triangles); their 99% intervals are not shown. Gold dashed "
          "line: all years together (0.78). n = 26 statin trials, about 170,000 patients. Observed.",
          "CTT Collaboration, Lancet 2010;376:1670-81, web appendix, Webfigure 1, page 4; Summary, page 1670.")  # save and caption

# %% [markdown]
# **What it shows.** In year 0-1 each mmol/L cut major vascular events by 12% (rate ratio 0.88); from year 1-2 on, by
# 23% to 28% (0.72 to 0.77), with no sign of fading up to year 5 and beyond (observed). Stroke responds later and less
# than coronary events: 0.96 in year 1, 0.77 to 0.87 later. Coronary revascularization responds most in years 2 to 5
# (0.64 to 0.73). v01 used the year 1-2 values for all later years; v02 uses each year's own value. The calibration in
# Section 5.3 uses the same table, so the delivery factor k absorbs part of the difference.

# %% [markdown]
# ### 5.3 How much of the CTT benefit do newer add-on drugs deliver?
#
# **What we do.** CTT comes from statins. We check five newer drugs added to statins: ezetimibe (IMPROVE-IT),
# evolocumab (FOURIER, VESALIUS-CV), alirocumab (ODYSSEY OUTCOMES) and bempedoic acid (CLEAR Outcomes). For each, we
# predict the hazard ratio from its LDL-C difference, its follow-up and the CTT values with the lag. We then compare
# with the observed hazard ratio. The **delivery factor** k is observed log HR divided by predicted log HR: k = 1 means
# the drug delivered the full statin-based benefit per mmol/L.
#
# **Toy example: a delivery factor.** CTT predicts HR 0.80 (log −0.223). The trial observes 0.85 (log −0.163).
# k = −0.163 / −0.223 = 0.73: the drug delivered 73% of the predicted log benefit.

# %%
print(f"Toy: k = ln(0.85) / ln(0.80) = {np.log(0.85) / np.log(0.80):.2f}")  # toy delivery factor

# %%
ADDON = pd.read_csv(io.StringIO("""trial|drug|ldl_diff_mgdl|ldl_note|fu_years|hr|low95|high95|endpoint|source
IMPROVE-IT|ezetimibe|15.8|time-weighted average over the trial|6.0|0.928|0.88|0.98|CHD death, MI, stroke or coronary revascularization >=30 days|Cannon CP et al. NEJM 2015;372:2387-97, abstract p.2387 and Table 2 p.2393
FOURIER|evolocumab|56|at 48 weeks|2.2|0.83|0.77|0.90|CTTC composite: coronary death, MI, stroke or coronary revascularization|Sabatine MS et al. NEJM 2017;376:1713-22, abstract p.1713 and Table 2 p.1718
ODYSSEY OUTCOMES|alirocumab|46|time average of 53 (4 months), 48 (12 months), 37 (48 months)|2.8|0.85|0.78|0.93|CHD death, MI, ischaemic stroke or unstable angina|Schwartz GG et al. NEJM 2018;379:2097-107, p.2102 and Table 2 p.2103
CLEAR Outcomes|bempedoic acid|22.0|time-averaged over the trial|3.38|0.87|0.79|0.96|CV death, MI, stroke or coronary revascularization|Nissen SE et al. NEJM 2023;388:1353-64, abstract p.1353 and Results
VESALIUS-CV|evolocumab|63|at 48 weeks (lipid substudy)|4.6|0.81|0.73|0.89|CHD death, MI, ischaemic stroke or ischaemia-driven arterial revascularization|Bohula EA et al. NEJM 2026;394:117-28, abstract p.117 and p.120
"""), sep="|")  # observed inputs; ODYSSEY's 46 mg/dL is the time average computed below
ody_t, ody_d = np.array([0, 1 / 3, 1, 2.8]), np.array([53, 53, 48, 48 - (48 - 37) * (1.8 / 3)])  # ODYSSEY ITT differences, linear between visits
ADDON.loc[ADDON.trial == "ODYSSEY OUTCOMES", "ldl_diff_mgdl"] = round(float(np.trapezoid(ody_d, ody_t) / 2.8))  # time average, mg/dL
ADDON["ldl_diff_mmol"] = ADDON.ldl_diff_mgdl / MGDL_PER_MMOL  # LDL-C difference, mmol/L


def predict_lhr(dmmol, T, kind="mve", lag=True, table="by_year"):
    """CTT-predicted log HR for a steady LDL-C lowering dmmol (mmol/L) in a trial with median follow-up T years."""
    return dmmol * np.sum(event_year_weights(T) * ctt_beta(kind, lag, table))  # event-weighted sum over the years


def calibrate_k(lag=True, table="by_year"):
    """Delivery factor k from the five add-on trials, for a given CTT table and lag.

    Returns per-trial predictions and k, the random-effects mean, its standard error, the plain spread (SD), Q and tau^2."""
    pred = np.array([predict_lhr(d, T, "mve", lag, table) for d, T in zip(ADDON.ldl_diff_mmol, ADDON.fu_years)])  # predicted log HRs
    obs = np.log(ADDON.hr.values)  # observed log HRs
    se = (np.log(ADDON.high95.values) - np.log(ADDON.low95.values)) / (2 * 1.96)  # their standard errors, from the 95% CIs
    k, se_k = obs / pred, se / np.abs(pred)  # delivery factor of each trial and its standard error
    w = 1 / se_k ** 2  # inverse-variance weights
    k_fixed = np.sum(w * k) / np.sum(w)  # pooled delivery factor (fixed effect)
    q = np.sum(w * (k - k_fixed) ** 2)  # heterogeneity statistic
    tau2 = max(0.0, (q - (len(k) - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))  # between-trial variance (DerSimonian-Laird)
    w_re = 1 / (se_k ** 2 + tau2)  # random-effects weights
    return dict(pred=pred, k=k, mean=float(np.sum(w_re * k) / np.sum(w_re)), se=float(np.sqrt(1 / np.sum(w_re))),
                sd=float(np.std(k, ddof=1)), q=float(q), tau2=float(tau2))  # results


CAL = calibrate_k()  # main calibration: CTT values by year, with the lag
ADDON["pred_lhr"], ADDON["k"] = CAL["pred"], CAL["k"]  # per-trial prediction and delivery factor
K_MEAN, K_SE, K_SD, Q, TAU2 = CAL["mean"], CAL["se"], CAL["sd"], CAL["q"], CAL["tau2"]  # random-effects mean, its SE, plain SD, Q, tau^2
CAL_V01 = calibrate_k(table="v01")  # the same calibration with v01's CTT shortcut, for comparison
K_V01 = CAL_V01["mean"]  # its mean k
print(f"k with v01's CTT shortcut (later years = year 1-2): {K_V01:.2f}")  # print
show_cols = ["trial", "ldl_diff_mgdl", "fu_years", "hr", "low95", "high95", "pred_lhr", "k"]  # columns to show
display(ADDON[show_cols].assign(pred_hr=np.exp(ADDON.pred_lhr)).round(3))  # show the table
print(f"Delivery factor k: mean {K_MEAN:.2f} (standard error {K_SE:.2f}), spread of the five trials (SD) {K_SD:.2f}; "
      f"heterogeneity Q = {Q:.1f} on 4 degrees of freedom, between-trial variance {TAU2:.3f}")  # print
check("k_mean", K_MEAN, 0.59, 0.01)  # quoted below
check("k_sd", K_SD, 0.20, 0.01)  # quoted below
check("k_min", ADDON.k.min(), 0.51, 0.005)  # quoted below
check("k_max", ADDON.k.max(), 1.01, 0.005)  # quoted below
check("k_se", K_SE, 0.07, 0.005)  # quoted below
check("k_v01", K_V01, 0.64, 0.005)  # quoted below
check("Q", Q, 2.0, 0.05)  # quoted below

# %%
show_source("src_improveit_ldl.png", "Cannon CP et al. Ezetimibe added to statin therapy after acute coronary syndromes "
            "(IMPROVE-IT). N Engl J Med 2015;372:2387-97, abstract (Results), page 2387. Peer-reviewed.")  # screenshot
show_source("src_fourier_ldl.png", "Sabatine MS et al. FOURIER. N Engl J Med 2017;376:1713-22, abstract (Results), "
            "page 1713. Peer-reviewed.")  # screenshot
show_source("src_odyssey_ldl.png", "Schwartz GG et al. Alirocumab and cardiovascular outcomes after acute coronary "
            "syndrome (ODYSSEY OUTCOMES). N Engl J Med 2018;379:2097-107, Results, page 2102. Peer-reviewed.")  # screenshot
show_source("src_clear_abstract.png", "Nissen SE et al. Bempedoic acid and cardiovascular outcomes in statin-intolerant "
            "patients (CLEAR Outcomes). N Engl J Med 2023;388:1353-64, abstract (Results), page 1353. Peer-reviewed. "
            "The time-averaged difference of 22.0 mg/dL is in the Results section.")  # screenshot
show_source("src_vesalius_abstract.png", "Bohula EA et al. VESALIUS-CV. N Engl J Med 2026;394:117-28, abstract "
            "(Results), page 117. Peer-reviewed.")  # screenshot

# %%
fig, ax = plt.subplots()  # one chart
ypos = np.arange(len(ADDON))[::-1]  # one row per trial, top to bottom
ax.hlines(ypos, ADDON.low95, ADDON.high95, color=TEXT, lw=0.9)  # thin line = observed 95% CI
ax.plot(ADDON.hr, ypos, "o", color=TEXT, ms=5)  # dot = observed HR
ax.plot(np.exp(ADDON.pred_lhr), ypos, "D", mfc="white", mec=GOLD, mew=1.5, ms=5.5)  # open diamond = CTT prediction
for y, row in zip(ypos, ADDON.itertuples()):  # labels
    ax.text(1.005, y, f"{row.trial} ({row.ldl_diff_mgdl:.0f} mg/dL, {row.fu_years} y): k = {row.k:.2f}", va="center", fontsize=8)  # direct label
ax.axvline(1.0, color=NOTE, ls="--", lw=0.8)  # no-effect line
ax.text(1.0, len(ADDON) - 0.35, "No effect", color=NOTE, fontsize=7.5, ha="center")  # its label
ax.set_yticks([])  # no y ticks
ax.set_xlim(0.6, 1.25)  # x range with room for labels
ax.set_ylim(-0.7, len(ADDON) - 0.2)  # y range
ax.set_xlabel("Hazard ratio (drug against placebo or control)")  # x axis
show_plot("addon_calibration",
          f"Newer add-on drugs delivered about {K_MEAN:.0%} of the statin-based benefit predicted for their LDL-C lowering. "
          "Black dots are observed hazard ratios with 95% confidence intervals (thin lines). Open gold diamonds are the "
          "CTT predictions from each trial's LDL-C difference, follow-up and the year-1 lag. k is observed log HR over "
          "predicted log HR. n = five trials (18,144 + 27,564 + 18,924 + 13,970 + 12,257 patients). Observed HRs; "
          "predictions modelled. FOURIER's and VESALIUS-CV's LDL-C differences are at 48 weeks and overstate the "
          "average over the trial, which pulls their k down.",
          "IMPROVE-IT, FOURIER, ODYSSEY OUTCOMES, CLEAR Outcomes and VESALIUS-CV papers (pages in the table above); "
          "CTT 2010 web appendix, Webfigure 1.")  # save and caption

# %% [markdown]
# **What it shows.** The five drugs delivered on average k = 0.59 of the CTT-predicted log benefit (modelled;
# standard error 0.07). The five values (0.51 to 1.01) differ no more than chance alone would make them (heterogeneity
# Q = 2.0 on 4 degrees of freedom), so the formal between-drug variance is zero. Obicetrapib is a new drug class, so we
# use the plain spread of the five values, 0.20, as the spread for a new drug (modelling choice). Part of the
# shortfall is measurement: two trials report LDL-C at 48 weeks, which is larger than the average over the trial.
# Each world draws k from a Normal distribution with mean 0.59 and standard deviation 0.20, cut at 0. With v01's
# shortcut (all later years at the year 1-2 value), the same calibration gives 0.64: the full table predicts more
# benefit in years 2 to 5, so the trials delivered a smaller share of it. Because k and the forecast use the same
# table, most of the table change cancels out.
#
# ### 5.4 The check against the CETP-inhibitor trials
#
# **What we do.** We run the same calculation for the two CETP inhibitors that lowered LDL-C in outcome trials,
# anacetrapib (REVEAL) and evacetrapib (ACCELERATE). We then run it for the other two: torcetrapib (ILLUMINATE) lowered
# LDL-C but raised blood pressure and aldosterone, an off-target harm; dalcetrapib (dal-OUTCOMES) hardly lowered LDL-C.
# For these two the lipid calculation is a check of the model's "no lipid benefit" and "off-target harm" logic.

# %%
show_source("src_reveal_fig2.png", "HPS3/TIMI55-REVEAL Collaborative Group. Effects of anacetrapib in patients with "
            "atherosclerotic vascular disease (REVEAL). N Engl J Med 2017;377:1217-27, Figure 2, page 1224. Peer-reviewed.")  # screenshot
show_source("src_reveal_abstract.png", "REVEAL. N Engl J Med 2017;377:1217-27, abstract (Results), page 1217. Peer-reviewed.")  # screenshot
show_source("src_accelerate_tab2.png", "Lincoff AM et al. Evacetrapib and cardiovascular outcomes in high-risk vascular "
            "disease (ACCELERATE). N Engl J Med 2017;376:1933-42, Table 2, page 1939. Peer-reviewed.")  # screenshot
show_source("src_deck_cetp_trials.png", "NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 15 "
            "(prior CETP inhibitor outcome trials). Company statement.")  # screenshot

# %%
CETP = pd.read_csv(io.StringIO("""trial|drug|lipid_fall_mgdl_low|lipid_fall_mgdl_high|fu_years|hr|low95|high95|status
REVEAL|anacetrapib|17|17|4.1|0.93|0.88|0.99|peer-reviewed: non-HDL-C 17 mg/dL lower at the midpoint; HR for major vascular events (Figure 2)
ACCELERATE|evacetrapib|15.6|30.1|2.17|1.01|0.91|1.11|peer-reviewed: LDL-C -31.1% vs +6.0% and apoB -15.5% vs +3.8% at 3 months (Table 2) on a baseline of 81.1 mg/dL
"""), sep="|")  # REVEAL and ACCELERATE (observed); ACCELERATE low end = apoB reading, high end = LDL-C (direct assay) at face value
acc_ldl_pp = 31.1 + 6.0  # ACCELERATE placebo-adjusted LDL-C fall, percentage points (Table 2)
acc_apob_pp = 15.5 + 3.8  # ACCELERATE placebo-adjusted apoB fall, percentage points (Table 2)
check("acc_ldl_mgdl", 81.1 * acc_ldl_pp / 100, 30.1, 0.05)  # high end, mg/dL
check("acc_apob_equiv", 81.1 * acc_ldl_pp / 100 * (acc_apob_pp / acc_ldl_pp) / APOB_RATIO_REF, 19.6, 0.1)  # apoB-equivalent, mg/dL
CETP.loc[CETP.trial == "ACCELERATE", "lipid_fall_mgdl_low"] = round(81.1 * acc_apob_pp / 100 / APOB_RATIO_REF, 1)  # apoB reading in LDL-C-equivalent mg/dL
for col in ("low", "high"):  # predicted HR at both ends of the lipid reading
    dm = CETP[f"lipid_fall_mgdl_{col}"] / MGDL_PER_MMOL  # mmol/L
    CETP[f"pred_hr_{col}"] = [np.exp(K_MEAN * predict_lhr(d, T)) for d, T in zip(dm, CETP.fu_years)]  # prediction with k
display(CETP[["trial", "lipid_fall_mgdl_low", "lipid_fall_mgdl_high", "fu_years", "hr", "low95", "high95",
              "pred_hr_low", "pred_hr_high"]].round(3))  # show the check
REVEAL_PRED = float(CETP.pred_hr_low[0])  # REVEAL predicted HR
check("reveal_pred", REVEAL_PRED, 0.94, 0.005)  # quoted below
check("accelerate_pred_low", CETP.pred_hr_high[1], 0.91, 0.005)  # quoted below (LDL-C reading, larger fall)
check("accelerate_pred_high", CETP.pred_hr_low[1], 0.94, 0.005)  # quoted below (apoB reading, smaller fall)

# %%
show_source("src_illuminate_abstract.png", "Barter PJ et al. Effects of torcetrapib in patients at high risk for "
            "coronary events (ILLUMINATE). N Engl J Med 2007;357:2109-22, abstract (Results), page 2109. Peer-reviewed.")  # screenshot
show_source("src_illuminate_tab3.png", "ILLUMINATE. N Engl J Med 2007;357:2109-22, Table 3 (top rows), page 2117. Peer-reviewed.")  # screenshot
show_source("src_dal_abstract.png", "Schwartz GG et al. Effects of dalcetrapib in patients with a recent acute coronary "
            "syndrome (dal-OUTCOMES). N Engl J Med 2012;367:2089-99, abstract (Results), page 2089. Peer-reviewed.")  # screenshot
CETP_OTHER = pd.read_csv(io.StringIO("""trial|drug|ldl_fall_mgdl|fu_years|hr|low95|high95|off_target|source
ILLUMINATE|torcetrapib|22.4|1.51|1.25|1.09|1.44|systolic BP +5.4 mm Hg (placebo +0.9), aldosterone up|NEJM 2007;357:2109-22: LDL-C -21.5 vs +0.9 mg/dL at 12 months (Table 2 p.2114); median follow-up 550 days (p.2116); HR Table 3 p.2117
dal-OUTCOMES|dalcetrapib|0.0|2.58|1.04|0.93|1.16|systolic BP +0.6 mm Hg; CRP +18%|NEJM 2012;367:2089-99: 'minimal effect on LDL cholesterol' (abstract; Figure 1B p.2094); median follow-up 31 months; HR abstract p.2089
"""), sep="|")  # the other two CETP-inhibitor outcome trials (observed)
CETP_OTHER["pred_hr"] = [np.exp(K_MEAN * predict_lhr(d / MGDL_PER_MMOL, T)) for d, T in zip(CETP_OTHER.ldl_fall_mgdl, CETP_OTHER.fu_years)]  # lipid-only prediction
CETP_OTHER["gap_log"] = np.log(CETP_OTHER.hr) - np.log(CETP_OTHER.pred_hr)  # observed minus predicted, log scale
display(CETP_OTHER[["trial", "ldl_fall_mgdl", "fu_years", "hr", "low95", "high95", "pred_hr", "off_target"]].round(3))  # show it
check("illum_pred", CETP_OTHER.pred_hr[0], 0.94, 0.005)  # quoted below
check("illum_excess", np.exp(CETP_OTHER.gap_log[0]), 1.33, 0.005)  # quoted below
check("dal_pred", CETP_OTHER.pred_hr[1], 1.00, 0.005)  # quoted below

# %% [markdown]
# **What it shows.** For REVEAL, the model predicts HR 0.94 for a 17 mg/dL non-HDL-C fall over 4.1 years
# (modelled); REVEAL observed 0.93 (95% CI 0.88-0.99) for major vascular events. The check passes. For ACCELERATE, the
# model predicts 0.91 to 0.94 (LDL-C to apoB reading); the trial observed 1.01 (0.91-1.11) and stopped early for
# futility at 26 months. The prediction sits inside ACCELERATE's confidence interval, so the trial does not refute the
# model, but it is the one result that points toward a smaller class effect.
#
# For the other two trials, the same calculation predicts HR 1.00 for dal-OUTCOMES (no LDL-C change) and 0.94 for
# ILLUMINATE (22.4 mg/dL lower LDL-C over a median of 1.5 years). dal-OUTCOMES observed 1.04 (0.93-1.16) and was stopped
# for futility at 71% of its planned events: no lipid change, no benefit, as the model says. ILLUMINATE observed 1.25
# (1.09-1.44), a hazard 1.33 times the lipid prediction, with higher blood pressure and aldosterone on torcetrapib: an
# off-target harm that the lipid calculation cannot see. The model keeps a 10% chance that obicetrapib has no benefit
# at all (modelling choice for unknown off-target effects); it does not model a harm like torcetrapib's.
#
# ### 5.5 What BROADWAY's own MACE result adds
#
# **What we do.** BROADWAY counted MACE-4 events as an exploratory endpoint over one year: 70 of 1,686 patients on
# obicetrapib (4.2%) and 44 of 844 on placebo (5.2%), HR 0.79 (95% CI 0.54-1.15). This is evidence about obicetrapib
# itself, but it is noisy (114 events). We use it to **reweight** the simulated worlds: each world predicts BROADWAY's
# 1-year HR from its own inputs (k, lipid worth, BROADWAY's year-1 LDL-C fall and baseline of 98 mg/dL, the year-1 CTT
# values). Worlds whose prediction sits close to 0.79 get more weight. The weight is the Normal likelihood of the
# observed log HR, with its standard error of 0.19.
#
# **Toy example: updating on one noisy result.** Two worlds are equally likely before the data: A has HR 0.95, B has
# HR 0.85. A trial observes 0.79 with a standard error of 0.19 on the log scale. The likelihood of the observation is
# 0.25 in world A and 0.37 in world B (Normal density at the distance in standard errors). After the data, world B
# has weight 0.37 / (0.25 + 0.37) = 60%. A noisy result moves the weights, but not far.

# %%
toy_like = {hr: stats.norm.pdf((np.log(0.79) - np.log(hr)) / 0.19) for hr in (0.95, 0.85)}  # toy: likelihood in each world
print(f"Toy: likelihood A {toy_like[0.95]:.2f}, B {toy_like[0.85]:.2f}; weight of B after the data "
      f"{toy_like[0.85] / (toy_like[0.95] + toy_like[0.85]):.0%}")  # toy result
show_source("src_deck_broadway_components.png", "NewAmsterdam Pharma, investor presentation as of 4 November 2026, "
            "slide 21 (BROADWAY MACE components). Company statement; the 4.2%, 5.2% and HR 0.79 also appear in the "
            "NEJM paper, page 59 (Section 6 screenshot).")  # screenshot
LHR_BW_OBS = np.log(0.79)  # BROADWAY observed MACE-4 log HR (NEJM 2025, p.59; observed, exploratory)
SE_BW = (np.log(1.15) - np.log(0.54)) / (2 * 1.96)  # its standard error from the 95% CI
BW_BASE_MMOL = 98.2 / MGDL_PER_MMOL  # BROADWAY baseline LDL-C, mmol/L (Table 1: 98.1 and 98.4 mg/dL)
print(f"BROADWAY: log HR {LHR_BW_OBS:.3f}, standard error {SE_BW:.3f}")  # print
check("se_bw", SE_BW, 0.19, 0.005)  # quoted above
show_source("src_invday_slide89_landmark.png", "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 89 (BROADWAY "
            "MACE-4 Kaplan-Meier curve and landmark analysis at 6 months). Company statement; post hoc.")  # screenshot

# %% [markdown]
# **A check on the lag in BROADWAY itself.** The company split the same BROADWAY MACE-4 data at 6 months (Investor Day,
# slide 89): HR 0.98 (95% CI 0.55-1.72) in months 0-6 and 0.66 (0.40-1.10) in months 6-12 (company statement, post
# hoc). No early benefit and a later one is the pattern the CTT lag predicts. Both intervals are wide, so the model does
# not use the split; it uses only the 1-year HR.

# %% [markdown]
# ### 5.6 MACE-3 against MACE-4: what six outcome trials show
#
# **What we do.** We need MACE-3's effect relative to MACE-4's. CTT gives rate ratios by event type, but building MACE-3
# from them makes MACE-3 slightly weaker than MACE-4 (revascularization has the largest late CTT effect). The outcome
# trials themselves show the opposite. We type in, from six papers, the hazard ratio for a 3-point composite (hard
# events) and for a wider 4- or 5-point composite (with revascularization) in the same trial. For each trial we compute
# the **log ratio** r = ln(HR, 3-point) / ln(HR, 4-point): how much larger the 3-point effect is on the log scale.
# ACCELERATE's 4-point HR (1.01) is above 1, so its ratio has no meaning; we keep it in the table and in a pooled check.
#
# **Toy example: a log ratio.** A drug has a MACE-4 HR of 0.85 (log −0.163). If MACE-3's log effect is 1.23 times as
# large, MACE-3's HR is exp(1.23 × −0.163) = 0.82. The gap is 0.03.

# %%
toy_hr3 = np.exp(1.23 * np.log(0.85))  # toy: MACE-3 HR from a log ratio of 1.23
print(f"Toy: MACE-3 HR = exp(1.23 x ln 0.85) = {toy_hr3:.3f}; gap {0.85 - toy_hr3:.3f}")  # toy result
PAIRS = pd.read_csv(io.StringIO("""trial|hr3|hr4|three_point|wider_composite|source
FOURIER|0.80|0.83|CV death, MI or stroke|coronary death, MI, stroke or coronary revascularization (CTTC)|NEJM 2017;376:1713-22, Table 2 p.1718
VESALIUS-CV|0.75|0.81|CHD death, MI or ischaemic stroke|3-point plus ischaemia-driven arterial revascularization|NEJM 2026;394:117-28, abstract p.117
CLEAR Outcomes|0.85|0.87|CV death, non-fatal stroke or non-fatal MI|CV death, MI, stroke or coronary revascularization|NEJM 2023;388:1353-64, abstract p.1353
IMPROVE-IT|0.90|0.928|CV death, MI or stroke|CHD death, MI, stroke or coronary revascularization >=30 days|NEJM 2015;372:2387-97, Table 2 p.2393
REVEAL|0.93|0.93|coronary death, MI or presumed ischaemic stroke|major coronary event or presumed ischaemic stroke|NEJM 2017;377:1217-27, Figure 2 p.1224
ACCELERATE|0.97|1.01|CV death, MI or stroke|CV death, MI, stroke, unstable angina or coronary revascularization|NEJM 2017;376:1933-42, Table 2 p.1939
"""), sep="|")  # control-adjusted hazard ratios in the same trial (observed)
PAIRS["gap"] = PAIRS.hr4 - PAIRS.hr3  # 4-point HR minus 3-point HR
PAIRS["log_ratio"] = np.where(PAIRS.hr4 < 1, np.log(PAIRS.hr3) / np.log(PAIRS.hr4), np.nan)  # r; undefined if the 4-point HR is 1 or more
display(PAIRS[["trial", "hr3", "hr4", "gap", "log_ratio"]].round(3))  # show the table
R3_MEAN = float(PAIRS.log_ratio.mean())  # mean log ratio over the five trials with a defined ratio
R3_SD = float(PAIRS.log_ratio.std(ddof=1))  # spread of the five ratios
R3_POOLED = float(np.log(PAIRS.hr3).sum() / np.log(PAIRS.hr4).sum())  # pooled ratio over all six trials (check)
GAP_MEAN = float(PAIRS.gap.mean())  # mean HR gap, six trials
print(f"Log ratio r: mean {R3_MEAN:.2f}, spread (SD) {R3_SD:.2f}; pooled over six trials {R3_POOLED:.2f}; mean HR gap {GAP_MEAN:.3f}")  # print
check("r3_mean", R3_MEAN, 1.23, 0.005)  # quoted below
check("r3_sd", R3_SD, 0.165, 0.002)  # quoted below (0.16 rounded)
check("broadway_hard_counts", 5 + 8 + 11 + 20 + 5 + 14, 63, 0)  # CHD death, non-fatal MI and stroke counts, both arms (slide 21); quoted below
check("r3_pooled", R3_POOLED, 1.31, 0.005)  # quoted below
check("gap_mean", GAP_MEAN, 0.03, 0.002)  # quoted below

# %% [markdown]
# **What it shows.** In all six trials the 3-point HR was equal to or below the wider composite's: the gap ran from
# 0 (REVEAL) to 0.06 (VESALIUS-CV), 0.03 on average. On the log scale, the 3-point effect was on average 1.23 times the
# wider one (spread 0.16 across five trials; 1.31 pooled over all six). Each world draws r from a Normal distribution
# with mean 1.23 and standard deviation 0.16, and sets MACE-3's log HR to r × MACE-4's. This replaces v01's event-type
# construction of MACE-3. Against it stands BROADWAY's first year: management gave a MACE-3 HR of 0.95 against 0.79 for
# MACE-4 (transcript of 30 November 2026), on only 63 hard-event counts in both arms (slide 21); most of the early benefit
# was in revascularization.
# The model treats this as noise of a small sample; Section 11 shows the v01 construction as a sensitivity.
#
# ### 5.7 The hazard ratio in PREVAIL
#
# **How the numbers here are made.** In each simulated world, the log hazard ratio of each event type in follow-up
# year y is k × (LDL-C fall in year y, mmol/L) × (lipid worth) × ln(CTT rate ratio for that type and year). The
# PREVAIL MACE-4 hazard ratio is the event-weighted average over the follow-up years of the interim (or final) events,
# from Section 2, and over its event types: coronary events and stroke (68% and 32% of the hard events, REVEAL's split)
# and revascularization; the hard events make up 50% to 65% of MACE-4 events in each world (modelling choice; Section 6
# shows the trial evidence). MACE-3's log hazard ratio is r × MACE-4's (Section 5.6).
#
# The distribution of the hazard ratios comes out of the full forecast in Section 9. Figure 10 there shows it.
# BROADWAY's weighting (5.5) raises the chance that the drug works from 90% to 92.2% and the mean k from 0.59 to
# 0.61 (computed in Section 9).
#
# **What would change this view.** Long-term lipid data from PREVAIL; evidence that apoB, not LDL-C, measures
# obicetrapib's benefit (or the reverse); a CETP class result such as an Lp(a) or apoB analysis of REVEAL.
#
# **What Section 5 showed.** Obicetrapib lowers LDL-C by about 31.5% in year 1 and 24-30% later, but apoB by only
# 0.57 times as much, and genetic evidence says the benefit follows apoB. CTT predicts little benefit in year 1 and
# more later. Newer add-on drugs delivered about 59% of the CTT benefit; the same method predicts REVEAL's result well. BROADWAY's own noisy MACE result shifts the weights a
# little toward a working drug. In six outcome trials, the 3-point effect was 1.23 times the wider composite's on the
# log scale, so MACE-3's effect is set a little stronger than MACE-4's. Section 9 turns these inputs into hazard ratios.

# %% [markdown]
# ## Section 6. Event rates: PREVAIL against other outcome trials
#
# **The question.** How do placebo event rates in recent outcome trials relate to their baseline LDL-C, and what can
# PREVAIL's blinded (pooled) rate tell us?
#
# **Why it matters.** The company says PREVAIL's blinded rates are lower than in other trials and suggests a drug
# effect. This section puts the numbers side by side and shows what the blinded rate can and cannot tell.
#
# **What we do.** We type in, from each paper, the control arm's baseline LDL-C, follow-up and event counts for a
# 3-point and a 4-point composite. We convert counts to events per 100 patient-years: where the paper gives a
# Kaplan-Meier percentage at a fixed time t, rate = −ln(1 − percentage) / t; otherwise rate = events / (patients ×
# median follow-up). The second formula is approximate because patients do not all have the median follow-up.
#
# **Toy example: converting a count to a rate.** 1,000 placebo patients, median follow-up 3 years, 120 events:
# 120 / (1,000 × 3) = 4.0 events per 100 patient-years.

# %%
print(f"Toy: 120 / (1000 x 3) = {120 / (1000 * 3) * 100:.1f} events per 100 patient-years")  # toy rate

# %%
CVOT = pd.read_csv(io.StringIO("""trial|year|drug|control_n|baseline_ldl_mgdl|ldl_stat|fu_years|mace3_def|mace3_n|mace3_pct|mace3_km_years|mace4_def|mace4_n|mace4_pct|mace4_km_years|primary_hr|source
IMPROVE-IT|2015|ezetimibe|9077|93.8|mean|6.0|CV death, MI or stroke|1704|22.2|7|CHD death, MI, stroke or coronary revascularization >=30 days|2685|34.0|7|0.936|NEJM 2015;372:2387-97, Table 1 p.2390, Table 2 p.2393
FOURIER|2017|evolocumab|13780|92|median|2.2|CV death, MI or stroke|1013|7.4||coronary death, MI, stroke or coronary revascularization (CTTC)|1512|11.0||0.85|NEJM 2017;376:1713-22, abstract p.1713, Table 2 p.1718
REVEAL|2017|anacetrapib|15224|61|mean|4.1|coronary death, MI or presumed ischaemic stroke|1483|9.7||major coronary event or presumed ischaemic stroke|2214|14.5||0.91|NEJM 2017;377:1217-27, abstract p.1217, Figure 2 p.1224
ACCELERATE|2017|evacetrapib|6054|81.1|mean|2.17|CV death, MI or stroke|453|7.5||CV death, MI, stroke, unstable angina or coronary revascularization|776|12.8||1.01|NEJM 2017;376:1933-42, Table 1 p.1937, Table 2 p.1939
ODYSSEY OUTCOMES|2018|alirocumab|9462|92|mean|2.8|CHD death, MI, ischaemic stroke or unstable angina (primary)|1052|11.1||not reported||||0.85|NEJM 2018;379:2097-107, p.2102, Table 2 p.2103
REDUCE-IT|2019|icosapent ethyl|4090|76.0|median|4.9|CV death, non-fatal MI or non-fatal stroke||14.8||CV death, MI, stroke, coronary revascularization or unstable angina||22.0||0.75|NEJM 2019;380:11-22, abstract p.11, Table 1
CLEAR Outcomes|2023|bempedoic acid|6978|139.0|mean|3.38|CV death, non-fatal MI or non-fatal stroke|663|9.5||CV death, MI, stroke or coronary revascularization (primary)|927|13.3||0.87|NEJM 2023;388:1353-64, abstract p.1353
VESALIUS-CV|2026|evolocumab|6128|122|median|4.6|CHD death, MI or ischaemic stroke|443|8.0|5|3-point plus ischaemia-driven arterial revascularization|907|16.2|5|0.75|NEJM 2026;394:117-28, abstract p.117, Results p.120
BROADWAY|2025|obicetrapib|844|98.4|mean|1.0|not reported in the paper||||CHD death, MI, stroke or coronary revascularization (exploratory)|44|5.2|1|0.79|NEJM 2025;393:51-62, Table 1 p.55, Results p.59
"""), sep="|")  # control (placebo) arm values; observed. VESALIUS-CV's primary-endpoint HR is for 3-point MACE.


def rate_per_100py(n, pct, km_years, patients, fu):
    """Events per 100 patient-years: from a Kaplan-Meier percentage at km_years if given, else from counts."""
    if pd.notna(km_years):  # Kaplan-Meier percentage at a fixed time
        return -np.log(1 - pct / 100) / km_years * 100  # constant-rate conversion
    if pd.notna(pct):  # crude percentage over the median follow-up
        return pct / fu  # same as events / (patients x follow-up)
    return np.nan  # nothing reported


CVOT["mace3_rate"] = [rate_per_100py(r.mace3_n, r.mace3_pct, r.mace3_km_years, r.control_n, r.fu_years) for r in CVOT.itertuples()]  # 3-point rate
CVOT["mace4_rate"] = [rate_per_100py(r.mace4_n, r.mace4_pct, r.mace4_km_years, r.control_n, r.fu_years) for r in CVOT.itertuples()]  # 4-point rate
CVOT["mace3_share"] = CVOT.mace3_n / CVOT.mace4_n  # share of 4-point events that are 3-point events
TABLE6 = CVOT[["trial", "year", "drug", "control_n", "baseline_ldl_mgdl", "ldl_stat", "fu_years", "mace3_rate",
               "mace4_rate", "mace3_share", "primary_hr"]].copy()  # the table to show
TABLE6.columns = ["Trial", "Year", "Drug", "Control patients (n)", "Baseline LDL-C (mg/dL)", "LDL-C statistic",
                  "Median follow-up (years)", "Control 3-point rate (per 100 PY)", "Control 4-point rate (per 100 PY)",
                  "3-point share of 4-point events", "Primary HR"]  # headers with units
display(TABLE6.round(2))  # show the table
TABLE6.to_csv(OUT_DIR / "table_cvot_baseline_ldl_vs_placebo_rates.csv", index=False)  # save for the reader
check("fourier_mace3", float(CVOT.loc[CVOT.trial == "FOURIER", "mace3_rate"].iloc[0]), 3.36, 0.01)  # quoted below
check("cvot_patients", CVOT.control_n.sum(), 72000, 500)  # quoted in the Figure 6 legend (about 72,000)
check("vesalius_mace3", float(CVOT.loc[CVOT.trial == "VESALIUS-CV", "mace3_rate"].iloc[0]), 1.67, 0.01)  # quoted below
check("clear_mace3", float(CVOT.loc[CVOT.trial == "CLEAR Outcomes", "mace3_rate"].iloc[0]), 2.81, 0.01)  # quoted below
check("odyssey_rate", float(CVOT.loc[CVOT.trial == "ODYSSEY OUTCOMES", "mace3_rate"].iloc[0]), 4.0, 0.05)  # quoted below
check("broadway_rate", float(CVOT.loc[CVOT.trial == "BROADWAY", "mace4_rate"].iloc[0]), 5.3, 0.05)  # quoted below
check("share_min", CVOT.mace3_share.min(), 0.49, 0.005)  # quoted below
check("share_max", CVOT.mace3_share.max(), 0.72, 0.005)  # quoted below
r_ldl = CVOT.dropna(subset=["mace3_rate"])  # trials with a 3-point rate
CORR_LDL_RATE = float(np.corrcoef(r_ldl.baseline_ldl_mgdl, r_ldl.mace3_rate)[0, 1])  # correlation across trials
print(f"Correlation of baseline LDL-C with the control 3-point rate across {len(r_ldl)} trials: {CORR_LDL_RATE:.2f}")  # print
check("corr_ldl_rate", CORR_LDL_RATE, -0.26, 0.01)  # quoted below

# %% [markdown]
# The table lists, for nine recent lipid-lowering outcome trials, the control arm's baseline LDL-C and its event rates.
# Definitions differ: most 3-point composites count cardiovascular (CV) death and all strokes; PREVAIL's counts only
# CHD death and ischaemic stroke, as VESALIUS-CV and REVEAL do. Rates are per 100 patient-years (PY).

# %%
show_source("src_improveit_tab.png", "IMPROVE-IT. N Engl J Med 2015;372:2387-97, Table 2, page 2393. Peer-reviewed.")  # screenshot
show_source("src_improveit_baseline.png", "IMPROVE-IT. N Engl J Med 2015;372:2387-97, Table 1 (first row and LDL-C row), page 2390. Peer-reviewed.")  # screenshot
show_source("src_accelerate_baseline.png", "ACCELERATE. N Engl J Med 2017;376:1933-42, Table 1 (header and LDL-C row), page 1937. Peer-reviewed.")  # screenshot
show_source("src_odyssey_tab2.png", "ODYSSEY OUTCOMES. N Engl J Med 2018;379:2097-107, Table 2, page 2103. Peer-reviewed.")  # screenshot
show_source("src_reduceit_abstract.png", "Bhatt DL et al. Cardiovascular risk reduction with icosapent ethyl for "
            "hypertriglyceridemia (REDUCE-IT). N Engl J Med 2019;380:11-22, abstract (Results), page 11. Peer-reviewed. "
            "Median baseline LDL-C 76.0 mg/dL (placebo) is in Table 1.")  # screenshot
show_source("src_broadway_baseline.png", "BROADWAY. N Engl J Med 2025;393:51-62, Table 1 (header and lipid rows), page 55. Peer-reviewed.")  # screenshot
show_source("src_broadway_mace.png", "BROADWAY. N Engl J Med 2025;393:51-62, Results, page 59. Peer-reviewed.")  # screenshot

# %%
fig, ax = plt.subplots()  # one chart
LABEL_AT = {"IMPROVE-IT": (95.5, 6.2, "left"), "ACCELERATE": (79.5, 6.2, "right"), "FOURIER": (90.5, 5.0, "right"),
            "BROADWAY": (100.0, 5.6, "left"), "ODYSSEY OUTCOMES": (90.5, 3.96, "right"), "REVEAL": (63.0, 3.54, "left"),
            "REDUCE-IT": (78.0, 4.49, "left"), "CLEAR Outcomes": (141.0, 3.93, "left"), "VESALIUS-CV": (124.0, 3.53, "left")}  # label positions (x, y, alignment)
for r in CVOT.itertuples():  # one or two marks per trial
    if pd.notna(r.mace3_rate) and pd.notna(r.mace4_rate):  # both rates: join them
        ax.plot([r.baseline_ldl_mgdl] * 2, [r.mace3_rate, r.mace4_rate], color=PLUM, lw=0.6, alpha=0.6)  # thin joining line
    if pd.notna(r.mace3_rate):  # 3-point rate
        ax.plot(r.baseline_ldl_mgdl, r.mace3_rate, "o", color=PLUM, ms=6)  # filled plum = control 3-point rate
    if pd.notna(r.mace4_rate):  # 4-point rate
        ax.plot(r.baseline_ldl_mgdl, r.mace4_rate, "o", mfc="white", mec=PLUM, mew=1.3, ms=6)  # open plum = control 4-point rate
    lx, ly, ha = LABEL_AT[r.trial]  # label position
    ax.text(lx, ly, r.trial, fontsize=7.5, va="center", ha=ha, color=TEXT)  # direct label
ax.plot(103, LAMBDA1 * 100, "D", color=GOLD, ms=7)  # PREVAIL blinded year-1 MACE-4 rate, both arms pooled
ax.text(104.5, LAMBDA1 * 100 - 0.35, "PREVAIL year 1,\nblinded (both arms)", color=TEXT, fontsize=7.5)  # its label
ax.axvline(103, color=NOTE, ls="--", lw=0.8)  # PREVAIL baseline LDL-C
ax.text(103.5, 0.35, "PREVAIL baseline\n103 mg/dL", color=NOTE, fontsize=7.5)  # its label
ax.text(163, 0.35, "Filled dot: 3-point MACE\nOpen dot: 4-point MACE\n(one trial joined by a line)", color=NOTE, fontsize=7.5, ha="right")  # key
ax.set_xlim(55, 165)  # x range
ax.set_ylim(0, 6.6)  # y range
ax.set_xlabel("Baseline LDL-C in the trial (mg/dL; mean or median)")  # x axis
ax.set_ylabel("Control-arm event rate (per 100 patient-years)")  # y axis
show_plot("cvot_ldl_vs_rate",
          f"Across nine recent outcome trials, baseline LDL-C does not predict the control-arm event rate (correlation "
          f"{CORR_LDL_RATE:.2f} for 3-point rates). Filled plum dots: control-arm 3-point MACE rate; open plum dots: "
          "control-arm 4-point MACE rate (definitions differ by trial; see the table). The gold diamond is PREVAIL's "
          "blinded year-1 MACE-4 rate, both arms pooled (4.5 per 100 patient-years, read off a company chart). The "
          "dashed line is PREVAIL's blinded mean baseline LDL-C. Rates are computed from published counts or "
          "Kaplan-Meier percentages (approximate). n = 9 trials, 72,000 control patients in total.",
          "Trial papers listed in the table above; PREVAIL values from investor presentation 4 Nov 2026, slides 25-26.")  # save and caption

# %% [markdown]
# **What it shows (the table and Figure 6).** Control-arm 3-point rates range from 1.7 (VESALIUS-CV, patients without
# a prior MI or stroke) to 4.0 per 100 patient-years (ODYSSEY OUTCOMES, after an acute coronary syndrome; its composite
# includes unstable angina); FOURIER is 3.36 and
# CLEAR Outcomes 2.81 (computed from published counts). Across these trials, baseline LDL-C does not predict the event
# rate (correlation −0.26 across 8 trials). Population risk (recent heart attack, diabetes, prior events) matters more.
# The 3-point share of 4-point events runs from 0.49 (VESALIUS-CV) to 0.72 (CLEAR Outcomes); the model's 0.50-0.65
# reflects PREVAIL's narrower 3-point definition. PREVAIL's blinded year-1 MACE-4 rate, 4.5, sits below BROADWAY's
# placebo rate (5.3) and inside the range of 4-point rates of other trials.
#
# **Toy example: one blinded rate, two stories.** The pooled rate is the average of the two arms (1:1). If the pooled
# year-2 rate is 3.6, it could be placebo 3.6 and obicetrapib 3.6 (no effect), or placebo 4.5 and obicetrapib 2.7
# (HR 0.60). Both give (3.6 + 3.6) / 2 = (4.5 + 2.7) / 2 = 3.6. The blinded data cannot tell them apart.

# %%
print(f"Toy: (3.6 + 3.6)/2 = {(3.6 + 3.6) / 2:.1f}; (4.5 + 2.7)/2 = {(4.5 + 2.7) / 2:.1f}; HR = 2.7/4.5 = {2.7 / 4.5:.2f}")  # toy

# %% [markdown]
# **How the numbers here are made.** For a pooled rate R and a placebo rate P, the obicetrapib rate is 2R − P, so the
# hazard ratio implied by a pure drug-effect reading is (2R − P) / P. Figure 7 plots this for P equal to the year-1
# pooled rate (4.5) and for P = 4.0. The company did not give the year-2 pooled rate, only that it was "lower than
# expected".

# %%
fig, ax = plt.subplots()  # one chart
R = np.linspace(2.8, 4.6, 50)  # hypothetical pooled year-2 rates, per 100 patient-years
for P, style, label in [(4.5, "-", "Placebo stays at 4.5"), (4.0, "--", "Placebo falls to 4.0")]:  # two placebo rates
    hr_implied = (2 * R - P) / P  # hazard ratio needed if the whole drop were the drug
    ax.plot(R, hr_implied, style, color=TEAL, lw=1.5)  # line
    ax.text(R[0] - 0.02, hr_implied[0], label, color=TEAL, ha="right", va="center", fontsize=8)  # direct label
ax.axhline(0.79, color=NOTE, ls="--", lw=0.8)  # BROADWAY's exploratory HR
ax.text(4.62, 0.79, "BROADWAY HR 0.79", color=NOTE, va="center", fontsize=7.5)  # label
ax.axhline(0.90, color=NOTE, ls=":", lw=0.8)  # a typical model HR
ax.text(4.62, 0.90, "HR 0.90", color=NOTE, va="center", fontsize=7.5)  # label
ax.set_xlim(2.0, 5.2)  # x range with room for labels
ax.set_ylim(0.2, 1.1)  # y range
ax.set_xlabel("Pooled (blinded) year-2 MACE-4 rate (per 100 patient-years)")  # x axis
ax.set_ylabel("Hazard ratio if the drug explained the drop")  # y axis
show_plot("blinded_two_readings",
          "A drop in the blinded rate to 3.6 would need an HR near 0.60 if the drug alone explained it; a small fall in "
          "the placebo rate explains it just as well. Teal lines show the hazard ratio that a pure drug-effect reading "
          "needs for each pooled year-2 rate, if the placebo rate stays at 4.5 (solid) or falls to 4.0 (dashed) per 100 "
          "patient-years. Dashed and dotted grey lines mark BROADWAY's exploratory HR (0.79) and HR 0.90. "
          "Calculation, not data: the year-2 pooled rate is not public. Modelled.",
          "Calculation in Section 6; year-1 rate from investor presentation 4 Nov 2026, slide 26; 'lower than expected' "
          "from press release 7 May 2026.")  # save and caption

# %% [markdown]
# **A cross-check with the company's own table.** On Investor Day (slide 95) the company compared PREVAIL with five
# trials. Its placebo rates for FOURIER, 5.14 (4-point) and 3.36 (3-point) per 100 patient-years, are close to the
# 5.00 and 3.36 in the table above (company statement; different methods, so small gaps are expected). The slide also
# gives PREVAIL's median follow-up as 2.78 years at an unstated data cut, and 49% diabetes and 50% prior MI at baseline.

# %%
show_source("src_invday_slide95_cvot_rates.png", "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 95 (PREVAIL "
            "blinded rates against placebo rates of contemporary secondary-prevention trials). Company statement.")  # screenshot
check("fourier_mace4", float(CVOT.loc[CVOT.trial == "FOURIER", "mace4_rate"].iloc[0]), 5.00, 0.01)  # quoted above

# %% [markdown]
# **What it shows.** A pure drug-effect reading of a "lower than expected" year-2 rate soon needs a hazard ratio
# below BROADWAY's 0.79, which no LDL-lowering drug has shown in a large trial. A small fall in the placebo rate
# explains the same number. The blinded data cannot separate the two readings. In an event-driven trial, the reading
# does not matter much for power: a lower placebo rate only delays the analysis (Section 2). The model therefore takes
# the hazard ratio from Section 5, not from the blinded rate.
#
# **What would change this view.** Blinded rates by event type and by year, or an unblinded result.
#
# **What Section 6 showed.** In nine recent trials, baseline LDL-C does not predict the control-arm event rate;
# population risk does. PREVAIL's blinded year-1 rate (4.5) is ordinary. A lower year-2 pooled rate fits a lower
# placebo rate as well as a drug effect; the blinded data cannot tell which.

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
# ## Section 9. The chance of stopping and of success
#
# **The question.** What is the chance that PREVAIL stops for efficacy at the interim, and the chance that it wins on
# MACE-4 by the full analysis?
#
# **Why it matters.** These are the two decisions this report forecasts.
#
# **What we do.** We simulate 200,000 possible worlds. Each world draws every uncertain input (Sections 2 and 5),
# computes the true hazard ratios, and then draws the noisy test results at the interim and at the final. The share of
# worlds that stop is the **predictive chance of stopping**: the chance before we see any data, averaged over what we do
# not know. The **conditional power** is the chance of a win given a specific interim result.
#
# **Toy example: conditional power.** At the interim (1,200 events) the observed z is 2.0, just below the 2.576 bar.
# The final has 1,530 events and needs z > 1.99. If the true effect equals the observed one (log HR 0.115), the extra
# 330 events add an expected z of 0.115 × √330 / 2 = 1.05. The final z is the weighted sum
# (√1,200 × 2.0 + √330 × noise-plus-1.05) / √1,530. The chance it exceeds 1.99 is about 72%.

# %%
toy_zi, toy_di, toy_df, toy_zf = 2.0, 1200, 1530, 1.99  # toy: interim z, interim events, final events, final bar
toy_theta = 2 * toy_zi / np.sqrt(toy_di)  # toy: effect (log HR, benefit positive) if the trend continues
toy_mean_inc = toy_theta * np.sqrt(toy_df - toy_di) / 2  # toy: expected z of the extra events
toy_cp = stats.norm.sf((toy_zf * np.sqrt(toy_df) - np.sqrt(toy_di) * toy_zi - np.sqrt(toy_df - toy_di) * toy_mean_inc) / np.sqrt(toy_df - toy_di))  # toy: conditional power
print(f"Toy conditional power: {toy_cp:.0%} (trend effect HR {np.exp(-toy_theta):.3f})")  # toy result

# %% [markdown]
# **How the numbers here are made.** Per world: (1) a later event rate (3.0-4.2), an interim date (1 November to
# 31 December 2026) and a final/interim event ratio (1.25-1.30), giving the event counts and the follow-up years of the
# events; (2) the lipid fall after year 1 (24.0-30.2%), its yearly loss (0-4%) and its worth (Normal, 0.78 ± 0.15,
# cut at 1.0); (3) the delivery factor k (Normal, 0.59 ± 0.20, cut at 0); (4) the MACE-3 share (0.50-0.65); (5) a 10% chance of no benefit;
# (6) the noise of each test, with the right correlations; (7) a weight from BROADWAY's MACE result (Section 5.5).
# All draws use the model's random stream with seed 20261208.

# %%
P_NULL = 0.10  # chance that obicetrapib has no benefit at all (modelling choice)
S3_LO, S3_HI = 0.50, 0.65  # MACE-3 share of MACE-4 events (modelling choice from the Section 6 table)
STROKE_SHARE = float(489 / (1048 + 489))  # stroke share of MACE-3: REVEAL placebo, ischaemic stroke / (coronary death or MI + stroke)
BASE = dict(lam2_lo=LAM2_LO, lam2_hi=LAM2_HI, ratio_lo=1.25, ratio_hi=1.30, l_late_lo=L_LATE_LO, l_late_hi=L_LATE_HI,
            att_lo=ATT_LO, att_hi=ATT_HI, worth="normal", worth_mean=WORTH_MEAN, worth_sd=WORTH_SD, m_lo=M_LOW, m_hi=1.0,
            k_mean=K_MEAN, k_sd=K_SD, p_null=P_NULL, ctt_table="by_year",
            s3_lo=S3_LO, s3_hi=S3_HI, rule4="p01_two_sided", rule3="obrien_fleming", lag=True,
            ldl_year1=LDL_YEAR1, use_broadway=True, rho_scale=1.0,
            mace3="ratio", r3_mean=R3_MEAN, r3_sd=R3_SD)  # main settings; Section 11 changes one at a time
rng = np.random.default_rng(SEED)  # the model's random stream
DRAWS = {name: rng.random(N_WORLDS) for name in ["lam2", "date", "ratio", "l_late", "att", "m", "s3", "null"]}  # uniform draws
DRAWS.update({name: rng.standard_normal(N_WORLDS) for name in ["k", "e4", "e3", "e4_inc", "e3_inc"]})  # Normal draws
DRAWS["r3"] = rng.standard_normal(N_WORLDS)  # Normal draw for MACE-3's log ratio (added in v02, after the v01 draws)
print(f"Stroke share of MACE-3: {STROKE_SHARE:.2f}")  # print


def forecast(s, d=DRAWS):
    """Simulate the possible worlds for settings `s` with draws `d`; return a dict of per-world arrays."""
    n = len(d["lam2"])  # number of worlds
    lam2 = s["lam2_lo"] + (s["lam2_hi"] - s["lam2_lo"]) * d["lam2"]  # later event rate
    j = np.clip(np.rint((lam2 - LAM2_GRID[0]) / LAM2_STEP).astype(int), 0, len(LAM2_GRID) - 1)  # grid row
    i_int = np.rint(I_WIN0 + d["date"] * (I_WIN1 - I_WIN0)).astype(int)  # interim cutoff day
    d4i = COUNT_GRID[j, i_int]  # MACE-4 events at the interim
    target = d4i * (s["ratio_lo"] + (s["ratio_hi"] - s["ratio_lo"]) * d["ratio"])  # MACE-4 events at the final
    i_fin = np.empty(n, dtype=int)  # final cutoff day
    for jj in np.unique(j):  # one later rate at a time
        sel = j == jj  # worlds with this rate
        i_fin[sel] = np.searchsorted(COUNT_GRID[jj], target[sel])  # first day the count reaches the target
    i_fin = np.minimum(i_fin, len(DATE_GRID) - 1)  # stay inside the calendar
    d4f = COUNT_GRID[j, i_fin]  # MACE-4 events at the final
    y_int, y_fin = YEAR_GRID[j, i_int], YEAR_GRID[j, i_fin]  # events by follow-up year (worlds x 6)
    w_int = y_int / y_int.sum(1, keepdims=True)  # follow-up-year weights of interim events
    w_inc = (y_fin - y_int) / (y_fin - y_int).sum(1, keepdims=True)  # weights of the events added after the interim
    w_fin = y_fin / y_fin.sum(1, keepdims=True)  # weights of all final events
    l_late = s["l_late_lo"] + (s["l_late_hi"] - s["l_late_lo"]) * d["l_late"]  # LDL-C fall after year 1, percent
    att = s["att_lo"] + (s["att_hi"] - s["att_lo"]) * d["att"]  # yearly loss of effect
    years = np.arange(1, 6)  # follow-up years after the first
    pct = np.column_stack([np.full(n, s["ldl_year1"]), l_late[:, None] * (1 - att[:, None]) ** (years[None, :] - 1)])  # fall by year (worlds x 6)
    if s["worth"] == "normal":  # main: Normal around the apoB reading (Section 5.1), cut at 0 and 1
        worth = np.clip(s["worth_mean"] + s["worth_sd"] * stats.norm.ppf(d["m"]), 0.0, 1.0)  # lipid worth
    else:  # v01: even between m_lo and m_hi
        worth = s["m_lo"] + (s["m_hi"] - s["m_lo"]) * d["m"]  # lipid worth
    dmmol = BASE_LDL_MMOL * pct / 100 * worth[:, None]  # effective LDL-C lowering by year, mmol/L
    k = np.clip(s["k_mean"] + s["k_sd"] * d["k"], 0, None)  # delivery factor
    def lhr(w, kind):  # event-weighted log HR for one event type
        return k * np.sum(w * dmmol * ctt_beta(kind, s["lag"], s["ctt_table"])[None, :], axis=1)  # sum over follow-up years
    s3 = s["s3_lo"] + (s["s3_hi"] - s["s3_lo"]) * d["s3"]  # MACE-3 share of MACE-4 events
    works = d["null"] >= s["p_null"]  # worlds where the drug has its lipid-based benefit
    dm_bw = BW_BASE_MMOL * s["ldl_year1"] / 100 * worth  # BROADWAY year-1 effective LDL-C lowering, mmol/L
    b1 = {kind: ctt_beta(kind, s["lag"], s["ctt_table"])[0] for kind in ("mce", "rev", "stroke")}  # year-1 log rate ratios
    lhr_bw = k * dm_bw * (s3 * (STROKE_SHARE * b1["stroke"] + (1 - STROKE_SHARE) * b1["mce"]) + (1 - s3) * b1["rev"])  # predicted BROADWAY log HR
    lhr_bw = np.where(works, lhr_bw, 0.0)  # no benefit in null worlds
    wt = np.exp(-0.5 * ((LHR_BW_OBS - lhr_bw) / SE_BW) ** 2) if s["use_broadway"] else np.ones(n)  # weight from BROADWAY's result
    out = {"wt": wt / wt.mean(), "lhr_bw": lhr_bw}  # results; weights scaled to average 1
    r3 = s["r3_mean"] + s["r3_sd"] * d["r3"]  # MACE-3 log ratio of each world (Section 5.6)
    for tag, w in [("int", w_int), ("inc", w_inc), ("fin", w_fin)]:  # interim, added, final events
        hard = STROKE_SHARE * lhr(w, "stroke") + (1 - STROKE_SHARE) * lhr(w, "mce")  # log HR of the hard events (CTT event types)
        l4 = s3 * hard + (1 - s3) * lhr(w, "rev")  # MACE-4 log HR
        l3 = r3 * l4 if s["mace3"] == "ratio" else hard  # MACE-3 log HR: trial-based ratio (main) or CTT event types (v01)
        out[f"lhr3_{tag}"], out[f"lhr4_{tag}"] = np.where(works, l3, 0.0), np.where(works, l4, 0.0)  # no benefit in null worlds
    d3i, d3f = s3 * d4i, s3 * d4f  # MACE-3 events
    rho = np.sqrt(s3) * s["rho_scale"]  # correlation of the two tests (shared-event shortcut; the appendix checks it)
    z4i = -out["lhr4_int"] * np.sqrt(d4i) / 2 + d["e4"]  # interim MACE-4 z
    z3i = -out["lhr3_int"] * np.sqrt(d3i) / 2 + rho * d["e4"] + np.sqrt(1 - rho ** 2) * d["e3"]  # interim MACE-3 z
    t = d4i / d4f  # information fraction
    c4, c3 = interim_z(s["rule4"], t), interim_z(s["rule3"], t)  # interim bars
    stop = (z4i > c4) & (z3i > c3)  # stop for efficacy
    z4inc = -out["lhr4_inc"] * np.sqrt(d4f - d4i) / 2 + d["e4_inc"]  # z of the added events
    z4f = (np.sqrt(d4i) * z4i + np.sqrt(d4f - d4i) * z4inc) / np.sqrt(d4f)  # final MACE-4 z
    z3inc = -out["lhr3_inc"] * np.sqrt(d3f - d3i) / 2 + rho * d["e4_inc"] + np.sqrt(1 - rho ** 2) * d["e3_inc"]  # added MACE-3 z
    z3f = (np.sqrt(d3i) * z3i + np.sqrt(d3f - d3i) * z3inc) / np.sqrt(d3f)  # final MACE-3 z
    zf4 = np.interp(t, T_GRID, FINAL_Z[s["rule4"]])  # final MACE-4 bar
    zf3 = np.interp(t, T_GRID, FINAL_Z[s["rule3"]])  # final MACE-3 bar
    win_final = (~stop) & (z4f > zf4)  # MACE-4 wins at the final after continuing
    out.update(d4i=d4i, d4f=d4f, d3i=d3i, d3f=d3f, t=t, z4i=z4i, z3i=z3i, z4f=z4f, z3f=z3f, stop=stop,
               cross4=z4i > c4, cross3=z3i > c3, win_final=win_final, success=stop | win_final,
               m3_final=win_final & (z3f > zf3), works=works, k=k, date_fin=DATE_GRID.values[i_fin])  # store
    return out  # per-world arrays


def wmean(x, w):
    """Weighted mean of x (a share if x is True/False) with world weights w."""
    return float(np.sum(w * x) / np.sum(w))  # weighted average


def wq(x, w, ps=(2.5, 10, 50, 90, 97.5)):
    """Weighted percentiles of x with world weights w; ps in percent."""
    order = np.argsort(x)  # sort the values
    xs, ws = x[order], w[order]  # sorted values and their weights
    cum = (np.cumsum(ws) - 0.5 * ws) / ws.sum()  # cumulative weight at each value
    return np.interp(np.array(ps) / 100, cum, xs)  # read off the percentiles


W = forecast(BASE)  # the main forecast
WT = W["wt"]  # world weights after BROADWAY's result
ESS = float(WT.sum() ** 2 / np.sum(WT ** 2))  # effective number of worlds after weighting
P_STOP = wmean(W["stop"], WT)  # chance of stopping at the interim
P_SUCCESS = wmean(W["success"], WT)  # chance of a MACE-4 win by the full analysis
P_WIN_IF_CONT = wmean(W["win_final"][~W["stop"]], WT[~W["stop"]])  # chance of a final win among worlds that continue
P_CROSS4, P_CROSS3 = wmean(W["cross4"], WT), wmean(W["cross3"], WT)  # each test alone at the interim
P_WORKS_POST = wmean(W["works"], WT)  # share of worlds where the drug works, after BROADWAY
K_POST = wmean(W["k"], WT)  # mean delivery factor after BROADWAY
MC = lambda p: 1.96 * np.sqrt(p * (1 - p) / ESS)  # Monte Carlo 95% half-width for a probability
print(f"Effective number of worlds after BROADWAY weighting: {ESS:,.0f} of {N_WORLDS:,}")  # print
print(f"After BROADWAY: chance the drug works {P_WORKS_POST:.1%} (before {1 - P_NULL:.0%}); mean k {K_POST:.2f} (before {K_MEAN:.2f})")  # print
check("p_works_post", P_WORKS_POST * 100, 92.2, 0.1)  # quoted in Section 5
check("k_post", K_POST, 0.61, 0.01)  # quoted in Section 5
print(f"Stop at interim: {P_STOP:.1%} (±{MC(P_STOP):.1%} Monte Carlo)")  # print
print(f"MACE-4 crosses: {P_CROSS4:.1%}; MACE-3 crosses: {P_CROSS3:.1%}")  # print
print(f"Win on MACE-4 by the full analysis: {P_SUCCESS:.1%}; win at the final if the trial continues: {P_WIN_IF_CONT:.1%}")  # print
check("p_stop", P_STOP * 100, 11.9, 0.1)  # quoted in Sections 9 and 12 and the opening note
check("p_cross4", P_CROSS4 * 100, 16.0, 0.1)  # quoted in Sections 9 and 12
check("p_cross3", P_CROSS3 * 100, 21.7, 0.1)  # quoted in Sections 9 and 12
check("p_success", P_SUCCESS * 100, 39.3, 0.1)  # quoted in Sections 9 and 12
check("p_win_if_cont", P_WIN_IF_CONT * 100, 31.1, 0.1)  # quoted in Sections 9 and 12

# %%
PCT = ["2.5%", "10%", "median", "90%", "97.5%"]  # column names of the summaries
wk = W["works"]  # worlds where the drug works
HR_TABLE = pd.DataFrame({name: wq(np.exp(W[key]), WT) for name, key in [
    ("MACE-4 true HR, interim", "lhr4_int"), ("MACE-3 true HR, interim", "lhr3_int"),
    ("MACE-4 true HR, final", "lhr4_fin"), ("MACE-3 true HR, final", "lhr3_fin")]}, index=PCT).T  # true-HR summary, all worlds
HR_TABLE_WORKS = pd.DataFrame({name: wq(np.exp(W[key][wk]), WT[wk]) for name, key in [
    ("MACE-4 true HR, interim (drug works)", "lhr4_int"), ("MACE-3 true HR, interim (drug works)", "lhr3_int"),
    ("MACE-4 true HR, final (drug works)", "lhr4_fin"), ("MACE-3 true HR, final (drug works)", "lhr3_fin")]}, index=PCT).T  # same, drug works
display(pd.concat([HR_TABLE, HR_TABLE_WORKS]).round(3))  # show both
EV_TABLE = pd.DataFrame({name: wq(W[key], WT) for name, key in [("MACE-4 events, interim", "d4i"),
    ("MACE-3 events, interim", "d3i"), ("MACE-4 events, final", "d4f")]}, index=PCT).T  # event counts
display(EV_TABLE.round(0))  # show them
HR4_MED = float(HR_TABLE_WORKS.iloc[0]["median"])  # median MACE-4 HR when the drug works
HR3_MED = float(HR_TABLE_WORKS.iloc[1]["median"])  # median MACE-3 HR when the drug works
check("hr4_med", HR4_MED, 0.920, 0.001)  # quoted below
check("hr3_med", HR3_MED, 0.904, 0.001)  # quoted below
check("hr4_p10", HR_TABLE_WORKS.loc["MACE-4 true HR, interim (drug works)", "10%"], 0.879, 0.001)  # quoted below
check("hr3_p10", HR_TABLE_WORKS.loc["MACE-3 true HR, interim (drug works)", "10%"], 0.851, 0.001)  # quoted in Section 12
check("hr3_p90", HR_TABLE_WORKS.loc["MACE-3 true HR, interim (drug works)", "90%"], 0.947, 0.001)  # quoted in Section 12
check("hr4_p90", HR_TABLE_WORKS.loc["MACE-4 true HR, interim (drug works)", "90%"], 0.955, 0.001)  # quoted below
check("d4i_med", float(EV_TABLE.loc["MACE-4 events, interim", "median"]), 1210, 1)  # quoted below

# %% [markdown]
# The first table summarizes the true hazard ratios across worlds (all worlds, then only the 90% where the drug
# works). The second summarizes the event counts. "True" means the effect the trial would show with infinite events.

# %%
fig, ax = plt.subplots()  # one chart
bins = np.arange(0.78, 1.025, 0.005)  # 0.005-wide bins of HR
for key, colour, label, xlab in [("lhr4_int", GOLD, "MACE-4", 0.932), ("lhr3_int", TEXT, "MACE-3", 0.887)]:  # two series
    vals = np.exp(W[key][wk])  # true HR in worlds where the drug works
    hist, edges = np.histogram(vals, bins=bins, weights=WT[wk])  # weighted counts per bin
    share = 100 * hist / WT.sum()  # share of all (weighted) worlds, percent
    ax.step(edges[:-1], share, where="post", color=colour, lw=1.4)  # step line
    ax.text(xlab, share.max() * 0.97, label, color=colour, fontsize=8.5, ha="left" if label == "MACE-4" else "right")  # direct label beside the peak
ax.axvline(b.loc["p01_two_sided", "observed HR needed, MACE-4 (1,200 events)"], color=GOLD, ls="--", lw=0.9)  # MACE-4 bar
ax.text(0.858, 6.0, "MACE-4 bar:\nobserved HR 0.862", color=NOTE, fontsize=7.5, ha="right")  # its label
ax.text(0.998, 5.0, f"No benefit: {1 - P_WORKS_POST:.1%}\nof worlds (not shown)", color=NOTE, fontsize=7.5, ha="right")  # null worlds note
ax.set_xlim(0.78, 1.0)  # x range
ax.set_xlabel("True hazard ratio at the interim (obicetrapib against placebo)")  # x axis
ax.set_ylabel("Share of all worlds per 0.005 bin (%)")  # y axis
show_plot("hr_forecast",
          f"In the worlds where obicetrapib works, the true MACE-4 hazard ratio at the interim centres on {HR4_MED:.2f} "
          f"(80% range {HR_TABLE_WORKS.iloc[0, 1]:.2f}-{HR_TABLE_WORKS.iloc[0, 3]:.2f}), above the 0.862 that the observed "
          "HR must reach. Step lines show the distribution of the true interim hazard ratio across the 200,000 "
          "simulated worlds, weighted by BROADWAY's MACE result, in the worlds where the drug has a lipid-based benefit "
          f"({P_WORKS_POST:.1%} of the weight): gold = MACE-4, black = MACE-3. "
          "The dashed line is the observed MACE-4 HR needed to cross p < 0.01 two-sided with 1,200 events. A true HR "
          "above the bar can still cross by luck. Modelled.",
          "Forecast in Section 9 (inputs from Sections 2 and 5).")  # save and caption

# %%
fig, ax = plt.subplots()  # one chart
cases = [("Stop at the interim", W["stop"]), ("MACE-4 crosses at the interim", W["cross4"]),
         ("MACE-3 crosses at the interim", W["cross3"]), ("Win on MACE-4 by the full analysis", W["success"])]  # outcomes
for y, (label, arr) in zip(range(len(cases))[::-1], cases):  # one bar per outcome
    p = wmean(arr, WT)  # chance (weighted)
    ax.barh(y, 100 * p, color=TEAL if "Win" not in label else GOLD, height=0.55)  # bar
    ax.errorbar(100 * p, y, xerr=100 * MC(p), color=TEXT, capsize=3, lw=0.9)  # Monte Carlo 95% range
    ax.text(100 * p + 2, y, f"{p:.1%}", va="center", fontsize=8.5)  # value label
    ax.text(-1, y, label, va="center", ha="right", fontsize=8.5)  # outcome label
ax.set_yticks([])  # no y ticks
ax.set_xlim(0, 100)  # x range
ax.set_xlabel("Chance across 200,000 simulated worlds (%)")  # x axis
show_plot("chances",
          f"The main forecast gives a {P_STOP:.0%} chance of a stop at the interim and a {P_SUCCESS:.0%} chance of a MACE-4 "
          "win by the full analysis. Bars show the share of 200,000 simulated worlds with each outcome (teal = interim "
          "outcomes, gold = win by the full analysis). Black whiskers are Monte Carlo 95% ranges (±0.1 to ±0.2 points; the "
          "uncertainty from the assumptions is larger and is shown in Section 11). Modelled.",
          "Forecast in Section 9.")  # save and caption

# %% [markdown]
# **The expected Kaplan-Meier curves.** Figure 12 shows the expected curves for a typical world (the median of every
# input) at the interim, with the numbers at risk. It is an expected path, not a draw.

# %%
med_lam2 = LAM2_GRID[j_mid]  # typical later rate
med_pct = np.r_[LDL_YEAR1, (L_LATE_LO + L_LATE_HI) / 2 * (1 - (ATT_LO + ATT_HI) / 2) ** np.arange(0, 5)]  # typical LDL-C fall by year
med_dm = BASE_LDL_MMOL * med_pct / 100 * WORTH_MEAN  # typical effective lowering, mmol/L
s3_med = (S3_LO + S3_HI) / 2  # typical MACE-3 share
hard_beta = STROKE_SHARE * ctt_beta("stroke") + (1 - STROKE_SHARE) * ctt_beta("mce")  # hard events, log RR per mmol/L by year
lhr4_year = K_MEAN * med_dm * (s3_med * hard_beta + (1 - s3_med) * ctt_beta("rev"))  # MACE-4 log HR by year
tt = np.linspace(0, 4.75, 300)  # follow-up times, years
yr = np.minimum(tt.astype(int), 5)  # follow-up year of each time
haz_p = np.where(tt < 1, LAMBDA1, med_lam2) / (1 + np.exp(lhr4_year[yr])) * 2  # placebo hazard so that the pooled rate matches the blinded rate
haz_t = haz_p * np.exp(lhr4_year[yr])  # obicetrapib hazard
dt = tt[1] - tt[0]  # time step
cum_p = 1 - np.exp(-np.cumsum(haz_p) * dt)  # placebo cumulative incidence
cum_t = 1 - np.exp(-np.cumsum(haz_t) * dt)  # obicetrapib cumulative incidence
fig, ax = plt.subplots()  # one chart
ax.plot(tt, 100 * cum_p, color=PLUM, lw=1.6)  # placebo curve
ax.plot(tt, 100 * cum_t, color=TEAL, lw=1.6)  # obicetrapib curve
ax.text(4.8, 100 * cum_p[-1], "Placebo", color=PLUM, va="center", fontsize=8.5)  # label
ax.text(4.8, 100 * cum_t[-1] - 0.4, "Obicetrapib", color=TEAL, va="center", fontsize=8.5)  # label
fu_dec = ((pd.Timestamp("2026-12-01") - ENROL_MONTHS) / pd.Timedelta(days=365.25)).values  # follow-up of each group at the interim
for tk in range(5):  # numbers at risk at whole years
    reach = COHORT_SIZE * np.sum(fu_dec >= tk) / 2  # patients per arm followed at least tk years
    for row, (cum, colour) in enumerate([(cum_p, PLUM), (cum_t, TEAL)]):  # one row per arm
        surv = 1 - np.interp(tk, tt, cum)  # event-free share at tk
        alive = np.exp(-MU_LOSS * tk)  # share not lost to other causes
        ax.text(tk, -2.6 - 1.1 * row, f"{reach * surv * alive:,.0f}", color=colour, ha="center", fontsize=7.5)  # number at risk
ax.text(-0.3, -2.6, "At risk:", color=NOTE, ha="right", fontsize=7.5)  # label
ax.set_xlim(-0.9, 5.6)  # x range, room for the at-risk label
ax.set_ylim(-5, 18)  # y range
ax.set_yticks([0, 5, 10, 15])  # y ticks
ax.axhline(0, color=TEXT, lw=0.6)  # base line
ax.set_xlabel("Years since randomization")  # x axis
ax.set_ylabel("Expected patients with a first MACE-4 event (%)")  # y axis
show_plot("expected_km",
          f"In a typical world the curves barely separate in year 1 and then diverge slowly (MACE-4 HR about "
          f"{np.exp(lhr4_year[0]):.2f} in year 1 and {np.exp(lhr4_year[2]):.2f} in year 3). Expected cumulative incidence "
          "of a first MACE-4 event, placebo (plum) and obicetrapib (teal), with every input at its middle value; the "
          "pooled rate matches the blinded 4.5 per 100 patient-years in year 1 and 3.6 later. Numbers under the axis are "
          "expected patients at risk per arm at the interim (1 December 2026), from even enrolment, the event rate and "
          "other exits. An expected path, not a random draw. Modelled.",
          "Model in Sections 2, 5 and 9.")  # save and caption

# %% [markdown]
# **What it shows.** The main forecast gives a **12% chance of a stop at the interim** (11.9% across 200,000 worlds;
# Monte Carlo range ±0.2 points) and a **39% chance of a MACE-4 win by the full analysis** (39.3%). If the trial
# continues, the chance of a final win is 31% (31.1%). At the interim, MACE-4 alone crosses in 16.0% of worlds and MACE-3
# alone in 21.7%; MACE-4 is the harder test. In the worlds where the drug works, the true MACE-4 HR at the interim
# has a median of 0.920 and an 80% range of 0.879 to 0.955 (modelled range of plausible values); MACE-3's median is
# 0.904 (80% range 0.851 to 0.947). The median interim count is 1,210 MACE-4 events, above the ">950" the company gave
# for the interim (Investor Day slide 88) in every simulated world. The company extended PREVAIL to have power for a
# 15% MACE-4 reduction (HR 0.85, same slide); the model's typical true HR is weaker than that. The forecast is modest because the
# median true MACE-4 HR sits well above the observed HR of 0.862 that MACE-4 needs. A stop needs a strong drug and a
# lucky draw.
#
# **What would change this view.** Most of all the delivery factor k and the lipid worth (Section 11).
#
# **What Section 9 showed.** Across 200,000 simulated worlds, PREVAIL stops for efficacy at the interim in about 12%
# and wins on MACE-4 by the full analysis in about 39%. If it continues, the chance of a final win falls to about 31%.
# The typical true MACE-4 HR is about 0.92 at the interim, above the 0.86 that the observed HR must reach.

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
# ## Section 11. Do the results hold? Sensitivity to the method
#
# **The question.** How much do the two main chances move if we change one assumption at a time?
#
# **Why it matters.** Several inputs are modelling choices. A reader must see which choices matter and which do not.
#
# **What we do.** We re-run the forecast with the same random draws and change one setting each time: the boundary
# rules, the event rate after year 1, the delivery factor k, the lipid worth, the lag, the chance of no benefit and the
# LDL-C fall after year 1. Using the same draws removes Monte Carlo noise from the differences.
#
# **Toy example: a one-at-a-time sensitivity.** A forecast is 20%. Setting k to 1 gives 45%; setting MACE-3's bar to
# p < 0.01 gives 15%. k moves the answer by 25 points, the MACE-3 bar by 5. You learn which question to research first.

# %%
print("Toy: changes of +25 and -5 points rank k before the MACE-3 bar.")  # toy result
show_source("src_deck_ldl_35_40.png", "NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 3 "
            "(LDL-C lowering of obicetrapib monotherapy, pooled BROOKLYN, TANDEM and BROADWAY; box and footnote joined). "
            "Company statement; used for the upper LDL-C scenario.")  # screenshot
CAL_NOLAG = calibrate_k(lag=False)  # k recalibrated on the five add-on trials without the lag
SENS = [("Main forecast", {}),
        ("MACE-4 bar p < 0.01 one-sided", {"rule4": "p01_one_sided"}),
        ("MACE-4 bar O'Brien-Fleming-type", {"rule4": "obrien_fleming"}),
        ("MACE-4 bar Haybittle-Peto (p < 0.001)", {"rule4": "haybittle_peto"}),
        ("MACE-3 bar p < 0.01 two-sided", {"rule3": "p01_two_sided"}),
        ("MACE-3 bar p < 0.05 two-sided", {"rule3": "p05_two_sided"}),
        ("Later event rate 3.0 (fewer events)", {"lam2_lo": 0.030, "lam2_hi": 0.030}),
        ("Later event rate 4.2 (more events)", {"lam2_lo": 0.042, "lam2_hi": 0.042}),
        ("k = 1.0 (full statin benefit)", {"k_mean": 1.0, "k_sd": 0.0}),
        ("k = 0.5", {"k_mean": 0.5, "k_sd": 0.0}),
        ("Lipid worth = apoB reading (0.71)", {"worth_mean": M_LOW, "worth_sd": 0.0}),
        ("Lipid worth = LDL-C at face value (1.0)", {"worth_mean": 1.0, "worth_sd": 0.0}),
        ("Lipid worth even 0.71-1.00 (v01)", {"worth": "uniform"}),
        ("No lag (year 1 like year 2; k recalibrated)", {"lag": False, "k_mean": CAL_NOLAG["mean"], "k_sd": CAL_NOLAG["sd"]}),
        ("CTT later years = year 1-2 (v01; k recalibrated)", {"ctt_table": "v01", "k_mean": CAL_V01["mean"], "k_sd": CAL_V01["sd"]}),
        ("MACE-3 from CTT event types (v01 method)", {"mace3": "components"}),
        ("MACE-3 log ratio 1.31 (pooled, six trials)", {"r3_mean": R3_POOLED}),
        ("MACE-3 log ratio 1.0 (equal effects)", {"r3_mean": 1.0, "r3_sd": 0.0}),
        ("Without BROADWAY's MACE result", {"use_broadway": False}),
        ("No chance of zero benefit", {"p_null": 0.0}),
        ("20% chance of zero benefit", {"p_null": 0.20}),
        ("LDL-C fall after year 1 = 24.0%", {"l_late_lo": 24.0, "l_late_hi": 24.0}),
        ("LDL-C fall after year 1 = 32.6% (day 84)", {"l_late_lo": 32.6, "l_late_hi": 32.6}),
        ("LDL-C fall 35-40% throughout (company slide)", {"ldl_year1": 37.5, "l_late_lo": 35.0, "l_late_hi": 40.0, "att_lo": 0.0, "att_hi": 0.0})]  # one change at a time
sens_rows = []  # results
for label, change in SENS:  # each setting
    res = forecast({**BASE, **change})  # re-run with the same draws
    w_ = res["wt"]  # this run's world weights
    sens_rows.append({"change": label, "stop at interim (%)": 100 * wmean(res["stop"], w_),
                      "win by full analysis (%)": 100 * wmean(res["success"], w_),
                      "win at final if continued (%)": 100 * wmean(res["win_final"][~res["stop"]], w_[~res["stop"]])})  # row
SENS_TABLE = pd.DataFrame(sens_rows)  # table
display(SENS_TABLE.round(1))  # show it
SENS_TABLE.to_csv(OUT_DIR / "table_sensitivity_main.csv", index=False)  # save it
st = SENS_TABLE.set_index("change")  # index by label
QUOTED_11 = {("k = 1.0 (full statin benefit)", "stop at interim (%)"): 35.5,  # numbers quoted in the text below
             ("k = 0.5", "stop at interim (%)"): 5.9,
             ("MACE-4 bar Haybittle-Peto (p < 0.001)", "stop at interim (%)"): 5.1,
             ("MACE-3 bar p < 0.01 two-sided", "stop at interim (%)"): 9.2,
             ("No lag (year 1 like year 2; k recalibrated)", "stop at interim (%)"): 13.4,
             ("CTT later years = year 1-2 (v01; k recalibrated)", "stop at interim (%)"): 10.9,
             ("Lipid worth = apoB reading (0.71)", "stop at interim (%)"): 9.0,
             ("Lipid worth = LDL-C at face value (1.0)", "stop at interim (%)"): 21.3,
             ("Lipid worth even 0.71-1.00 (v01)", "stop at interim (%)"): 14.8,
             ("Later event rate 3.0 (fewer events)", "stop at interim (%)"): 9.7,
             ("Later event rate 4.2 (more events)", "stop at interim (%)"): 14.1,
             ("Without BROADWAY's MACE result", "stop at interim (%)"): 10.8,
             ("MACE-3 from CTT event types (v01 method)", "stop at interim (%)"): 9.1,
             ("MACE-3 log ratio 1.0 (equal effects)", "stop at interim (%)"): 9.7,
             ("MACE-3 log ratio 1.31 (pooled, six trials)", "stop at interim (%)"): 12.5,
             ("LDL-C fall 35-40% throughout (company slide)", "stop at interim (%)"): 25.2,
             ("LDL-C fall 35-40% throughout (company slide)", "win by full analysis (%)"): 58.5,
             ("k = 1.0 (full statin benefit)", "win by full analysis (%)"): 73.6,
             ("k = 0.5", "win by full analysis (%)"): 28.4,
             ("k = 1.0 (full statin benefit)", "win at final if continued (%)"): 59.1,
             ("k = 0.5", "win at final if continued (%)"): 23.8}  # (row, column): quoted value
for (row, col), quoted in QUOTED_11.items():  # check each quoted number
    check(f"sens {row} {col}", st.loc[row, col], quoted, 0.1)  # stop if a quoted number moves
check("sens_stop_min", SENS_TABLE["stop at interim (%)"].min(), 5.1, 0.1)  # lowest stop chance across rows
check("sens_stop_max", SENS_TABLE["stop at interim (%)"].max(), 35.5, 0.1)  # highest stop chance across rows
check("sens_win_min", SENS_TABLE["win by full analysis (%)"].min(), 28.4, 0.1)  # lowest win chance across rows
check("sens_win_max", SENS_TABLE["win by full analysis (%)"].max(), 73.6, 0.1)  # highest win chance across rows

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.7))  # one chart
rows_plot = SENS_TABLE.iloc[1:]  # changes only
ypos = np.arange(len(rows_plot))[::-1]  # rows
base_stop, base_win = SENS_TABLE.iloc[0, 1], SENS_TABLE.iloc[0, 2]  # main values
ax.hlines(ypos, base_stop, rows_plot["stop at interim (%)"], color=TEAL, lw=1.0)  # line from the main value
ax.plot(rows_plot["stop at interim (%)"], ypos, "o", color=TEAL, ms=4)  # stop chance
ax.hlines(ypos, base_win, rows_plot["win by full analysis (%)"], color=GOLD, lw=1.0)  # line from the main value
ax.plot(rows_plot["win by full analysis (%)"], ypos, "D", color=GOLD, ms=4)  # win chance
ax.axvline(base_stop, color=TEAL, ls="--", lw=0.8)  # main stop chance
ax.axvline(base_win, color=GOLD, ls="--", lw=0.8)  # main win chance
ax.text(base_stop, len(rows_plot) - 0.2, f"Stop {base_stop:.0f}%", color=TEAL, ha="center", fontsize=7.5)  # label
ax.text(base_win, len(rows_plot) - 0.2, f"Win {base_win:.0f}%", color=GOLD, ha="center", fontsize=7.5)  # label
for y, label in zip(ypos, rows_plot.change):  # row labels
    ax.text(101, y, label, va="center", fontsize=7)  # label at the right
ax.set_yticks([])  # no y ticks
ax.set_xlim(0, 100)  # x range
ax.set_ylim(-0.7, len(rows_plot) + 0.6)  # y range
ax.set_xlabel("Chance (%)")  # x axis
show_plot("sensitivity",
          "The delivery factor k moves both chances most; the lipid worth and the boundary rules come next; the event "
          "rate hardly matters. Teal dots: chance of a stop at the interim; gold diamonds: chance of a MACE-4 win by the full "
          "analysis; each row changes one setting of the main forecast (dashed lines). Each value uses the same 200,000 "
          "simulated worlds, so differences are not Monte Carlo noise. Modelled.",
          "Forecast in Sections 9 and 11.")  # save and caption

# %% [markdown]
# **What it shows.** The delivery factor k moves both chances most: the stop chance rises from 11.9% to 35.5% if
# obicetrapib delivers the full statin-based benefit (k = 1) and falls to 5.9% if it delivers half (k = 0.5); the win
# chance runs from 28.4% to 73.6%. The company's "35-40% LDL-C lowering", held for the whole trial, gives 25.2% and 58.5%;
# BROADWAY's measured fade to 24% at day 365 is the reason the main forecast does not use it. The lipid worth comes next:
# 9.0% (apoB reading) to 21.3% (LDL-C at face value); v01's even range gives 14.8%. The boundary rules matter for the
# stop chance: Haybittle-Peto (p < 0.001) gives 5.1%, and p < 0.01 for MACE-3 gives 9.2%. The lag and the CTT table
# matter little once k is recalibrated on the same trials: no lag gives 13.4%, v01's CTT shortcut 10.9%. The MACE-3
# choice matters less: the v01 construction gives 9.1%, equal effects 9.7%, the pooled ratio 12.5%. The event rate
# after year 1 moves the stop chance by about 2 points (9.7% to 14.1%). Leaving out BROADWAY's MACE result gives 10.8%.
# Under every single change, a stop stays less likely than not (5.1% to 35.5%). We report these results although some
# changes move the answer little.
#
# **What Section 11 showed.** The answer depends most on how much benefit per mmol/L obicetrapib delivers (k) and on
# whether LDL-C lowering stays at 35-40% or fades as in BROADWAY; then on the lipid worth and the boundary rules. It
# hardly depends on the event rate, and the lag matters little once k is calibrated with it. Under every single change,
# a stop stays less likely than not (5% to 36%), and the win by the full analysis stays between about 28% and 74%.

# %% [markdown]
# ## Section 12. The frozen forecast and how to score it
#
# **The question.** What exactly do we forecast, and how will we score the forecast against the readouts?
#
# **Why it matters.** A forecast that can change after the readout cannot be tested. We freeze it here, with its date.
#
# **What we do.** We store the headline numbers, the distributions and a checklist written before the interim
# readout. The checklist uses the **Brier score**: (outcome − forecast chance)², where the outcome is 1 or 0. Lower is
# better; always saying 50% scores 0.25.
#
# **Toy example: a Brier score.** We say 12% for a stop. If the trial stops, the score is (1 − 0.12)² = 0.77. If it
# continues, (0 − 0.12)² = 0.01.

# %%
print(f"Toy: stop -> {(1 - 0.12) ** 2:.2f}; continue -> {(0 - 0.12) ** 2:.2f}")  # toy Brier scores
FROZEN = {"version": VERSION, "frozen_on": AS_OF, "n_worlds": N_WORLDS, "seed": SEED,
          "p_stop_interim": round(float(P_STOP), 4), "p_mace4_cross_interim": round(float(P_CROSS4), 4),
          "p_mace3_cross_interim": round(float(P_CROSS3), 4), "p_win_by_full_analysis": round(float(P_SUCCESS), 4),
          "p_win_at_final_if_continued": round(float(P_WIN_IF_CONT), 4),
          "true_hr4_interim_all_worlds_pct": dict(zip(["2.5", "10", "50", "90", "97.5"], np.round(HR_TABLE.iloc[0].values, 4).tolist())),
          "true_hr3_interim_all_worlds_pct": dict(zip(["2.5", "10", "50", "90", "97.5"], np.round(HR_TABLE.iloc[1].values, 4).tolist())),
          "true_hr4_final_all_worlds_pct": dict(zip(["2.5", "10", "50", "90", "97.5"], np.round(HR_TABLE.iloc[2].values, 4).tolist())),
          "true_hr3_final_all_worlds_pct": dict(zip(["2.5", "10", "50", "90", "97.5"], np.round(HR_TABLE.iloc[3].values, 4).tolist())),
          "observed_hr4_if_stopped_pct": dict(zip(["10", "50", "90"], np.round(wq(np.exp(-2 * W["z4i"][sel_s] / np.sqrt(W["d4i"][sel_s])), WT[sel_s], [10, 50, 90]), 4).tolist())),
          "observed_hr4_final_if_continued_pct": dict(zip(["10", "50", "90"], np.round(wq(np.exp(-2 * W["z4f"][cont] / np.sqrt(W["d4f"][cont])), WT[cont], [10, 50, 90]), 4).tolist())),
          "mace4_events_interim_pct": dict(zip(["2.5", "50", "97.5"], np.round(wq(W["d4i"], WT, [2.5, 50, 97.5])).tolist())),
          "mace4_events_final_pct": dict(zip(["2.5", "50", "97.5"], np.round(wq(W["d4f"], WT, [2.5, 50, 97.5])).tolist())),
          "p_drug_works_after_broadway": round(P_WORKS_POST, 4), "effective_worlds": round(ESS),
          "if_dal_outcomes_type_futility_rule": {"p_futility_stop": round(P_FUT, 4), "p_continue": round(P_CONT_FUT, 4),
                                                 "p_win_by_full_analysis": round(P_WIN_FUT, 4), "p_win_at_final_if_continued": round(P_WIN_IF_CONT_FUT, 4)},
          "settings": {k_: (v if not isinstance(v, (np.floating, float)) else round(float(v), 4)) for k_, v in BASE.items()}}  # the frozen forecast
(OUT_DIR / "results_main.json").write_text(json.dumps(FROZEN, indent=2), encoding="utf-8")  # save for the appendix and preview
pd.DataFrame([{k_: v for k_, v in FROZEN.items() if not isinstance(v, dict)}]).to_csv(OUT_DIR / f"frozen_forecast_{VERSION}.csv", index=False)  # flat copy
OBS_STOP_10, OBS_STOP_90 = FROZEN["observed_hr4_if_stopped_pct"]["10"], FROZEN["observed_hr4_if_stopped_pct"]["90"]  # range for the checklist
OBS_FIN_10, OBS_FIN_90 = FROZEN["observed_hr4_final_if_continued_pct"]["10"], FROZEN["observed_hr4_final_if_continued_pct"]["90"]  # range
print(json.dumps({k_: v for k_, v in FROZEN.items() if k_ != "settings"}, indent=1))  # print the frozen forecast
check("obs_stop_10", OBS_STOP_10, 0.790, 0.001)  # quoted below
V01_SET = {"mace3": "components", "ctt_table": "v01", "k_mean": CAL_V01["mean"], "k_sd": CAL_V01["sd"], "worth": "uniform"}  # v01's settings
V01_STEPS = [("v01 (frozen earlier on 8 Dec 2026)", V01_SET),
             ("+ MACE-3 from six outcome trials (5.6)", {k_: v for k_, v in V01_SET.items() if k_ != "mace3"}),
             ("+ CTT values for each year, k recalibrated (5.2, 5.3)", {"worth": "uniform"}),
             ("+ lipid worth centred on apoB (5.1) = v02", {})]  # one change at a time, in the order of the opening note
v01_rows = []  # results
for label, change in V01_STEPS:  # each step
    res = forecast({**BASE, **change})  # same draws
    keep = ~res["stop"]  # worlds that continue
    v01_rows.append({"step": label, "stop at interim (%)": 100 * wmean(res["stop"], res["wt"]),
                     "MACE-3 crosses at interim (%)": 100 * wmean(res["cross3"], res["wt"]),
                     "win by full analysis (%)": 100 * wmean(res["success"], res["wt"]),
                     "win at final if continued (%)": 100 * wmean(res["win_final"][keep], res["wt"][keep])})  # row
V01_BRIDGE = pd.DataFrame(v01_rows)  # the bridge from v01 to v02
display(V01_BRIDGE.round(1))  # show it
vb = V01_BRIDGE.iloc[:, 1:].values  # the numbers only
check("v01_stop", vb[0, 0], 10.5, 0.1)  # v01's published stop chance is reproduced
check("v01_cross3", vb[0, 1], 15.4, 0.1)  # quoted below
check("v01_win", vb[0, 2], 42.6, 0.1)  # v01's published win chance is reproduced
check("v01_win_cont", vb[0, 3], 35.8, 0.1)  # quoted below
check("step1_stop", vb[1, 0], 13.6, 0.1)  # quoted in the opening note
check("step1_win", vb[1, 2], 42.6, 0.1)  # quoted in the opening note
check("step1_cross3", vb[1, 1], 24.1, 0.1)  # quoted below
check("step2_stop", vb[2, 0], 14.8, 0.1)  # quoted in the opening note
check("step2_win", vb[2, 2], 45.2, 0.1)  # quoted in the opening note
check("step3_is_main", vb[3, 0], 100 * P_STOP, 1e-9)  # the last step is the main forecast
check("obs_stop_90", OBS_STOP_90, 0.857, 0.001)  # quoted below
check("obs_fin_10", OBS_FIN_10, 0.870, 0.001)  # quoted below
check("obs_fin_50", FROZEN["observed_hr4_final_if_continued_pct"]["50"], 0.930, 0.001)  # quoted below
check("obs_fin_90", OBS_FIN_90, 1.006, 0.001)  # quoted below
check("ev_int_lo", FROZEN["mace4_events_interim_pct"]["2.5"], 1087, 1)  # quoted below
check("ev_int_hi", FROZEN["mace4_events_interim_pct"]["97.5"], 1337, 1)  # quoted below
check("ev_fin_lo", FROZEN["mace4_events_final_pct"]["2.5"], 1381, 1)  # quoted below
check("ev_fin_med", FROZEN["mace4_events_final_pct"]["50"], 1544, 1)  # quoted below
check("ev_fin_hi", FROZEN["mace4_events_final_pct"]["97.5"], 1711, 1)  # quoted below

# %% [markdown]
# **The frozen forecast (8 December 2026, version v02).** All values are modelled.
#
# | Quantity | Forecast | Range |
# |---|---|---|
# | Chance of a stop for efficacy at the interim | **12%** (11.9%) | 5% to 36% across Section 11's single changes; Monte Carlo ±0.2 points |
# | Chance MACE-4 crosses at the interim (alone) | 16% (16.0%) | |
# | Chance MACE-3 crosses at the interim (alone) | 22% (21.7%) | |
# | Chance of a MACE-4 win by the full analysis | **39%** (39.3%) | 28% to 74% across Section 11's single changes |
# | Chance of a final win if the trial continues | 31% (31.1%) | 24% to 59% across k = 0.5 to k = 1 |
# | True MACE-4 HR at the interim, drug works | median 0.920 | 80% range 0.879-0.955 |
# | True MACE-3 HR at the interim, drug works | median 0.904 | 80% range 0.851-0.947 |
# | Observed MACE-4 HR if the trial stops | median 0.833 | 80% range 0.790-0.857 |
# | Observed MACE-4 HR at the final if it continues | median 0.930 | 80% range 0.870-1.006 |
# | If the DSMB has a dal-OUTCOMES-type futility rule: futility stop at the interim | 38% (37.7%) | not part of the main forecast; appendix A7b shows other rules |
# | If the DSMB has that rule: final win after a continue | 53% (53.5%) | |
# | MACE-4 events at the interim | median 1,210 | 95% range 1,087-1,337 |
# | MACE-4 events at the final | median 1,544 | 95% range 1,381-1,711 |
#
# **Compared with version v01 (frozen earlier on 8 December 2026).** The table above runs v01's settings in this code
# and adds the three model changes one at a time, with the same draws. It reproduces v01 (10.5% stop, 42.6% win). The
# six-trial MACE-3 ratio raises the stop chance to 13.6%, because MACE-3 crosses more often (24.1% against 15.4%). The
# CTT values for each year, with k recalibrated, add about 1 point (14.8%). Centring the lipid worth on apoB takes
# 3 points off (11.9%). The chance of a MACE-4 win by the full analysis moves from 42.6% to 39.3%, and the chance of a
# final win if the trial continues from 35.8% to 31.1%.
#
# **Compared with the company's own lipid math.** Management says the lipid changes seen in BROADWAY predict an 18% to
# 22% risk reduction in PREVAIL (HR 0.78 to 0.82), whether one uses LDL-C, non-HDL-C or apoB (fireside chat after the
# AHA 2026 meeting; company statement). The code below runs this model with the company's implicit choices: the full
# statin-based benefit per mmol/L (k = 1), LDL-C at face value and no year-1 lag.

# %%
CO_SET = {"k_mean": 1.0, "k_sd": 0.0, "worth_mean": 1.0, "worth_sd": 0.0, "lag": False}  # the company's implicit choices
co = forecast({**BASE, **CO_SET})  # same draws
CO_HR4 = float(np.exp(wq(co["lhr4_int"][co["works"]], co["wt"][co["works"]], [50])[0]))  # median true MACE-4 HR at the interim, drug works
CO_STOP, CO_WIN = 100 * wmean(co["stop"], co["wt"]), 100 * wmean(co["success"], co["wt"])  # stop and win chances
print(f"Company-style choices: median true MACE-4 HR {CO_HR4:.3f}; stop {CO_STOP:.1f}%; win by the full analysis {CO_WIN:.1f}%")  # print
check("co_hr4", CO_HR4, 0.801, 0.001)  # quoted below
check("co_stop", CO_STOP, 79.2, 0.1)  # quoted below
check("co_win", CO_WIN, 94.0, 0.1)  # quoted below

# %% [markdown]
# **What it shows.** With these three choices, the model's median true MACE-4 HR at the interim is 0.801, inside the
# company's range, and the chances become 79.2% for a stop and 94.0% for a win by the full analysis (modelled). So the
# model reproduces the company's math. The gap to the main forecast (11.9% and 39.3%) comes from the three choices,
# which the main forecast measures instead: newer add-on drugs delivered 59% of the CTT benefit (Section 5.3), the
# benefit follows apoB (5.1), and the CTT benefit builds up over the first year (5.2).
#
# **Compared with the forecast of 3 December 2026.** The earlier work gave stop chances of 67% and 18% and win chances
# of 87% and 52% in two cases. This version gives one forecast: 12% and 39%. The appendix (Section A10) runs both earlier
# cases through this model and reproduces them within about 2 points. It shows that three assumptions explain the gap:
# the full statin-based benefit per mmol/L (instead of the 59% that newer add-on drugs delivered), LDL-C lowering of
# 36.5% held for the whole trial (instead of BROADWAY's measured fade to 24%), and, for the second case, LDL-C at face
# value without an apoB discount.
#
# **How to score at the interim readout (written before the readout).**
#
# 1. Record the outcome: stop for efficacy (1) or continue (0). Brier score = (outcome − 0.119)².
# 2. If stopped: record the observed MACE-4 and MACE-3 HRs. Score whether the MACE-4 HR falls in the frozen 80% range
#    for a stop (0.790-0.857). Record the event counts against 1,087-1,337.
# 3. If stopped: note that the observed HR likely overstates the truth by about 0.06 (Section 10).
# 4. If continued: no HR is disclosed. Update the chance of a final win to the frozen 31% (53% if the company later
#    confirms a futility rule like dal-OUTCOMES'). Do not change the frozen file.
# 5. If the trial stops for futility: score it against the conditional 37.7% of Section 10 and record that the main
#    forecast left futility out. A stop for harm is not modelled; record it as a model failure.
# 6. Score v01 (0.105) and the two cases of 3 December (appendix A10) the same way, for the record.
#
# **How to score at the full-analysis readout (written before the readout).**
#
# 1. Record the MACE-4 result: win (p below the final bar) or not. Brier score against 0.311 (the chance given a
#    continue).
# 2. Score the observed MACE-4 HR against the frozen 80% range for the final if the trial continued (0.870-1.006).
# 3. Score the observed MACE-3 HR and the event counts in the same way.
# 4. Compare the observed HR with the true-HR forecast and note the lipid data (LDL-C and apoB over time), which test
#    Section 5 directly.
#
# **Assumptions table.**
#
# | Assumption | Value | What it changes | Source |
# |---|---|---|---|
# | Year-1 pooled MACE-4 rate | 4.5 per 100 PY | event timing | investor presentation 4 Nov 2026, slide 26 (read off a chart) |
# | Later MACE-4 rate | 3.0-4.2 per 100 PY | event counts and timing | modelling choice ("lower than expected", press release 7 May 2026) |
# | Other exits | 2% a year | event counts | modelling choice |
# | Enrolment | even, March 2022 to April 2024 | follow-up mix of events | modelling choice; dates from press release 7 May 2026 |
# | Interim date | 1 Nov to 31 Dec 2026 | event counts | company statement (4Q 2026) |
# | Final/interim events | 1.25-1.30 | final power | company statement (transcript 30 Nov 2026) |
# | Year-1 LDL-C fall | 31.5% | year-1 effect | BROADWAY Table 2 (observed); day-30 value used from day 0 (modelling choice) |
# | LDL-C fall after year 1 | 24.0-30.2%, losing 0-4% a year | later effect | modelling choice from BROADWAY days 270-365 |
# | Lipid worth | 0.78 ± 0.15, cut at 1.0 | effect size | apoB/LDL-C ratios from BROADWAY and VESALIUS-CV; per-apoB benefit ratio from Ference 2017 (observed); the formula is a modelling choice |
# | CTT rate ratios by year | Section 5.2 table | effect size and lag | CTT 2010 web appendix, Webfigure 1 (observed) |
# | Delivery factor k | 0.59 ± 0.20 | effect size | computed from five add-on trials with the same CTT table; spread is a modelling choice |
# | BROADWAY MACE-4 result | HR 0.79, log standard error 0.19 | weights of the worlds | BROADWAY NEJM 2025, p.59 (observed, exploratory) |
# | Chance of no benefit | 10% | effect size | modelling choice |
# | MACE-3 share of MACE-4 | 0.50-0.65 | MACE-3 power, correlation | modelling choice from Section 6 table |
# | MACE-3 log ratio to MACE-4 | 1.23 ± 0.16 | MACE-3 effect | six outcome trials, Section 5.6 (observed HRs; spread a modelling choice) |
# | Stroke share of the hard events | 0.32 | MACE-4 effect | REVEAL Figure 2 (observed) |
# | MACE-4 interim bar | p < 0.01 two-sided | stop chance | company statement (p < 0.01); sidedness a modelling choice |
# | MACE-3 interim bar | O'Brien-Fleming-type at t | stop chance | modelling choice; the company says it is lower than MACE-4's (transcript 9 Jun 2026) |
# | Final bar | keeps 2.5% one-sided overall | win chance | modelling choice |
#
# **Honesty about limits.** The data cannot tell us: the real event target; the MACE-3 threshold; whether apoB or
# LDL-C measures obicetrapib's benefit; whether the year-2 drop in the blinded rate is the drug; whether the DSMB will
# use its discretion. The main model leaves out a futility stop (appendix A7 tries a dal-OUTCOMES-type rule), a DSMB
# that continues despite crossing (also A7), and any Lp(a) benefit.
#
# **What would change this view.** Any disclosed boundary detail; the PREVAIL design paper or analysis plan; apoB and
# LDL-C data beyond one year; an outcome result for another CETP inhibitor; a numeric blinded rate by year and event type.
#
# **What Section 12 showed.** The frozen forecast (v02) is a 12% chance of a stop at the interim and a 39% chance of a
# MACE-4 win by the full analysis (31% if the trial continues). v01 and the two cases of 3 December stay on record. The checklists above say how to score it at each readout.

# %% [markdown]
# ## Section 13. Sources
#
# **Primary sources used (with status).**
#
# | Source | Status | Used for | Link |
# |---|---|---|---|
# | ClinicalTrials.gov NCT05202509 | registry entry (status UNKNOWN; last-verified date not retrieved) | design, enrolment | https://clinicaltrials.gov/study/NCT05202509 |
# | NewAmsterdam press release, 7 May 2026 (Q1 results) | company statement | enrolment dates, year-2 rate "lower than expected", timing | https://finviz.com/news/351832/newamsterdam-pharma-provides-corporate-update-and-reports-first-quarter-financial-results |
# | NewAmsterdam press release, 4 Nov 2026 (Q3 results) | company statement | interim trigger in 4Q 2026, EU approval | https://finviz.com/news/415306/newamsterdam-pharma-provides-corporate-update-and-reports-third-quarter-financial-results |
# | NewAmsterdam investor presentation, 4 Nov 2026, slides 15, 21, 25, 26 | company statement; slide 26 read off a chart | baseline lipids, blinded rate, CETP trials | https://ir.newamsterdampharma.com/ (project file e391b584) |
# | NewAmsterdam Investor Day, 5 Aug 2026, slides 87, 88, 89, 95 | company statement | endpoint change, event numbers, follow-up, BROADWAY landmark split, comparator rates | https://ir.newamsterdampharma.com/ |
# | Transcript, Evercore ISI HealthCONx, 30 Nov 2026 | company statement | p < 0.01, 25-30% more events, follow-up | https://www.investing.com/news/transcripts/newamsterdam-pharma-at-healthconx-interim-data-could-speed-launch-93CH-5056720 |
# | PREVAIL update call, 7 May 2026 (FactSet CallStreet transcript, filed as "Q1 2026 Earnings Call") | company statement | interim plan, DSMB discretion, only "continue" disclosed, power for 15% | supplied file |
# | Goldman Sachs Global Healthcare Conference, 9 Jun 2026 (FactSet CallStreet transcript) | company statement | MACE-3 must also hit, with a lower bar; about 20% more events; original 20% design | supplied file |
# | Fireside chat after the AHA 2026 meeting (AlphaSense transcript, undated) | company statement | only "continue" disclosed; the company's lipid math (18-22%); non-HDL-C view | supplied file |
# | NewAmsterdam Form 10-Q for the quarter ended 30 Sep 2026 | company filing | DSMB criteria for efficacy or futility; completion end 2027; MACE wording | https://www.sec.gov/ (SEC accession 0001193125-26-446228) |
# | Nicholls SJ et al. BROADWAY. NEJM 2025;393:51-62 | peer-reviewed | lipid path, baseline, exploratory MACE | https://doi.org/10.1056/NEJMoa2415820 |
# | Nicholls SJ et al. Pooled MACE analysis. JACC 2025;86:1046-56 | peer-reviewed | context | https://doi.org/10.1016/j.jacc.2025.07.056 |
# | CTT Collaboration. Lancet 2010;376:1670-81, and its web appendix (Webfigure 1) | peer-reviewed | benefit per mmol/L by event type and year | https://doi.org/10.1016/S0140-6736(10)61350-5 |
# | Ference BA et al. JAMA 2017;318:947-56, and its supplement | peer-reviewed | lipid worth (apoB against LDL-C) | https://doi.org/10.1001/jama.2017.11467 |
# | HPS3/TIMI55-REVEAL. NEJM 2017;377:1217-27 | peer-reviewed | CETP check, event table | https://doi.org/10.1056/NEJMoa1706444 |
# | Lincoff AM et al. ACCELERATE. NEJM 2017;376:1933-42 | peer-reviewed | CETP check, event table | https://doi.org/10.1056/NEJMoa1609581 |
# | Barter PJ et al. ILLUMINATE. NEJM 2007;357:2109-22, and its supplement | peer-reviewed | CETP check (off-target harm) | https://doi.org/10.1056/NEJMoa0706628 |
# | Schwartz GG et al. dal-OUTCOMES. NEJM 2012;367:2089-99, and its supplementary appendix | peer-reviewed | CETP check (no lipid change); DSMB futility rule (appendix A7) | https://doi.org/10.1056/NEJMoa1206797 |
# | Sabatine MS et al. FOURIER. NEJM 2017;376:1713-22 | peer-reviewed | calibration, endpoint change, event table | https://doi.org/10.1056/NEJMoa1615664 |
# | Schwartz GG et al. ODYSSEY OUTCOMES. NEJM 2018;379:2097-107 | peer-reviewed | calibration, event table | https://doi.org/10.1056/NEJMoa1801174 |
# | Cannon CP et al. IMPROVE-IT. NEJM 2015;372:2387-97 | peer-reviewed | calibration, event table | https://doi.org/10.1056/NEJMoa1410489 |
# | Nissen SE et al. CLEAR Outcomes. NEJM 2023;388:1353-64 | peer-reviewed | calibration, event table | https://doi.org/10.1056/NEJMoa2215024 |
# | Bhatt DL et al. REDUCE-IT. NEJM 2019;380:11-22 | peer-reviewed | event table | https://doi.org/10.1056/NEJMoa1812792 |
# | Bohula EA et al. VESALIUS-CV. NEJM 2026;394:117-28 | peer-reviewed | calibration, apoB ratio, event table | https://doi.org/10.1056/NEJMoa2514428 |
# | Nicholls SJ et al. BROADWAY/BROOKLYN design. Am Heart J 2024;274:32-45 | peer-reviewed (not in hand) | - | https://doi.org/10.1016/j.ahj.2024.05.002 |
# | EMA, Ubeslo (obicetrapib) | regulator | EU approval context | https://www.ema.europa.eu/en/medicines/human/EPAR/ubeslo |
#
# All DOIs above were checked: the NEJM, Lancet and JACC DOIs appear in the PDFs in hand; the Am Heart J and JACC DOIs
# were resolved on Crossref on 8 December 2026.
#
# **Missing sources (please supply).** The report uses a weaker source, or none, for these:
#
# 1. A PDF print of the ClinicalTrials.gov record (with its last-verified date) and of the EU CTR/EudraCT 2021-005092-39 record.
# 2. Optional, for the event table: SPIRE-1/2, ORION-4 results when published.
#
# Supplied on 8 December 2026 and now used: the CTT 2010 web appendix, the Investor Day deck as a PDF, Ference et al.
# 2017 with its supplement, ILLUMINATE and dal-OUTCOMES with their supplements, the transcripts of 7 May 2026, 9 June 2026 and the post-AHA fireside chat, and the Q3 2026
# 10-Q. There was no Q3 2026 call; the Q3 update was the press release of 4 November 2026 and the 10-Q.

# %%
print(f"Main report {VERSION} finished. Figures: {FIG_NO}. Results saved to {OUT_DIR / 'results_main.json'}.")  # end of run
