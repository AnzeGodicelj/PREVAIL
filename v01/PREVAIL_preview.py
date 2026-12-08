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
# # PREVAIL forecast: short preview
#
# **Preview, version v01.** Frozen on 8 December 2026. No PREVAIL outcome data are public on this date.
#
# This preview gives the key findings of the main report in about 20 pages. It has its own data and code (copied from
# the main report) and runs on its own. Its last section checks that its numbers match the main report.
#
# **What changed in version 01.** First version under the new brief: a new, independent analysis from primary sources.
# Every forecast number changed compared with the work of 3 December 2026.
#
# **The answer in one paragraph.** PREVAIL compares obicetrapib with placebo in 9,541 patients with atherosclerotic
# disease. We forecast a **10% chance that the trial stops for efficacy at the interim** (DSMB review, 1Q 2027) and a
# **43% chance of a win on the primary endpoint (MACE-4) by the full analysis**. If the trial continues, the chance of a
# final win is 36%. All three numbers are modelled. The main reason the chances are modest: the lipid evidence predicts a
# true hazard ratio near 0.91, while a stop needs an observed hazard ratio of about 0.86 or lower on MACE-4 and about
# 0.85 on MACE-3.

# %% [markdown]
# ## Section P0. Settings and tools
#
# **The question.** Which settings control the numbers?
#
# **Why it matters.** The reader can change a setting and re-run the preview.
#
# **What we do.** We set the seeds, the number of simulated worlds, the colours and the chart tools. These are the same
# as in the main report.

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

VERSION = "v01"  # version of this delivery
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

FIG_DIR = Path("figures_preview")  # folder for this notebook's charts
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
# ## Section P1. How many events, and when
#
# **The question.** How many MACE-4 events will the interim and the full analysis include?
#
# **Why it matters.** In an event-driven trial, the number of events (first heart attacks, strokes, coronary deaths
# and coronary revascularizations), not the number of patients, sets the power. The event targets are not public.
#
# **What we do.** We follow 26 monthly enrolment groups (March 2022 to April 2024). Each patient has a first-event rate
# of 4.5 per 100 patient-years in year 1 (the company's blinded chart) and 3.0 to 4.2 later (the company said "lower than
# expected"; the range is a modelling choice). We add up the expected events on each day.
#
# **Toy example: an event-driven trial.** 1,000 patients with 5 events per 100 patient-years reach 100 events in about
# 2.1 years; at 4 per 100 patient-years they need about 2.6 years. The event target fixes the evidence; the rate fixes
# the date.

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
# **What it shows.** The 4Q 2026 interim window holds about 1,065 to 1,360 MACE-4 events (modelled). The final adds
# 25-30% (company statement).
#
# **What Section P1 showed.** The interim will include about 1,065 to 1,360 MACE-4 events and the final 25-30% more.
# A lower event rate delays the analysis; it does not weaken it.

# %% [markdown]
# ## Section P2. The expected effect
#
# **The question.** What hazard ratio should we expect from obicetrapib's lipid lowering?
#
# **Why it matters.** The chance of a stop depends mostly on the true hazard ratio (HR: how fast events happen on
# obicetrapib, compared with placebo).
#
# **What we do.** Four steps. (1) BROADWAY gives obicetrapib's placebo-adjusted LDL-C fall: 31.5% averaged over year 1,
# 24-30% later. apoB falls only 0.57 times as much. (2) The Cholesterol Treatment Trialists' (CTT) meta-analysis gives
# the risk cut per mmol/L of LDL-C, smaller in year 1 than later (the lag). (3) Five newer add-on drugs delivered on
# average 64% of the CTT-predicted benefit (the delivery factor k). (4) BROADWAY's own noisy MACE result (HR 0.79)
# reweights the simulated worlds a little toward a working drug.
#
# **Toy example: the LDL-to-risk relationship with a lag.** A drug lowers LDL-C by 0.5 mmol/L. In year 1 the rate ratio
# is 0.88^0.5 = 0.94; later it is 0.77^0.5 = 0.88. A trial with 30% of its events in year 1 sees an HR of about 0.90.

# %%
toy_ldl, toy_fall = 103.0, 0.30  # toy: baseline LDL-C (mg/dL) and placebo-adjusted fall (fraction)
MGDL_PER_MMOL = 38.67  # unit conversion for cholesterol, mg/dL per mmol/L
print(f"Toy: {toy_ldl:.0f} mg/dL x {toy_fall:.0%} = {toy_ldl*toy_fall:.1f} mg/dL = {toy_ldl*toy_fall/MGDL_PER_MMOL:.2f} mmol/L")  # toy

# %%
toy_d = 0.5  # toy: LDL-C lowering, mmol/L
toy_hr_y1, toy_hr_late = 0.88 ** toy_d, 0.77 ** toy_d  # toy: rate ratios in year 1 and later
toy_hr = np.exp(0.3 * np.log(toy_hr_y1) + 0.7 * np.log(toy_hr_late))  # toy: event-weighted hazard ratio
print(f"Toy: year 1 {toy_hr_y1:.3f}, later {toy_hr_late:.3f}, trial HR {toy_hr:.3f}")  # toy result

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

# %%
CTT = pd.read_csv(io.StringIO("""event_type,rr_year1,rr_later,source
major coronary event (CHD death or non-fatal MI),0.84,0.78,CTT 2010 web appendix as shown on Investor Day slide 91 (company reproduction)
coronary revascularization,0.88,0.75,CTT 2010 web appendix as shown on Investor Day slide 91 (company reproduction)
stroke,0.96,0.77,CTT 2010 web appendix as shown on Investor Day slide 91 (company reproduction)
major vascular event,0.88,0.77,CTT 2010 web appendix as shown on Investor Day slide 91 (company reproduction)
"""))  # rate ratio per 1 mmol/L LDL-C lowering, year 0-1 and year 1-2 (later years set equal to year 1-2: modelling choice)
display(CTT)  # show the table
BETA = {"mce": np.log(CTT.rr_year1[0]), "mce_late": np.log(CTT.rr_later[0]),
        "rev": np.log(CTT.rr_year1[1]), "rev_late": np.log(CTT.rr_later[1]),
        "stroke": np.log(CTT.rr_year1[2]), "stroke_late": np.log(CTT.rr_later[2])}  # log rate ratio per mmol/L

# %%
fig, ax = plt.subplots()  # one chart
d_grid = np.linspace(0, 1.5, 61)  # LDL-C lowering, mmol/L
for rr, colour, label in [(0.88, GOLD, "Year 0-1: 0.88 per mmol/L"), (0.77, TEXT, "Year 1-2 and later: 0.77 per mmol/L")]:  # two lines
    ax.plot(d_grid, 100 * (1 - rr ** d_grid), color=colour, lw=1.6)  # risk reduction in percent
    ax.text(1.52, 100 * (1 - rr ** 1.5), label, color=colour, va="center", fontsize=8)  # direct label
lo, hi = 100 * (1 - 0.80 ** d_grid), 100 * (1 - 0.76 ** d_grid)  # band: CTT 95% CI of the overall 0.78 (0.76-0.80)
ax.fill_between(d_grid, lo, hi, color=BACK, alpha=0.3, lw=0)  # band for the overall estimate
ax.axvline(BASE_LDL_MMOL * LDL_YEAR1 / 100, color=NOTE, ls="--", lw=0.8)  # obicetrapib year-1 LDL-C lowering in PREVAIL
ax.text(BASE_LDL_MMOL * LDL_YEAR1 / 100 + 0.02, 3, "Obicetrapib, year 1\n(LDL-C at face value)", color=NOTE, fontsize=7.5)  # label
ax.set_xlim(0, 2.25)  # x range, room for labels
ax.set_ylim(0, 35)  # y range
ax.set_xlabel("LDL-C lowering (mmol/L)")  # x axis
ax.set_ylabel("Fewer major vascular events (%)")  # y axis
show_plot("ctt_lag",
          "The same LDL-C lowering cuts events about half as much in year 1 as in later years. Lines show the CTT 2010 "
          "reduction in major vascular events by LDL-C lowering: gold = year 0-1 (rate ratio 0.88 per mmol/L), black = "
          "year 1-2 (0.77 per mmol/L). The grey band is the overall CTT estimate across all years with its 95% confidence "
          "interval (0.78, 0.76-0.80 per mmol/L; 26 trials, about 170,000 patients). The dashed line marks obicetrapib's "
          "year-1 LDL-C lowering in PREVAIL if LDL-C counts at face value (0.84 mmol/L). Observed (CTT); the dashed line is modelled.",
          "CTT Collaboration, Lancet 2010;376:1670-81, Summary; year values from Investor Day 5 Aug 2026, slide 91 "
          "(company reproduction of the CTT 2010 web appendix).")  # save and caption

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
ADDON["w_year1"] = 1 / ADDON.fu_years  # share of events in year 1, about 1 / follow-up (modelling choice)
ADDON["pred_lhr"] = ADDON.ldl_diff_mmol * (ADDON.w_year1 * np.log(0.88) + (1 - ADDON.w_year1) * np.log(0.77))  # CTT prediction with lag
ADDON["obs_lhr"] = np.log(ADDON.hr)  # observed log HR
ADDON["se_lhr"] = (np.log(ADDON.high95) - np.log(ADDON.low95)) / (2 * 1.96)  # its standard error from the 95% CI
ADDON["k"] = ADDON.obs_lhr / ADDON.pred_lhr  # delivery factor of each trial
ADDON["se_k"] = ADDON.se_lhr / ADDON.pred_lhr.abs()  # its standard error
wts = 1 / ADDON.se_k ** 2  # inverse-variance weights
K_FIXED = float(np.sum(wts * ADDON.k) / np.sum(wts))  # pooled delivery factor
Q = float(np.sum(wts * (ADDON.k - K_FIXED) ** 2))  # heterogeneity statistic
TAU2 = max(0.0, (Q - (len(ADDON) - 1)) / (np.sum(wts) - np.sum(wts ** 2) / np.sum(wts)))  # between-trial variance (DerSimonian-Laird)
wts_re = 1 / (ADDON.se_k ** 2 + TAU2)  # random-effects weights
K_MEAN = float(np.sum(wts_re * ADDON.k) / np.sum(wts_re))  # random-effects mean delivery factor
K_SE = float(np.sqrt(1 / np.sum(wts_re)))  # its standard error
K_SD = float(np.std(ADDON.k, ddof=1))  # spread for a new drug class: the plain spread of the five trial values (modelling choice)
show_cols = ["trial", "ldl_diff_mgdl", "fu_years", "hr", "low95", "high95", "pred_lhr", "k"]  # columns to show
display(ADDON[show_cols].assign(pred_hr=np.exp(ADDON.pred_lhr)).round(3))  # show the table
print(f"Delivery factor k: mean {K_MEAN:.2f} (standard error {K_SE:.2f}), spread of the five trials (SD) {K_SD:.2f}; "
      f"heterogeneity Q = {Q:.1f} on 4 degrees of freedom, between-trial variance {TAU2:.3f}")  # print
check("k_mean", K_MEAN, 0.64, 0.01)  # quoted below
check("k_sd", K_SD, 0.22, 0.01)  # quoted below
check("k_min", ADDON.k.min(), 0.56, 0.005)  # quoted below
check("k_max", ADDON.k.max(), 1.10, 0.005)  # quoted below
check("k_se", K_SE, 0.08, 0.005)  # quoted below
check("Q", Q, 2.0, 0.05)  # quoted below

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
          "CTT 2010 by-year values from Investor Day 5 Aug 2026, slide 91.")  # save and caption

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
    w1 = np.minimum(1, 1 / CETP.fu_years)  # share of events in year 1
    CETP[f"pred_hr_{col}"] = np.exp(K_MEAN * dm * (w1 * np.log(0.88) + (1 - w1) * np.log(0.77)))  # prediction with k
display(CETP[["trial", "lipid_fall_mgdl_low", "lipid_fall_mgdl_high", "fu_years", "hr", "low95", "high95",
              "pred_hr_low", "pred_hr_high"]].round(3))  # show the check
REVEAL_PRED = float(CETP.pred_hr_low[0])  # REVEAL predicted HR
check("reveal_pred", REVEAL_PRED, 0.94, 0.005)  # quoted below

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

# %% [markdown]
# **What it shows.** Obicetrapib keeps a sizeable LDL-C fall, but its apoB fall is small. Newer add-on drugs delivered
# about 64% of the statin-based benefit per mmol/L (spread 0.22 across five trials). The same method predicts REVEAL
# (anacetrapib) well: 0.94 predicted against 0.93 observed.
#
# **What Section P2 showed.** The lipid evidence points to a true MACE-4 hazard ratio near 0.91 at the interim, with an
# 80% range of about 0.88 to 0.95 when the drug works (Section P5).

# %% [markdown]
# ## Section P3. Baseline LDL-C and placebo event rates in recent outcome trials
#
# **The question.** How do placebo event rates in recent lipid-lowering outcome trials relate to their baseline LDL-C?
#
# **Why it matters.** The company says PREVAIL's blinded event rates are lower than in other trials. This table puts the
# published numbers side by side.
#
# **What we do.** We type in, from each paper, the control arm's baseline LDL-C, follow-up and event counts, and convert
# them to events per 100 patient-years (PY).
#
# **Toy example: a count to a rate.** 120 events in 1,000 patients over a median of 3 years is 120 / 3,000 = 4.0 events
# per 100 patient-years.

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
# **What it shows.** Control-arm 3-point rates run from 1.7 (VESALIUS-CV) to 4.0 per 100 patient-years (ODYSSEY
# OUTCOMES). Baseline LDL-C does not predict the rate (correlation −0.26 across 8 trials); population risk does.
# PREVAIL's blinded year-1 MACE-4 rate (4.5, both arms) is ordinary. The second chart shows why a lower blinded rate in
# year 2 cannot prove a drug effect: a pooled rate is the average of both arms, so a lower placebo rate and a stronger drug
# effect give the same pooled number.
#
# **What Section P3 showed.** In recent outcome trials, the placebo event rate depends on who is enrolled, not on
# baseline LDL-C. PREVAIL's blinded rate does not, by itself, signal a drug effect.

# %% [markdown]
# ## Section P4. The interim bar
#
# **The question.** Which observed hazard ratios clear the interim bar?
#
# **Why it matters.** A stop needs MACE-4 at p < 0.01 (company statement) and a significant MACE-3 (threshold not public).
#
# **What we do.** We compute the observed HR needed at 1,200 MACE-4 and 690 MACE-3 events for several plausible
# group-sequential rules. The main forecast uses p < 0.01 two-sided for MACE-4 and an O'Brien-Fleming-type bar for
# MACE-3.
#
# **Toy example: two looks.** Testing twice at p < 0.05 gives an 8% false-win chance, not 5%. A stricter bar at the first
# look keeps the total at 5%.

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
# **What it shows.** MACE-4 needs an observed HR of 0.862 or lower; MACE-3 needs 0.845 (O'Brien-Fleming-type) or 0.822
# (p < 0.01). The final MACE-4 test then needs two-sided p < 0.049.
#
# **What Section P4 showed.** The interim bar is an observed HR of about 0.86 for MACE-4 and 0.82-0.85 for MACE-3.

# %% [markdown]
# ## Section P5. The forecast
#
# **The question.** What are the chances of a stop at the interim and of a win by the full analysis?
#
# **Why it matters.** These are the two decisions forecast here.
#
# **What we do.** We simulate 200,000 possible worlds. Each draws every uncertain input, computes the true hazard ratios,
# and draws noisy test results at the interim and the final.
#
# **Toy example: noise around the truth.** With 1,200 events, the standard error of a log hazard ratio is 2/√1,200 =
# 0.058. A true HR of 0.91 gives an observed HR between about 0.81 and 1.02 in 95% of trials.

# %%
toy_se = 2 / np.sqrt(1200)  # toy: standard error of a log HR with 1,200 events
toy_lo, toy_hi = np.exp(np.log(0.91) + np.array([-1.96, 1.96]) * toy_se)  # toy: 95% range of the observed HR
print(f"Toy: true HR 0.91, observed HR between {toy_lo:.2f} and {toy_hi:.2f} in 95% of trials")  # toy result
check("toy_obs_lo", toy_lo, 0.81, 0.005)  # quoted above
check("toy_obs_hi", toy_hi, 1.02, 0.005)  # quoted above

# %%
P_NULL = 0.10  # chance that obicetrapib has no benefit at all (modelling choice)
S3_LO, S3_HI = 0.50, 0.65  # MACE-3 share of MACE-4 events (modelling choice from the Section 6 table)
STROKE_SHARE = float(489 / (1048 + 489))  # stroke share of MACE-3: REVEAL placebo, ischaemic stroke / (coronary death or MI + stroke)
BASE = dict(lam2_lo=LAM2_LO, lam2_hi=LAM2_HI, ratio_lo=1.25, ratio_hi=1.30, l_late_lo=L_LATE_LO, l_late_hi=L_LATE_HI,
            att_lo=ATT_LO, att_hi=ATT_HI, m_lo=M_LOW, m_hi=1.0, k_mean=K_MEAN, k_sd=K_SD, p_null=P_NULL,
            s3_lo=S3_LO, s3_hi=S3_HI, rule4="p01_two_sided", rule3="obrien_fleming", lag=True,
            ldl_year1=LDL_YEAR1, use_broadway=True, rho_scale=1.0)  # main settings; Section 11 changes one at a time
rng = np.random.default_rng(SEED)  # the model's random stream
DRAWS = {name: rng.random(N_WORLDS) for name in ["lam2", "date", "ratio", "l_late", "att", "m", "s3", "null"]}  # uniform draws
DRAWS.update({name: rng.standard_normal(N_WORLDS) for name in ["k", "e4", "e3", "e4_inc", "e3_inc"]})  # Normal draws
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
    worth = s["m_lo"] + (s["m_hi"] - s["m_lo"]) * d["m"]  # lipid worth
    dmmol = BASE_LDL_MMOL * pct / 100 * worth[:, None]  # effective LDL-C lowering by year, mmol/L
    k = np.clip(s["k_mean"] + s["k_sd"] * d["k"], 0, None)  # delivery factor
    first = 1 if s["lag"] else 0  # with the lag, year 1 uses the year 0-1 values
    def beta(kind):  # log rate ratio per mmol/L by follow-up year
        return np.array([BETA[kind] if (y == 0 and first) else BETA[kind + "_late"] for y in range(6)])  # 6 years
    def lhr(w, kind):  # event-weighted log HR for one event type
        return k * np.sum(w * dmmol * beta(kind)[None, :], axis=1)  # sum over follow-up years
    s3 = s["s3_lo"] + (s["s3_hi"] - s["s3_lo"]) * d["s3"]  # MACE-3 share of MACE-4 events
    works = d["null"] >= s["p_null"]  # worlds where the drug has its lipid-based benefit
    dm_bw = BW_BASE_MMOL * s["ldl_year1"] / 100 * worth  # BROADWAY year-1 effective LDL-C lowering, mmol/L
    b1 = {kind: BETA[kind] if s["lag"] else BETA[kind + "_late"] for kind in ("mce", "rev", "stroke")}  # year-1 log rate ratios
    lhr_bw = k * dm_bw * (s3 * (STROKE_SHARE * b1["stroke"] + (1 - STROKE_SHARE) * b1["mce"]) + (1 - s3) * b1["rev"])  # predicted BROADWAY log HR
    lhr_bw = np.where(works, lhr_bw, 0.0)  # no benefit in null worlds
    wt = np.exp(-0.5 * ((LHR_BW_OBS - lhr_bw) / SE_BW) ** 2) if s["use_broadway"] else np.ones(n)  # weight from BROADWAY's result
    out = {"wt": wt / wt.mean(), "lhr_bw": lhr_bw}  # results; weights scaled to average 1
    for tag, w in [("int", w_int), ("inc", w_inc), ("fin", w_fin)]:  # interim, added, final events
        l3 = STROKE_SHARE * lhr(w, "stroke") + (1 - STROKE_SHARE) * lhr(w, "mce")  # MACE-3 log HR
        l4 = s3 * l3 + (1 - s3) * lhr(w, "rev")  # MACE-4 log HR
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
check("p_works_post", P_WORKS_POST * 100, 92.5, 0.1)  # quoted in Section 5
check("k_post", K_POST, 0.66, 0.01)  # quoted in Section 5
print(f"Stop at interim: {P_STOP:.1%} (±{MC(P_STOP):.1%} Monte Carlo)")  # print
print(f"MACE-4 crosses: {P_CROSS4:.1%}; MACE-3 crosses: {P_CROSS3:.1%}")  # print
print(f"Win on MACE-4 by the full analysis: {P_SUCCESS:.1%}; win at the final if the trial continues: {P_WIN_IF_CONT:.1%}")  # print
check("p_stop", P_STOP * 100, 10.5, 0.1)
check("p_cross4", P_CROSS4 * 100, 18.2, 0.1)  # quoted in Sections 9 and 12
check("p_cross3", P_CROSS3 * 100, 15.4, 0.1)  # quoted in Sections 9 and 12  # quoted in Sections 9 and 12
check("p_success", P_SUCCESS * 100, 42.6, 0.1)  # quoted in Sections 9 and 12
check("p_win_if_cont", P_WIN_IF_CONT * 100, 35.8, 0.1)  # quoted in Sections 9 and 12

# %%
P_NULL = 0.10  # chance that obicetrapib has no benefit at all (modelling choice)
S3_LO, S3_HI = 0.50, 0.65  # MACE-3 share of MACE-4 events (modelling choice from the Section 6 table)
STROKE_SHARE = float(489 / (1048 + 489))  # stroke share of MACE-3: REVEAL placebo, ischaemic stroke / (coronary death or MI + stroke)
BASE = dict(lam2_lo=LAM2_LO, lam2_hi=LAM2_HI, ratio_lo=1.25, ratio_hi=1.30, l_late_lo=L_LATE_LO, l_late_hi=L_LATE_HI,
            att_lo=ATT_LO, att_hi=ATT_HI, m_lo=M_LOW, m_hi=1.0, k_mean=K_MEAN, k_sd=K_SD, p_null=P_NULL,
            s3_lo=S3_LO, s3_hi=S3_HI, rule4="p01_two_sided", rule3="obrien_fleming", lag=True,
            ldl_year1=LDL_YEAR1, use_broadway=True, rho_scale=1.0)  # main settings; Section 11 changes one at a time
rng = np.random.default_rng(SEED)  # the model's random stream
DRAWS = {name: rng.random(N_WORLDS) for name in ["lam2", "date", "ratio", "l_late", "att", "m", "s3", "null"]}  # uniform draws
DRAWS.update({name: rng.standard_normal(N_WORLDS) for name in ["k", "e4", "e3", "e4_inc", "e3_inc"]})  # Normal draws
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
    worth = s["m_lo"] + (s["m_hi"] - s["m_lo"]) * d["m"]  # lipid worth
    dmmol = BASE_LDL_MMOL * pct / 100 * worth[:, None]  # effective LDL-C lowering by year, mmol/L
    k = np.clip(s["k_mean"] + s["k_sd"] * d["k"], 0, None)  # delivery factor
    first = 1 if s["lag"] else 0  # with the lag, year 1 uses the year 0-1 values
    def beta(kind):  # log rate ratio per mmol/L by follow-up year
        return np.array([BETA[kind] if (y == 0 and first) else BETA[kind + "_late"] for y in range(6)])  # 6 years
    def lhr(w, kind):  # event-weighted log HR for one event type
        return k * np.sum(w * dmmol * beta(kind)[None, :], axis=1)  # sum over follow-up years
    s3 = s["s3_lo"] + (s["s3_hi"] - s["s3_lo"]) * d["s3"]  # MACE-3 share of MACE-4 events
    works = d["null"] >= s["p_null"]  # worlds where the drug has its lipid-based benefit
    dm_bw = BW_BASE_MMOL * s["ldl_year1"] / 100 * worth  # BROADWAY year-1 effective LDL-C lowering, mmol/L
    b1 = {kind: BETA[kind] if s["lag"] else BETA[kind + "_late"] for kind in ("mce", "rev", "stroke")}  # year-1 log rate ratios
    lhr_bw = k * dm_bw * (s3 * (STROKE_SHARE * b1["stroke"] + (1 - STROKE_SHARE) * b1["mce"]) + (1 - s3) * b1["rev"])  # predicted BROADWAY log HR
    lhr_bw = np.where(works, lhr_bw, 0.0)  # no benefit in null worlds
    wt = np.exp(-0.5 * ((LHR_BW_OBS - lhr_bw) / SE_BW) ** 2) if s["use_broadway"] else np.ones(n)  # weight from BROADWAY's result
    out = {"wt": wt / wt.mean(), "lhr_bw": lhr_bw}  # results; weights scaled to average 1
    for tag, w in [("int", w_int), ("inc", w_inc), ("fin", w_fin)]:  # interim, added, final events
        l3 = STROKE_SHARE * lhr(w, "stroke") + (1 - STROKE_SHARE) * lhr(w, "mce")  # MACE-3 log HR
        l4 = s3 * l3 + (1 - s3) * lhr(w, "rev")  # MACE-4 log HR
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
check("p_works_post", P_WORKS_POST * 100, 92.5, 0.1)  # quoted in Section 5
check("k_post", K_POST, 0.66, 0.01)  # quoted in Section 5
print(f"Stop at interim: {P_STOP:.1%} (±{MC(P_STOP):.1%} Monte Carlo)")  # print
print(f"MACE-4 crosses: {P_CROSS4:.1%}; MACE-3 crosses: {P_CROSS3:.1%}")  # print
print(f"Win on MACE-4 by the full analysis: {P_SUCCESS:.1%}; win at the final if the trial continues: {P_WIN_IF_CONT:.1%}")  # print
check("p_stop", P_STOP * 100, 10.5, 0.1)
check("p_cross4", P_CROSS4 * 100, 18.2, 0.1)  # quoted in Sections 9 and 12
check("p_cross3", P_CROSS3 * 100, 15.4, 0.1)  # quoted in Sections 9 and 12  # quoted in Sections 9 and 12
check("p_success", P_SUCCESS * 100, 42.6, 0.1)  # quoted in Sections 9 and 12
check("p_win_if_cont", P_WIN_IF_CONT * 100, 35.8, 0.1)  # quoted in Sections 9 and 12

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
check("hr4_med", HR4_MED, 0.913, 0.001)  # quoted below
check("hr3_med", HR3_MED, 0.917, 0.001)  # quoted below
check("hr4_p10", HR_TABLE_WORKS.loc["MACE-4 true HR, interim (drug works)", "10%"], 0.876, 0.001)
check("hr3_p10", HR_TABLE_WORKS.loc["MACE-3 true HR, interim (drug works)", "10%"], 0.880, 0.001)  # quoted in Section 12
check("hr3_p90", HR_TABLE_WORKS.loc["MACE-3 true HR, interim (drug works)", "90%"], 0.952, 0.001)  # quoted in Section 12  # quoted below
check("hr4_p90", HR_TABLE_WORKS.loc["MACE-4 true HR, interim (drug works)", "90%"], 0.950, 0.001)  # quoted below
check("d4i_med", float(EV_TABLE.loc["MACE-4 events, interim", "median"]), 1210, 1)  # quoted below

# %%
fig, ax = plt.subplots()  # one chart
bins = np.arange(0.78, 1.025, 0.005)  # 0.005-wide bins of HR
for key, colour, label, xlab in [("lhr4_int", GOLD, "MACE-4", 0.897), ("lhr3_int", TEXT, "MACE-3", 0.937)]:  # two series
    vals = np.exp(W[key][wk])  # true HR in worlds where the drug works
    hist, edges = np.histogram(vals, bins=bins, weights=WT[wk])  # weighted counts per bin
    share = 100 * hist / WT.sum()  # share of all (weighted) worlds, percent
    ax.step(edges[:-1], share, where="post", color=colour, lw=1.4)  # step line
    ax.text(xlab, share.max() * 0.97, label, color=colour, fontsize=8.5, ha="right" if label == "MACE-4" else "left")  # direct label beside the peak
ax.axvline(b.loc["p01_two_sided", "observed HR needed, MACE-4 (1,200 events)"], color=GOLD, ls="--", lw=0.9)  # MACE-4 bar
ax.text(0.858, 5.0, "MACE-4 bar:\nobserved HR 0.862", color=NOTE, fontsize=7.5, ha="right")  # its label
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

# %%
med_lam2 = LAM2_GRID[j_mid]  # typical later rate
med_pct = np.r_[LDL_YEAR1, (L_LATE_LO + L_LATE_HI) / 2 * (1 - (ATT_LO + ATT_HI) / 2) ** np.arange(0, 5)]  # typical LDL-C fall by year
med_dm = BASE_LDL_MMOL * med_pct / 100 * (M_LOW + 1) / 2  # typical effective lowering, mmol/L
s3_med = (S3_LO + S3_HI) / 2  # typical MACE-3 share
lhr4_year = K_MEAN * med_dm * np.array([s3_med * (STROKE_SHARE * (BETA["stroke"] if y == 0 else BETA["stroke_late"])
            + (1 - STROKE_SHARE) * (BETA["mce"] if y == 0 else BETA["mce_late"])) + (1 - s3_med) * (BETA["rev"] if y == 0 else BETA["rev_late"]) for y in range(6)])  # MACE-4 log HR by year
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

# %%
cont, sel_s = ~W["stop"], W["stop"]  # worlds that continue; worlds that stop
obs_stop = wq(np.exp(-2 * W["z4i"][sel_s] / np.sqrt(W["d4i"][sel_s])), WT[sel_s], [10, 50, 90])  # observed MACE-4 HR if stopped
obs_fin = wq(np.exp(-2 * W["z4f"][cont] / np.sqrt(W["d4f"][cont])), WT[cont], [10, 50, 90])  # observed MACE-4 HR at the final if continued
print(f"Observed MACE-4 HR if stopped: median {obs_stop[1]:.3f} (80% range {obs_stop[0]:.3f}-{obs_stop[2]:.3f})")  # print
print(f"Observed MACE-4 HR at the final if continued: median {obs_fin[1]:.3f} (80% range {obs_fin[0]:.3f}-{obs_fin[2]:.3f})")  # print
for name, value, quoted in [("stop_10", obs_stop[0], 0.785), ("stop_50", obs_stop[1], 0.828), ("stop_90", obs_stop[2], 0.856),
                            ("fin_10", obs_fin[0], 0.862), ("fin_50", obs_fin[1], 0.923), ("fin_90", obs_fin[2], 1.001)]:  # quoted in Section P7
    check(name, value, quoted, 0.001)  # stop if a quoted number moves

# %% [markdown]
# **What it shows.** A **10% chance of a stop at the interim** (10.5%) and a **43% chance of a MACE-4 win by the full
# analysis** (42.6%); 36% if the trial continues. The median true MACE-4 HR is 0.913 in the worlds where the drug works.
#
# **What Section P5 showed.** The stop chance is about 10% and the win chance by the full analysis about 43%, because the
# typical true effect (HR about 0.91) is weaker than the effect a stop needs to observe (about 0.86).

# %% [markdown]
# ## Section P6. What moves the answer
#
# **The question.** Which assumptions move the forecast most?
#
# **Why it matters.** It tells the reader which evidence to watch.
#
# **What we do.** We change one setting at a time, with the same random draws.
#
# **Toy example: ranking assumptions.** If one change moves a forecast by 15 points and another by 1 point, research the
# first one first.

# %%
print("Toy: changes of +25 and -5 points rank k before the MACE-3 bar.")  # toy result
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
        ("Lipid worth = apoB reading (0.71)", {"m_lo": M_LOW, "m_hi": M_LOW}),
        ("Lipid worth = LDL-C at face value (1.0)", {"m_lo": 1.0, "m_hi": 1.0}),
        ("No lag (year 1 like later years)", {"lag": False}),
        ("Without BROADWAY's MACE result", {"use_broadway": False}),
        ("No chance of zero benefit", {"p_null": 0.0}),
        ("20% chance of zero benefit", {"p_null": 0.20}),
        ("LDL-C fall after year 1 = 24.0%", {"l_late_lo": 24.0, "l_late_hi": 24.0}),
        ("LDL-C fall after year 1 = 32.6% (day 84)", {"l_late_lo": 32.6, "l_late_hi": 32.6})]  # one change at a time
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
QUOTED_11 = {("k = 1.0 (full statin benefit)", "stop at interim (%)"): 25,  # numbers quoted in the text below
             ("k = 0.5", "stop at interim (%)"): 4,
             ("MACE-4 bar Haybittle-Peto (p < 0.001)", "stop at interim (%)"): 5,
             ("MACE-3 bar p < 0.01 two-sided", "stop at interim (%)"): 7,
             ("No lag (year 1 like later years)", "stop at interim (%)"): 18,
             ("Lipid worth = apoB reading (0.71)", "stop at interim (%)"): 6,
             ("Lipid worth = LDL-C at face value (1.0)", "stop at interim (%)"): 15,
             ("Later event rate 3.0 (fewer events)", "stop at interim (%)"): 9,
             ("Later event rate 4.2 (more events)", "stop at interim (%)"): 12,
             ("Without BROADWAY's MACE result", "stop at interim (%)"): 9.5,
             ("k = 1.0 (full statin benefit)", "win by full analysis (%)"): 74,
             ("k = 0.5", "win by full analysis (%)"): 27,
             ("k = 1.0 (full statin benefit)", "win at final if continued (%)"): 65,
             ("k = 0.5", "win at final if continued (%)"): 24}  # (row, column): quoted value
for (row, col), quoted in QUOTED_11.items():  # check each quoted number
    check(f"sens {row} {col}", st.loc[row, col], quoted, 0.5)  # stop if a quoted number moves
check("sens_stop_min", SENS_TABLE["stop at interim (%)"].min(), 4.4, 0.1)  # lowest stop chance across rows
check("sens_stop_max", SENS_TABLE["stop at interim (%)"].max(), 25.4, 0.1)  # highest stop chance across rows
check("sens_win_min", SENS_TABLE["win by full analysis (%)"].min(), 26.9, 0.1)  # lowest win chance across rows
check("sens_win_max", SENS_TABLE["win by full analysis (%)"].max(), 73.7, 0.1)  # highest win chance across rows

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
          "The delivery factor k moves both chances most; the boundary rules move the stop chance; the event rate "
          "hardly matters. Teal dots: chance of a stop at the interim; gold diamonds: chance of a MACE-4 win by the full "
          "analysis; each row changes one setting of the main forecast (dashed lines). Each value uses the same 200,000 "
          "simulated worlds, so differences are not Monte Carlo noise. Modelled.",
          "Forecast in Sections 9 and 11.")  # save and caption

# %% [markdown]
# **What it shows.** The delivery factor k moves the answer most (stop 4% to 25%, win 27% to 74%), then the lipid worth
# (apoB against LDL-C) and the lag. The event rate hardly matters.
#
# **What Section P6 showed.** The forecast turns on how much benefit per mmol/L obicetrapib delivers. Under every single
# change, a stop stays unlikely.
#
# ## Section P7. Frozen forecast and scoring
#
# | Quantity | Forecast (8 Dec 2026, v01) |
# |---|---|
# | Stop for efficacy at the interim | 10% (10.5%) |
# | MACE-4 win by the full analysis | 43% (42.6%) |
# | Final win if the trial continues | 36% (35.8%) |
# | Observed MACE-4 HR if stopped | median 0.828, 80% range 0.785-0.856 |
# | Observed MACE-4 HR at the final if continued | median 0.923, 80% range 0.862-1.001 |
#
# **Scoring at the interim:** Brier score (outcome − 0.105)², where the outcome is 1 for a stop. If stopped, check the
# observed MACE-4 HR against 0.785-0.856. If continued, the chance of a final win becomes 36%.
#
# **What Section P7 showed.** The forecast is frozen with its date and a scoring rule written before the readout.

# %% [markdown]
# ## Section P8. Check against the main report
#
# **The question.** Do the preview's numbers match the main report's?
#
# **Why it matters.** The preview must not drift from the main report.
#
# **What we do.** We read the main report's saved results (`outputs/results_main.json`, written when the main report
# runs) and compare. Run the main report first.
#
# **Toy example: a match check.** 10.48% and 10.48% match; 10.48% and 10.9% do not.

# %%
MAIN_SAVED = json.loads((OUT_DIR / "results_main.json").read_text(encoding="utf-8"))  # the main report's frozen results
pairs = {"p_stop_interim": P_STOP, "p_win_by_full_analysis": P_SUCCESS, "p_win_at_final_if_continued": P_WIN_IF_CONT,
         "p_mace4_cross_interim": P_CROSS4, "p_mace3_cross_interim": P_CROSS3}  # preview values to compare
for key, value in pairs.items():  # each headline number
    assert abs(value - MAIN_SAVED[key]) < 1e-4, f"{key}: preview {value:.4f}, main {MAIN_SAVED[key]}"  # stop if they differ
    print(f"{key}: preview {value:.4f} = main {MAIN_SAVED[key]:.4f}")  # print the match
assert MAIN_SAVED["version"] == VERSION, "versions differ"  # same version
print("All preview numbers match the main report.")  # result

# %% [markdown]
# **What it shows.** Every headline number of the preview equals the main report's saved number.
#
# **What Section P8 showed.** The preview and the main report agree.
#
# ## Sources
#
# The preview uses the primary sources listed in the main report, Section 13: the BROADWAY, REVEAL, ACCELERATE,
# FOURIER, ODYSSEY OUTCOMES, IMPROVE-IT, CLEAR Outcomes, REDUCE-IT and VESALIUS-CV papers (NEJM), the CTT 2010
# meta-analysis (Lancet), NewAmsterdam's press releases of 7 May and 4 November 2026, its investor presentations of
# 5 August and 4 November 2026, the transcript of 30 November 2026 and the ClinicalTrials.gov record NCT05202509.
#
# - BROADWAY: https://doi.org/10.1056/NEJMoa2415820
# - CTT 2010: https://doi.org/10.1016/S0140-6736(10)61350-5
# - REVEAL: https://doi.org/10.1056/NEJMoa1706444
# - ACCELERATE: https://doi.org/10.1056/NEJMoa1609581
# - FOURIER: https://doi.org/10.1056/NEJMoa1615664
# - ODYSSEY OUTCOMES: https://doi.org/10.1056/NEJMoa1801174
# - IMPROVE-IT: https://doi.org/10.1056/NEJMoa1410489
# - CLEAR Outcomes: https://doi.org/10.1056/NEJMoa2215024
# - REDUCE-IT: https://doi.org/10.1056/NEJMoa1812792
# - VESALIUS-CV: https://doi.org/10.1056/NEJMoa2514428
# - PREVAIL registry: https://clinicaltrials.gov/study/NCT05202509
# - Transcript of 30 Nov 2026: https://www.investing.com/news/transcripts/newamsterdam-pharma-at-healthconx-interim-data-could-speed-launch-93CH-5056720
# - Press release 7 May 2026: https://finviz.com/news/351832/newamsterdam-pharma-provides-corporate-update-and-reports-first-quarter-financial-results
# - Press release 4 Nov 2026: https://finviz.com/news/415306/newamsterdam-pharma-provides-corporate-update-and-reports-third-quarter-financial-results
