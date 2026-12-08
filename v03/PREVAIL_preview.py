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
# **Preview, version v03.** Frozen on 8 December 2026. No PREVAIL outcome data are public on this date. The numbers
# are those of v02; v03 only splits the main report into 16 step notebooks.
#
# This preview gives the key findings of the main report in about 20 pages. It has its own data and code (copied from
# the main report) and runs on its own. Its last section checks that its numbers match the main report.
#
# **What changed in version 02.** MACE-3's effect relative to MACE-4's now comes from six outcome trials (it was built
# from CTT event types in v01). The CTT benefit per mmol/L has its own value for each follow-up year (CTT 2010 web
# appendix), and the delivery factor k is recalibrated on it (0.59). The lipid worth is centred on the apoB reading,
# following genetic evidence (Ference et al., JAMA 2017). The company's "35-40% LDL-C lowering" is an upper scenario.
# The two cases of 3 December 2026 are named scenarios in the appendix. The stop chance went from 10.5% (v01) to 11.9%;
# the win chance by the full analysis fell from 42.6% to 39.3%.
#
# **The answer in one paragraph.** PREVAIL compares obicetrapib with placebo in 9,541 patients with atherosclerotic
# disease. We forecast a **12% chance that the trial stops for efficacy at the interim** (DSMB review, 1Q 2027) and a
# **39% chance of a win on the primary endpoint (MACE-4) by the full analysis**. If the trial continues, the chance of a
# final win is 31%. All three numbers are modelled. The main reason the chances are modest: the lipid evidence predicts a
# true MACE-4 hazard ratio near 0.92, while a stop needs an observed hazard ratio of about 0.86 or lower on MACE-4 and
# about 0.85 on MACE-3.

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

VERSION = "v03"  # version of this delivery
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

STEPS_DONE = ["00"]  # steps already run in this kernel (this one first)


def run_earlier_steps(this_step, namespace):
    """Run every step file numbered below `this_step` silently in `namespace`, each once per kernel."""
    from IPython.utils.capture import capture_output  # hide the earlier steps' output
    for step_file in sorted(Path(".").glob("step[0-9][0-9]_*.py")):  # every step file, in order
        num = step_file.name[4:6]  # its two-digit number
        if num < this_step and num not in namespace["STEPS_DONE"]:  # earlier and not yet run
            with capture_output():  # silent
                exec(compile(step_file.read_text(encoding="utf-8"), str(step_file), "exec"), namespace)  # run it here
            namespace["STEPS_DONE"].append(num)  # remember it


def save_outputs(step, rows):
    """Save one step's inputs to outputs/stepNN.json and update outputs/inputs_ledger.csv.

    rows: list of (name, value, unit, status, source); value may be a number, text or list."""
    def clean(v):  # make a value JSON-friendly
        if isinstance(v, (list, tuple, np.ndarray)):  # a list of values
            return [clean(x) for x in v]  # clean each
        if isinstance(v, (float, np.floating)):  # a number with decimals
            return round(float(v), 6)  # six decimals
        if isinstance(v, (int, np.integer)):  # a whole number
            return int(v)  # plain int
        return v  # text
    recs = [{"step": step, "name": n, "value": clean(v), "unit": u, "status": st, "source": so} for n, v, u, st, so in rows]  # records
    (OUT_DIR / f"step{step}.json").write_text(json.dumps(recs, indent=2), encoding="utf-8")  # this step's file
    ledger_file = OUT_DIR / "inputs_ledger.csv"  # the shared ledger
    old = pd.read_csv(ledger_file, dtype=str) if ledger_file.exists() else pd.DataFrame(columns=["step", "name", "value", "unit", "status", "source"])  # earlier rows
    old = old[old.step != step]  # drop this step's earlier rows
    new = pd.DataFrame([{**r, "value": json.dumps(r["value"])} for r in recs])  # this step's rows, values as text
    pd.concat([old, new]).sort_values(["step", "name"]).to_csv(ledger_file, index=False)  # write the ledger
    display(pd.DataFrame(recs)[["name", "value", "unit", "status", "source"]])  # show what was saved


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
# **What we do.** Five steps. (1) BROADWAY gives obicetrapib's placebo-adjusted LDL-C fall: 31.5% averaged over year 1,
# 24-30% later. apoB falls only 0.57 times as much, and genetic evidence (Ference et al., JAMA 2017) says the benefit
# follows apoB; so each point of obicetrapib's LDL-C fall counts about 0.78 of a point (the lipid worth). (2) The
# Cholesterol Treatment Trialists' (CTT) meta-analysis gives the risk cut per mmol/L of LDL-C for each follow-up year,
# smaller in year 1 than later (the lag). (3) Five newer add-on drugs delivered on average 59% of the CTT-predicted
# benefit (the delivery factor k). (4) BROADWAY's own noisy MACE result (HR 0.79)
# reweights the simulated worlds a little toward a working drug. (5) In six outcome trials, the 3-point (hard-event)
# effect was on average 1.23 times the wider composite's on the log scale, so MACE-3's effect is set a little stronger
# than MACE-4's.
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
# **What it shows.** Obicetrapib keeps a sizeable LDL-C fall, but its apoB fall is small. Newer add-on drugs delivered
# about 59% of the statin-based benefit per mmol/L (spread 0.20 across five trials). The same method predicts REVEAL
# (anacetrapib) well: 0.94 predicted against 0.93 observed.
#
# **What Section P2 showed.** The lipid evidence points to a true MACE-4 hazard ratio near 0.92 at the interim, with an
# 80% range of about 0.88 to 0.96 when the drug works, and a MACE-3 hazard ratio near 0.90 (Section P5).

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
check("cvot_patients", CVOT.control_n.sum(), 72000, 500)  # quoted in the Figure 1 legend (about 72,000)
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

# %%
cont, sel_s = ~W["stop"], W["stop"]  # worlds that continue; worlds that stop
obs_stop = wq(np.exp(-2 * W["z4i"][sel_s] / np.sqrt(W["d4i"][sel_s])), WT[sel_s], [10, 50, 90])  # observed MACE-4 HR if stopped
obs_fin = wq(np.exp(-2 * W["z4f"][cont] / np.sqrt(W["d4f"][cont])), WT[cont], [10, 50, 90])  # observed MACE-4 HR at the final if continued
print(f"Observed MACE-4 HR if stopped: median {obs_stop[1]:.3f} (80% range {obs_stop[0]:.3f}-{obs_stop[2]:.3f})")  # print
print(f"Observed MACE-4 HR at the final if continued: median {obs_fin[1]:.3f} (80% range {obs_fin[0]:.3f}-{obs_fin[2]:.3f})")  # print
for name, value, quoted in [("stop_10", obs_stop[0], 0.790), ("stop_50", obs_stop[1], 0.833), ("stop_90", obs_stop[2], 0.857),
                            ("fin_10", obs_fin[0], 0.870), ("fin_50", obs_fin[1], 0.930), ("fin_90", obs_fin[2], 1.006)]:  # quoted in Section P7
    check(name, value, quoted, 0.001)  # stop if a quoted number moves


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
# **What it shows.** A **12% chance of a stop at the interim** (11.9%) and a **39% chance of a MACE-4 win by the full
# analysis** (39.3%); 31% if the trial continues. MACE-4 alone crosses in 16.0% of worlds and MACE-3 alone in 21.7%. The
# median true MACE-4 HR is 0.920 and MACE-3 HR 0.904 in the worlds where the drug works.
#
# **What Section P5 showed.** The stop chance is about 12% and the win chance by the full analysis about 39%, because the
# typical true MACE-4 effect (HR about 0.92) is weaker than the effect a stop needs to observe (about 0.86).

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
# **What it shows.** The delivery factor k moves the answer most (stop 5.9% to 35.5%, win 28.4% to 73.6%). The company's
# "35-40% LDL-C lowering" held for the whole trial gives 25.2% / 58.5%; BROADWAY measured a fade to 24% at one year. The
# lipid worth (apoB against LDL-C, 9.0% to 21.3%) and the boundary rules come next. The event rate hardly matters, and the
# lag matters little once k is calibrated with it.
#
# **The company's own lipid math.** Management says BROADWAY's lipid changes predict an 18-22% risk reduction. With the
# company's implicit choices (full statin-based benefit per mmol/L, LDL-C at face value, no year-1 lag), this model gives
# a median true MACE-4 HR of 0.80 and a 79% stop chance (the last code cell above). The main forecast measures these
# three inputs instead, which is why it is lower.
#
# **The cases of 3 December 2026.** Run through this model, the earlier assumptions give 68.9% / 87.2% (case A) and
# 19.0% / 53.3% (case B), close to the 67% / 87% and 18% / 52% published then. The gap to this forecast comes from two
# assumptions in case A: the full statin-based benefit per mmol/L and LDL-C lowering held at 36.5% (appendix, Section A10).
#
# **What Section P6 showed.** The forecast turns on how much benefit per mmol/L obicetrapib delivers and whether its
# LDL-C lowering fades. Under every single change, a stop stays less likely than not.
#
# ## Section P7. Frozen forecast and scoring
#
# | Quantity | Forecast (8 Dec 2026, v02) |
# |---|---|
# | Stop for efficacy at the interim | 12% (11.9%) |
# | MACE-4 win by the full analysis | 39% (39.3%) |
# | Final win if the trial continues | 31% (31.1%) |
# | Observed MACE-4 HR if stopped | median 0.833, 80% range 0.790-0.857 |
# | Observed MACE-4 HR at the final if continued | median 0.930, 80% range 0.870-1.006 |
#
# **Scoring at the interim:** Brier score (outcome − 0.119)², where the outcome is 1 for a stop. If stopped, check the
# observed MACE-4 HR against 0.790-0.857. If continued, the chance of a final win becomes 31%.
#
# **If the DSMB also has a futility rule.** PREVAIL's DSMB has futility criteria (Q3 2026 10-Q), but the rule is not
# public. With the rule of another CETP-inhibitor trial, dal-OUTCOMES (stop if the chance of a final win under a 15%
# reduction falls below 20%), the code cell after the observed-HR check gives a 37.7% chance of a futility stop, about
# three times the efficacy-stop chance; the overall win chance hardly moves (38.8%), and after a "continue" the chance of
# a final win rises to 53.5%. This is not part of the main forecast.
#
# **What Section P7 showed.** The forecast is frozen with its date and a scoring rule written before the readout.

# %% [markdown]
# ## Section P8. Check against the main report
#
# **The question.** Do the preview's numbers match the main report's?
#
# **Why it matters.** The preview must not drift from the main report.
#
# **What we do.** We read the main report's saved results (`outputs/results_main.json`) and the appendix's bridge
# results (`outputs/results_appendix.json`) and compare. Run the main report and the appendix first.
#
# **Toy example: a match check.** 11.86% and 11.86% match; 11.86% and 11.6% do not.

# %%
MAIN_SAVED = json.loads((OUT_DIR / "results_main.json").read_text(encoding="utf-8"))  # the main report's frozen results
pairs = {"p_stop_interim": P_STOP, "p_win_by_full_analysis": P_SUCCESS, "p_win_at_final_if_continued": P_WIN_IF_CONT,
         "p_mace4_cross_interim": P_CROSS4, "p_mace3_cross_interim": P_CROSS3}  # preview values to compare
for key, value in pairs.items():  # each headline number
    assert abs(value - MAIN_SAVED[key]) < 1e-4, f"{key}: preview {value:.4f}, main {MAIN_SAVED[key]}"  # stop if they differ
    print(f"{key}: preview {value:.4f} = main {MAIN_SAVED[key]:.4f}")  # print the match
assert MAIN_SAVED["version"] == VERSION, "versions differ"  # same version
print("All preview numbers match the main report.")  # result
APPX_SAVED = json.loads((OUT_DIR / "results_appendix.json").read_text(encoding="utf-8"))  # appendix bridge results (run the appendix first)
for key, quoted in [("case_a_stop", 68.9), ("case_a_win", 87.2), ("case_b_stop", 19.0), ("case_b_win", 53.3)]:  # quoted in Section P6
    check(key, APPX_SAVED[key], quoted, 0.1)  # stop if a quoted number moves
print("The 3 December scenario numbers quoted in Section P6 match the appendix.")  # result

# %% [markdown]
# **What it shows.** Every headline number of the preview equals the main report's saved number.
#
# **What Section P8 showed.** The preview and the main report agree.
#
# ## Sources
#
# The preview uses the primary sources listed in the main report, Section 13: the BROADWAY, REVEAL, ACCELERATE,
# FOURIER, ODYSSEY OUTCOMES, IMPROVE-IT, CLEAR Outcomes, REDUCE-IT and VESALIUS-CV papers (NEJM), the CTT 2010
# meta-analysis and its web appendix (Lancet), Ference et al. 2017 (JAMA), NewAmsterdam's press releases of 7 May and 4 November 2026, its investor presentations of
# 5 August and 4 November 2026, its Q3 2026 10-Q, the transcripts of 7 May, 9 June and 30 November 2026 and of a fireside
# chat after the AHA 2026 meeting, and the ClinicalTrials.gov record NCT05202509.
#
# - BROADWAY: https://doi.org/10.1056/NEJMoa2415820
# - CTT 2010: https://doi.org/10.1016/S0140-6736(10)61350-5
# - Ference 2017: https://doi.org/10.1001/jama.2017.11467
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
