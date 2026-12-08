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
# # PREVAIL step 01: Trial design and event accrual
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How many MACE-4 events PREVAIL will have at the interim and at the final analysis, and when.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("01", globals())  # run steps 01 to 00 silently, once per kernel
THIS_STEP = "01"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 01. Trial design and event accrual
#
# **The question.** How many MACE-4 events PREVAIL will have at the interim and at the final analysis, and when.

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
# ### What step 01 passes on
#
# The values below go to `outputs/step01.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("lambda1_per_100py", LAMBDA1 * 100, "MACE-4 events per 100 patient-years, year 1, both arms pooled", "company statement (read off a chart)", "investor presentation 4 Nov 2026, slide 26"),
 ("lambda2_range_per_100py", [LAM2_LO * 100, LAM2_HI * 100], "MACE-4 events per 100 patient-years after year 1", "assumed", "press release 7 May 2026 ('lower than expected')"),
 ("interim_cutoff_window", ["2026-11-01", "2026-12-31"], "date", "company statement (4Q 2026)", "press release 4 Nov 2026"),
 ("final_over_interim_events", [1.25, 1.30], "ratio", "company statement", "transcript 30 Nov 2026 (25-30% more events)"),
 ("interim_events_window", [float(d_window.min()), float(d_window.max())], "MACE-4 events", "modelled", "Step 01"),
 ("median_followup_1dec2026", MEDIAN_FU_DEC1, "years", "modelled", "Step 01")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 01 showed.** The 4Q 2026 interim window holds about 1,065 to 1,360 MACE-4 events, and the final adds 25-30%. A lower event rate delays the analysis; it does not weaken it.
