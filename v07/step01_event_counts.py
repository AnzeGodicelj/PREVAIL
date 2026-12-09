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
# # PREVAIL step 01: Events at the interim and at the final
#
# **Version v07, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case numbers 8, 9 and 10: 1,200 MACE-4 events at the interim, 1,530 at the final, and
# 640 MACE-3 events at the interim.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** A trial like PREVAIL does not end on a date. It ends when enough patients have had an event, because the evidence comes from events, not from patients. So the first input of the forecast is a count: how many events the interim and the final analysis will hold.
#
# **Words used here** (see also step 00, Section 4): event, patient-year, event rate (events per 100 patient-years), MACE-4 and MACE-3 (explained in Section 1), Kaplan-Meier percentage (the share of patients with an event by a given time, allowing for patients who left early).
#
# **Python used here** (step 00, Section 3 has the basics): `pd.date_range` makes a list of dates. `np.exp` and `np.log` are e-to-the-power and the natural logarithm (step 00, Section 4.3). `T[:, None] - E[None, :]` subtracts every enrolment date from every calendar date at once and gives a table (dates down, enrolment months across). `np.searchsorted(a, x)` finds the first position where a rising array `a` reaches `x`.
#
# **Also in this step: the table of baseline LDL-C against placebo event rates** in nine recent outcome trials (Section 3; saved as `outputs/table_cvot_baseline_ldl_vs_placebo_rates.csv`; Figure 2).
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # read small text tables typed into this notebook
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # Poisson and binomial distributions
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display, Image  # show tables and source screenshots

THIS_STEP = "01"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
ALT = json.loads(Path("inputs/v03_results_main.json").read_text())  # results of the measured-inputs scenario (v03)
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 01. Events at the interim and at the final
#
# **The question.** How many MACE-4 and MACE-3 events will the interim and the final analysis include?

# %% [markdown]
# ## Section 1. The trial and the design facts
#
# **The question.** What is PREVAIL, and what exactly do we forecast?
#
# **Why it matters.** The forecast must use the trial's current design. The design changed in 2026, and the registry
# record is out of date.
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
# **Toy example: an outcomes trial in 10 patients.** Put 5 patients on a drug and 5 on placebo. Two placebo patients
# and one drug patient have a heart attack. The trial counts 3 events. With 3 events, luck explains "2 against 1"
# easily. PREVAIL needs more than a thousand events for the same question.

# %%
toy_drug, toy_total = 1, 3  # toy: events on the drug, all events
toy_p_luck = stats.binom.cdf(toy_drug, toy_total, 0.5)  # chance of 1 or fewer drug events of 3 if the drug does nothing
print(f"Toy: chance of a split this good or better by luck alone: {toy_p_luck:.0%}")  # 50%

# %%
FACTS = pd.read_csv(io.StringIO("""fact|value|status|source
Patients randomized (1:1)|9,541|company statement|investor presentation 4 Nov 2026, slide 25
Enrolment|March 2022 to April 2024|company statement|press release 7 May 2026
Baseline LDL-C (blinded mean)|103 mg/dL|company statement|investor presentation 4 Nov 2026, slide 25
Primary endpoint|MACE-4 with all coronary revascularization|company statement|Investor Day 5 Aug 2026, slide 87
Key secondary endpoint|MACE-3: CHD death, non-fatal MI, ischaemic stroke|company statement|Investor Day 5 Aug 2026, slide 87
Interim events|more than 950; exact count not disclosed|company statement|Investor Day slide 88; transcript 30 Nov 2026
About 1,200 interim events|a moderator's arithmetic, not a company figure|conference transcript|transcript 30 Nov 2026
Extra events from interim to final|25-30%|company statement|transcript 30 Nov 2026
Median follow-up at the interim|almost 3.5 years (minimum about 2.5)|company statement|transcript 30 Nov 2026; Investor Day slide 88
Interim stopping rule|MACE-4 p < 0.01 and a significant MACE-3|company statement|transcript 30 Nov 2026; Goldman Sachs conference 9 Jun 2026
Interim trigger|4Q 2026 (expected); DSMB result 1Q 2027|company statement|press release 4 Nov 2026
"""), sep="|")  # design facts typed in from the sources
display(FACTS)  # show them

# %%
display(Image(filename="sources/src_deck_prevail_baseline.png", width=620))  # PREVAIL design and baseline lipids

# %% [markdown]
# *Source.* NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 25. Company statement.

# %%
display(Image(filename="sources/src_invday_slide88_events.png", width=620))  # event numbers and follow-up

# %% [markdown]
# *Source.* NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 88 (event numbers, follow-up, extension to end
# 2027). Company statement.
#
# **What Section 1 showed.** PREVAIL compares obicetrapib with placebo in 9,541 patients. The company says the interim
# has more than 950 MACE-4 events and the final 25-30% more. The exact count is not public, so the forecast must
# choose one.

# %% [markdown]
# ## Section 2. Base case: 1,200 events at the interim and 1,530 at the final
#
# **The question.** Is 1,200 a good number for the interim, and 1,530 for the final?
#
# **Why it matters.** The test statistic grows with the square root of the event count (step 02). More events make a
# given true effect easier to detect.
#
# **Where it comes from.** 1,200: a moderator's arithmetic at the conference of 30 November 2026, which management did
# not correct; the company's own figure is "more than 950". 1,530: 1,200 × 1.275, the middle of the company's "25-30%
# more" (transcript, 30 November 2026).
#
# **The case for it.** We can check 1,200 with public numbers only. We follow each month of enrolled patients from its
# enrolment date. Each patient has a yearly chance of a first MACE-4 event: 4.5 per 100 patient-years in year 1 (both
# arms pooled, read off the company's chart, slide 26), and 3.0 to 4.2 later (the company called the later rate "lower
# than expected"). Patients leave for other reasons at 2% a year. We add up the expected events on each date.
#
# **Toy example: an event-driven trial.** 1,000 patients have 5 events per 100 patient-years. The trial waits for
# 100 events. That takes just over 2 years. At 4 events per 100 patient-years it takes 2.6 years. The event target
# fixes the evidence; the rate only fixes the date.

# %%
toy_patients = 1000  # toy: patients enrolled on day 0
for toy_rate in (0.05, 0.04):  # toy: two yearly event rates
    toy_years = -np.log(1 - 100 / toy_patients) / toy_rate  # toy: years until 100 of 1,000 have had an event
    print(f"Toy: rate {toy_rate * 100:.0f} per 100 patient-years: 100 events after {toy_years:.2f} years")  # 2.11 and 2.63

# %%
display(Image(filename="sources/src_deck_blinded_rate.png", width=620))  # blinded year-1 rate

# %% [markdown]
# *Source.* NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 26 (BROADWAY and PREVAIL year-1
# MACE-4 rates, blinded). Company statement; values read off a chart.

# %%
# Read-off of slide 26 (PREVAIL bar): pixel rows in a 1536 x 864 render of the slide.
AXIS_ZERO_PX, AXIS_SIX_PX = 603, 287  # pixel rows of the 0% and 6% gridlines
BAR_TOP_PX = 366  # pixel row of the top of the PREVAIL bar
px_per_point = (AXIS_ZERO_PX - AXIS_SIX_PX) / 6  # pixels per 1 percentage point
LAMBDA1 = (AXIS_ZERO_PX - BAR_TOP_PX) / px_per_point / 100  # year-1 MACE-4 rate, events per patient-year (both arms)
print(f"Year-1 blinded MACE-4 rate: {LAMBDA1 * 100:.2f} per 100 patient-years (reading error ±{1 / px_per_point:.2f})")  # 4.50
if CHECK:  # stop if a quoted number moves
    assert abs(LAMBDA1 * 100 - 4.5) < 0.05, LAMBDA1  # quoted as 4.5

N_PATIENTS = 9541  # patients randomized (company statement)
ENROL = pd.date_range("2022-03-01", "2024-04-01", freq="MS") + pd.Timedelta(days=14)  # 26 mid-month enrolment dates
GROUP = N_PATIENTS / len(ENROL)  # patients per monthly group (modelling choice: even enrolment)
MU = 0.02  # yearly rate of leaving the trial for other reasons (modelling choice)
LAMBDA2 = [0.030, 0.036, 0.042]  # yearly MACE-4 rate after year 1: low, middle, high (modelling choice)
DATES = pd.date_range("2022-03-01", "2028-12-31", freq="D")  # every calendar day
T = (DATES.values[:, None] - ENROL.values[None, :]) / np.timedelta64(1, "D") / 365.25  # follow-up in years: rows = days, columns = groups
T = np.clip(T, 0, None)  # no follow-up before enrolment
a1 = LAMBDA1 + MU  # total yearly exit rate in year 1 (event or leaving)
in_year1 = LAMBDA1 / a1 * (1 - np.exp(-a1 * np.minimum(T, 1.0)))  # chance of a first event within year 1
EVENTS = {}  # expected MACE-4 events on each day, for each later rate
for lam2 in LAMBDA2:  # one later rate at a time
    a2 = lam2 + MU  # total yearly exit rate after year 1
    after = np.exp(-a1) * lam2 / a2 * (1 - np.exp(-a2 * np.clip(T - 1.0, 0, None)))  # chance of a first event after year 1
    EVENTS[lam2] = GROUP * (in_year1 + after).sum(axis=1)  # sum over the 26 groups: expected events on each day
i_nov1 = DATES.get_loc(pd.Timestamp("2026-11-01"))  # first day of the interim window (4Q 2026)
i_dec31 = DATES.get_loc(pd.Timestamp("2026-12-31"))  # last day of the window
WINDOW = (EVENTS[0.030][i_nov1], EVENTS[0.042][i_dec31])  # fewest and most events in the window
mid = EVENTS[0.036]  # the middle later rate
day_1200 = DATES[np.searchsorted(mid, 1200)]  # day the middle rate reaches 1,200 events
end_2027 = mid[DATES.get_loc(pd.Timestamp("2027-12-31"))]  # events by 31 Dec 2027, when the company expects the trial to end
print(f"Expected MACE-4 events in the interim window (1 Nov to 31 Dec 2026): {WINDOW[0]:.0f} to {WINDOW[1]:.0f}")  # 1,065 to 1,360
print(f"Middle later rate: 1,200 events on {day_1200:%d %b %Y}; {end_2027:.0f} events by 31 Dec 2027")  # date and count
if CHECK:  # stop if a quoted number moves
    assert abs(WINDOW[0] - 1065) < 5 and abs(WINDOW[1] - 1360) < 5, WINDOW  # quoted as 1,065 to 1,360
    assert day_1200 == pd.Timestamp("2026-11-17"), day_1200  # quoted below
    assert abs(end_2027 - 1500) < 5, end_2027  # quoted below as about 1,500

# %%
fig, ax = plt.subplots()  # one chart
ax.axvspan(pd.Timestamp("2026-11-01"), pd.Timestamp("2026-12-31"), color=GREY, alpha=0.5, lw=0)  # interim window
for lam2, colour, width, nudge in [(0.030, NOTE, 1.0, -55), (0.036, INK, 1.6, 0), (0.042, NOTE, 1.0, 0)]:  # three later rates
    ax.plot(DATES[::7], EVENTS[lam2][::7], color=colour, lw=width)  # weekly points of expected events
    ax.text(pd.Timestamp("2029-01-20"), EVENTS[lam2][-1] + nudge, f"{lam2 * 100:.1f} later", color=INK, fontsize=8, va="center")  # direct label
for count, label in [(1200, "Base case interim: 1,200"), (1530, "Base case final: 1,530")]:  # the base case's counts
    ax.axhline(count, color=GOLD, lw=1.8)  # gold: the base case
    ax.text(pd.Timestamp("2022-04-01"), count + 35, label, color=INK, fontsize=8)  # label in text ink
ax.text(pd.Timestamp("2026-10-20"), 300, "Interim\nwindow\n4Q 2026", color=NOTE, fontsize=8, ha="right")  # label
ax.text(pd.Timestamp("2022-04-01"), 1990, "Lines: MACE-4 rate after year 1, per 100 patient-years (labels at the right)", color=NOTE, fontsize=8, va="top")  # key for the line labels
ax.set_xlim(pd.Timestamp("2022-03-01"), pd.Timestamp("2030-03-31"))  # x range with room for labels
ax.set_ylim(0, 2050)  # y range
ax.set_xlabel("Calendar date")  # x axis
ax.set_ylabel("Expected MACE-4 events, both arms")  # y axis
ax.set_title("Public event rates put about 1,065-1,360 MACE-4 events in the interim window; the base case uses 1,200")  # takeaway
fig.savefig(FIG_DIR / "fig01_event_accrual.png", dpi=300, bbox_inches="tight")  # PNG copy at 300 dpi
fig.savefig(FIG_DIR / "fig01_event_accrual.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** The base case's 1,200 interim events sit in the middle of what public rates predict for the 4Q 2026 window.
# Lines: expected cumulative first MACE-4 events in both arms (n = 9,541) for a later rate of 3.0, 3.6 and 4.2 per 100
# patient-years (labels at the right); year-1 rate 4.5. Grey band: the interim window, 1 November to 31 December 2026.
# Gold lines: the base case's interim (1,200) and final (1,530) counts. Modelled. Source: model in Section
# 2; rate from investor presentation 4 Nov 2026, slide 26; enrolment from press release 7 May 2026.
#
# **What it shows.** Public numbers put the interim window at about 1,065 to 1,360 MACE-4 events (modelled; the range
# comes from the unknown later rate and the date). At the middle rate the trial reaches 1,200 events on 17 November
# 2026, inside the window, and about 1,500 events by the end of 2027, when the company expects the trial to end. So
# 1,200 and 1,530 are central values, not optimistic ones. The measured-inputs scenario (v03) draws the count in each
# world; its median is 1,210 (95% range 1,087 to 1,337).
#
# **Counter-evidence.** The count is not public, and "more than 950" allows fewer events. A fixed count also hides
# the count's own uncertainty. But the test statistic grows only with the square root of the count: 10% fewer events
# lower it by 5%. Step 14 measures this: drawing the count as v03 does moves the stop chance by about 1 point.
#
# **What Section 2 showed.** 1,200 interim events and 1,530 final events are central values for the 4Q 2026 window
# and the company's 25-30% extra events. The fixed count matters little.

# %%
if CHECK:  # stop if a quoted number moves
    assert ALT["mace4_events_interim_pct"] == {"2.5": 1087.0, "50": 1210.0, "97.5": 1337.0}  # quoted above
    assert abs(1200 * 1.275 - 1530) < 1e-9  # 1,530 = 1,200 x 1.275
    assert abs(np.sqrt(0.9) - 0.949) < 0.001  # 10% fewer events: square root 0.95, so 5% lower

# %% [markdown]
# ## Section 3. Base case: 640 MACE-3 events at the interim
#
# **The question.** What share of MACE-4 events are MACE-3 events?
#
# **Why it matters.** MACE-3 must also cross its bar. Fewer MACE-3 events make that harder.
#
# **Where it comes from.** 640 came from the 3 Dec model: 53% of 1,200 (assumed).
#
# **The case for it.** BROADWAY, the 1-year trial of obicetrapib, counted 63 hard events (CHD death, non-fatal MI and
# stroke) among 114 MACE-4 events in both arms: 55% (company slide 21; component counts can overlap, so this is
# approximate). Recent outcome trials give 49% to 72% (table below); PREVAIL's narrow MACE-3 (CHD death, not all CV
# death) sits at the low end.
#
# **What we do.** We type in, from each paper, the control arm's baseline LDL-C, follow-up and event counts for a
# 3-point and a 4-point composite. We convert counts to events per 100 patient-years: where the paper gives a
# Kaplan-Meier percentage at a fixed time t, rate = −ln(1 − percentage) / t; otherwise rate = percentage / median
# follow-up (approximate). This is also the table of baseline LDL-C against placebo event rates in recent trials.
#
# **Toy example: converting a count to a rate.** 1,000 placebo patients, median follow-up 3 years, 120 events:
# 120 / (1,000 × 3) = 4.0 events per 100 patient-years.

# %%
print(f"Toy: 120 / (1000 x 3) = {120 / (1000 * 3) * 100:.1f} events per 100 patient-years")  # toy rate
CVOT = pd.read_csv(io.StringIO("""trial|year|drug|control_n|baseline_ldl_mgdl|ldl_stat|fu_years|mace3_n|mace3_pct|mace3_km_years|mace4_n|mace4_pct|mace4_km_years|primary_hr|source
IMPROVE-IT|2015|ezetimibe|9077|93.8|mean|6.0|1704|22.2|7|2685|34.0|7|0.936|NEJM 2015;372:2387-97, Table 1 p.2390, Table 2 p.2393
FOURIER|2017|evolocumab|13780|92|median|2.2|1013|7.4||1512|11.0||0.85|NEJM 2017;376:1713-22, abstract p.1713, Table 2 p.1718
REVEAL|2017|anacetrapib|15224|61|mean|4.1|1483|9.7||2214|14.5||0.91|NEJM 2017;377:1217-27, abstract p.1217, Figure 2 p.1224
ACCELERATE|2017|evacetrapib|6054|81.1|mean|2.17|453|7.5||776|12.8||1.01|NEJM 2017;376:1933-42, Table 1 p.1937, Table 2 p.1939
ODYSSEY OUTCOMES|2018|alirocumab|9462|92|mean|2.8|1052|11.1|||||0.85|NEJM 2018;379:2097-107, p.2102, Table 2 p.2103
REDUCE-IT|2019|icosapent ethyl|4090|76.0|median|4.9||14.8|||22.0||0.75|NEJM 2019;380:11-22, abstract p.11, Table 1
CLEAR Outcomes|2023|bempedoic acid|6978|139.0|mean|3.38|663|9.5||927|13.3||0.87|NEJM 2023;388:1353-64, abstract p.1353
VESALIUS-CV|2026|evolocumab|6128|122|median|4.6|443|8.0|5|907|16.2|5|0.75|NEJM 2026;394:117-28, abstract p.117, Results p.120
BROADWAY|2025|obicetrapib|844|98.4|mean|1.0||||44|5.2|1|0.79|NEJM 2025;393:51-62, Table 1 p.55, Results p.59
"""), sep="|")  # control (placebo) arm values, observed; composites differ by trial (see the sources)
km3 = CVOT.mace3_km_years.notna()  # trials that give a Kaplan-Meier percentage for the 3-point composite
CVOT["mace3_rate"] = np.where(km3, -np.log(1 - CVOT.mace3_pct / 100) / CVOT.mace3_km_years * 100, CVOT.mace3_pct / CVOT.fu_years)  # 3-point rate per 100 PY
km4 = CVOT.mace4_km_years.notna()  # the same for the 4-point composite
CVOT["mace4_rate"] = np.where(km4, -np.log(1 - CVOT.mace4_pct / 100) / CVOT.mace4_km_years * 100, CVOT.mace4_pct / CVOT.fu_years)  # 4-point rate per 100 PY
CVOT["mace3_share"] = CVOT.mace3_n / CVOT.mace4_n  # share of 4-point events that are 3-point events
TABLE = CVOT[["trial", "year", "drug", "control_n", "baseline_ldl_mgdl", "fu_years", "mace3_rate", "mace4_rate", "mace3_share", "primary_hr"]]  # the table to show
TABLE.columns = ["Trial", "Year", "Drug", "Control patients (n)", "Baseline LDL-C (mg/dL)", "Median follow-up (years)",
                 "Control 3-point rate (per 100 PY)", "Control 4-point rate (per 100 PY)", "3-point share of 4-point events", "Primary HR"]  # headers with units
display(TABLE.round(2))  # show the table
TABLE.to_csv("outputs/table_cvot_baseline_ldl_vs_placebo_rates.csv", index=False)  # save it for the reader
rated = CVOT.dropna(subset=["mace3_rate"])  # trials with a 3-point rate
CORR = float(np.corrcoef(rated.baseline_ldl_mgdl, rated.mace3_rate)[0, 1])  # correlation of baseline LDL-C with the 3-point rate
SHARE_LO, SHARE_HI = CVOT.mace3_share.min(), CVOT.mace3_share.max()  # range of the 3-point share
HARD_BW = 5 + 8 + 11 + 20 + 5 + 14  # BROADWAY CHD death, non-fatal MI and stroke, placebo + obicetrapib (slide 21)
print(f"3-point share of 4-point events: {SHARE_LO:.2f} to {SHARE_HI:.2f}; BROADWAY {HARD_BW}/114 = {HARD_BW / 114:.2f}; the base case 640/1200 = {640 / 1200:.2f}")  # print
print(f"Correlation of baseline LDL-C with the control 3-point rate ({len(rated)} trials): {CORR:.2f}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(SHARE_LO - 0.49) < 0.005 and abs(SHARE_HI - 0.72) < 0.005, (SHARE_LO, SHARE_HI)  # quoted as 49% to 72%
    assert abs(HARD_BW / 114 - 0.55) < 0.005  # quoted as 55%
    assert abs(640 / 1200 - 0.53) < 0.005  # quoted as 53%
    assert abs(CORR + 0.26) < 0.01, CORR  # quoted below

# %%
display(Image(filename="sources/src_improveit_tab.png", width=620))  # IMPROVE-IT Table 2

# %% [markdown]
# *Source.* IMPROVE-IT. N Engl J Med 2015;372:2387-97, Table 2, page 2393. Peer-reviewed. The other trial sources are
# in the table; their screenshots are in v03 step 10 and in `sources/`.

# %%
display(Image(filename="sources/src_deck_broadway_components.png", width=620))  # BROADWAY components

# %% [markdown]
# *Source.* NewAmsterdam Pharma, investor presentation as of 4 November 2026, slide 21 (BROADWAY MACE components).
# Company statement; exploratory endpoint.

# %%
fig, ax = plt.subplots()  # one chart
LABEL_AT = {"IMPROVE-IT": (95.5, 6.2, "left"), "ACCELERATE": (79.5, 6.2, "right"), "FOURIER": (90.5, 5.0, "right"),
            "BROADWAY": (100.0, 5.6, "left"), "ODYSSEY OUTCOMES": (90.8, 3.96, "right"), "REVEAL": (63.0, 3.54, "left"),
            "REDUCE-IT": (74.6, 4.49, "right"), "CLEAR Outcomes": (141.0, 3.93, "left"), "VESALIUS-CV": (124.0, 3.53, "left")}  # label positions (x, y, alignment)
for r in CVOT.itertuples():  # one or two marks per trial
    if pd.notna(r.mace3_rate) and pd.notna(r.mace4_rate):  # both rates: join them
        ax.plot([r.baseline_ldl_mgdl] * 2, [r.mace3_rate, r.mace4_rate], color=PLUM, lw=0.8, alpha=0.5)  # thin joining line
    if pd.notna(r.mace3_rate):  # 3-point rate
        ax.plot(r.baseline_ldl_mgdl, r.mace3_rate, "o", color=PLUM, ms=6, mec="white", mew=1.0)  # filled plum: placebo 3-point rate
    if pd.notna(r.mace4_rate):  # 4-point rate
        ax.plot(r.baseline_ldl_mgdl, r.mace4_rate, "o", mfc="white", mec=PLUM, mew=1.3, ms=6)  # open plum: placebo 4-point rate
    lx, ly, ha = LABEL_AT[r.trial]  # label position
    ax.text(lx, ly, r.trial.replace("ODYSSEY OUTCOMES", "ODYSSEY"), fontsize=8, va="center", ha=ha, color=INK)  # direct label (ODYSSEY OUTCOMES shortened)
ax.axvline(103, color=NOTE, ls="--", lw=0.8)  # PREVAIL baseline LDL-C
ax.plot(103, LAMBDA1 * 100, "D", color=INK, ms=6, mec="white", mew=1.0)  # PREVAIL blinded year-1 MACE-4 rate, both arms pooled
ax.text(104.5, LAMBDA1 * 100 - 0.35, "PREVAIL year 1,\nboth arms (blinded)", fontsize=8, color=INK)  # its label
ax.text(103.5, 0.35, "PREVAIL baseline\n103 mg/dL", color=NOTE, fontsize=8)  # its label
ax.plot([148], [1.15], "o", color=PLUM, ms=6, mec="white", mew=1.0)  # key: filled dot
ax.plot([148], [0.65], "o", mfc="white", mec=PLUM, mew=1.3, ms=6)  # key: open dot
ax.text(151, 1.15, "Placebo 3-point", fontsize=8, va="center", color=INK)  # key text
ax.text(151, 0.65, "Placebo 4-point", fontsize=8, va="center", color=INK)  # key text
ax.set_xlim(55, 168)  # x range
ax.set_ylim(0, 6.6)  # y range
ax.set_xlabel("Baseline LDL-C in the trial (mg/dL; mean or median)")  # x axis
ax.set_ylabel("Placebo-arm event rate (per 100 patient-years)")  # y axis
ax.set_title("Across nine outcome trials, baseline LDL-C does not predict the placebo event rate (r = −0.26)")  # takeaway
fig.savefig(FIG_DIR / "fig02_cvot_ldl_vs_rate.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig02_cvot_ldl_vs_rate.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 2.** Across nine recent outcome trials, baseline LDL-C does not predict the control-arm event rate
# (correlation −0.26 for 3-point rates). Filled plum dots: control-arm 3-point MACE rate; open plum dots: 4-point MACE
# rate (definitions differ by trial). Black diamond: PREVAIL's blinded year-1 MACE-4 rate, both arms pooled (4.5 per 100
# patient-years, read off a company chart). Dashed line: PREVAIL's blinded mean baseline LDL-C. Rates computed from
# published counts or Kaplan-Meier percentages (approximate). ODYSSEY = ODYSSEY OUTCOMES. Source: trial papers in the table; investor presentation
# 4 Nov 2026, slides 25-26.
#
# **What it shows.** The base case's 53% hard events is close to BROADWAY's 55% and inside the 49-72% of recent trials, near
# the low end, as PREVAIL's narrow definition predicts. The measured-inputs scenario draws the share between 50% and 65%.
# PREVAIL's blinded year-1 rate (4.5) is ordinary for a secondary-prevention trial; population risk, not baseline
# LDL-C, sets the event rate.
#
# **Counter-evidence.** VESALIUS-CV, with the same narrow MACE-3 definition, had 49%. A lower share means fewer MACE-3
# events and a harder MACE-3 test; step 14 shows that the count assumptions move the stop chance by about 1 point.
#
# **What Section 3 showed.** 640 MACE-3 events (53% of MACE-4) fit BROADWAY and recent trials. Baseline LDL-C does
# not predict placebo event rates across nine trials.

# %% [markdown]
# ### Check yourself
#
# 1. Why does the forecast need an event count and not a patient count?
#
# <details><summary>Answer</summary>
#
# The noise of the test depends on the number of events D: the standard error of ln(HR) is 2 / √D (step 02). 9,541 patients with few events would tell us little.
#
# </details>
#
# 2. If the interim had 10% fewer events than 1,200, by how much would the expected Z fall?
#
# <details><summary>Answer</summary>
#
# Z grows with √D. √0.9 = 0.949, so Z falls by about 5%, not 10%.
#
# </details>
#
# 3. Across the nine trials in the table, does a higher baseline LDL-C go with a higher placebo event rate?
#
# <details><summary>Answer</summary>
#
# No. The correlation is −0.26 for the 3-point rates. Who is enrolled (recent heart attack, diabetes, age) sets the event rate far more than the baseline LDL-C does.
#
# </details>
#
# ### Try one change
#
# The company's original target was 950 events. **Predict:** at the middle event rate, would the trial have reached 950 events months or years before it reaches 1,200? The next cell reads the date off the same curve.

# %%
day_950 = DATES[np.searchsorted(mid, 950)]  # first day on which the middle-rate curve reaches 950 events
print(f"Middle rate: 950 events on {day_950:%d %b %Y}; 1,200 events on {day_1200:%d %b %Y}; {(day_1200 - day_950).days} days apart")  # the two dates
print(f"Expected Z at a true HR of 0.80: {-np.log(0.80) * np.sqrt(950) / 2:.2f} with 950 events, {-np.log(0.80) * np.sqrt(1200) / 2:.2f} with 1,200")  # what the extra events buy
if CHECK:  # stop if a number quoted in the answer moves
    assert (day_1200 - day_950).days == 321 and abs(-np.log(0.80) * np.sqrt(950) / 2 - 3.44) < 0.005, "321 days and Z 3.44"  # quoted in the answer

# %% [markdown]
# **Answer.** Months, not years: 321 days at the middle rate. The extra 250 events raise the expected Z at a true
# HR of 0.80 from 3.44 to 3.86, about 12% (√(1,200 / 950) = 1.12).

# %% [markdown]
# ### What step 01 passes on
#
# The rows below go to the ledger. Steps 02 and 11 read them.

# %%
alt_int = ALT["mace4_events_interim_pct"]  # the scenario's interim event percentiles
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("d4_interim", 1200, "MACE-4 events at the interim", "company statement (moderator's arithmetic; company: more than 950)", "transcript 30 Nov 2026", f"median {alt_int['50']:.0f} (95% {alt_int['2.5']:.0f}-{alt_int['97.5']:.0f})"),
    ("d4_final", 1530, "MACE-4 events at the final", "company statement (25-30% more events)", "transcript 30 Nov 2026", "1.25-1.30 times the interim"),
    ("d3_interim", 640, "MACE-3 events at the interim", "assumed (3 Dec model); BROADWAY 55% as a check", "3 Dec model; investor presentation 4 Nov 2026, slide 21", "50-65% of MACE-4"),
    ("n_patients", N_PATIENTS, "patients randomized", "company statement", "investor presentation 4 Nov 2026, slide 25", N_PATIENTS),
    ("enrolment_months", [ENROL[0].strftime("%Y-%m"), ENROL[-1].strftime("%Y-%m")], "first and last month", "company statement", "press release 7 May 2026", "same"),
    ("lambda1_per_py", round(float(LAMBDA1), 6), "MACE-4 events per patient-year, year 1, both arms", "company statement (read off a chart)", "investor presentation 4 Nov 2026, slide 26", "same"),
    ("lambda2_per_py", LAMBDA2, "MACE-4 events per patient-year after year 1: low, middle, high", "assumed", "press release 7 May 2026 ('lower than expected')", "3.0-4.2 per 100 PY, drawn"),
    ("other_exit_per_py", MU, "share leaving the trial each year for other reasons", "assumed", "Step 01", "same"),
    ("interim_window_events", [round(float(WINDOW[0])), round(float(WINDOW[1]))], "MACE-4 events, 1 Nov-31 Dec 2026", "modelled", "Step 01", "same"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # one row per input
rows.insert(0, "step", THIS_STEP)  # tag every row with this step
rows["value"] = rows["value"].map(json.dumps)  # values as JSON text
rows["alternative"] = rows["alternative"].map(json.dumps)  # the scenario's value as JSON text
ledger_file = Path("outputs/inputs_ledger.csv")  # the shared ledger
old = pd.read_csv(ledger_file, dtype=str)  # earlier rows
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's rows
ledger.to_csv(ledger_file, index=False)  # write the ledger
display(rows)  # show what this step saved

# %% [markdown]
# **What Step 01 showed.** The base case's 1,200 interim and 1,530 final MACE-4 events are central values for the 4Q 2026
# window; 640 MACE-3 events (53%) fit BROADWAY's 55%. The fixed counts move the forecast by about 1 point at most.
