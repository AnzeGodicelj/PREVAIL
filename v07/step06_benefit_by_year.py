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
# # PREVAIL step 06: Benefit per mmol/L by event type and year, and when the events happen
#
# **Version v07, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** Base-case numbers 4, 5 and 6 (timing): the rate ratio per mmol/L for each event type in
# years 1, 2 and 3 on; no benefit in the first 6 months; and the share of interim and final events in each half-year
# of follow-up. With these, we compute the base case's MACE-4 hazard ratio by hand.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** Lowering LDL-C does not prevent events at once. In the statin trials the benefit was small in the first year and larger after. So the hazard ratio a trial sees depends on *when* its events happen. This step builds the base case's hazard ratio half-year by half-year.
#
# **Words used here** (see also step 00, Section 4): rate ratio per mmol/L (how much the event rate falls for each mmol/L of LDL-C lowering; 0.78 means 22% fewer events), landmark analysis (results split at a time point, here 6 months), event-weighted average (each half-year counts by its share of the events).
#
# **Python used here** (step 00, Section 3 has the basics): a function with `def` (step 00, Section 3.4); `table.itertuples()` walks through a table one row at a time; `np.sum(weights * values)` is a weighted sum.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # read small text tables typed into this notebook
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display, Image  # show tables and source screenshots

THIS_STEP = "06"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
print(f"Ledger: {len(LEDGER)} rows from steps {sorted(LEDGER.step.unique())}")  # confirm

# %% [markdown]
# ## Step 06. Benefit per mmol/L by event type and year, and when the events happen
#
# **The question.** How much does each mmol/L of LDL-C lowering cut each type of event in each year, and how do the
# years add up to PREVAIL's hazard ratio?

# %% [markdown]
# ## Section 1. The CTT relation by year
#
# **Why it matters.** The benefit of LDL-C lowering builds over time. A trial whose events come early sees less of it.
#
# **What we do.** The Cholesterol Treatment Trialists (CTT, Lancet 2010) pooled 26 statin trials (about 170,000
# patients). Their web appendix gives the rate ratio per 1 mmol/L lower LDL-C for each event type in each year since
# randomization. We type it in.
#
# **Toy example: a lag.** A drug lowers LDL-C by 0.5 mmol/L. In year 1 the rate ratio is 0.88^0.5 = 0.94; later
# 0.77^0.5 = 0.88. A trial with 30% of its events in year 1 sees exp(0.3 × ln 0.94 + 0.7 × ln 0.88) = 0.90.

# %%
toy_hr = np.exp(0.3 * np.log(0.88 ** 0.5) + 0.7 * np.log(0.77 ** 0.5))  # toy: event-weighted hazard ratio
print(f"Toy: year 1 {0.88 ** 0.5:.3f}, later {0.77 ** 0.5:.3f}, trial HR {toy_hr:.3f}")  # 0.938, 0.877, 0.895
display(Image(filename="sources/src_ctt2010_webfig1_by_year.png", width=620))  # CTT by year

# %% [markdown]
# *Source.* CTT Collaboration. Efficacy and safety of more intensive lowering of LDL cholesterol. Lancet
# 2010;376:1670-81, web appendix, Webfigure 1, page 4. Peer-reviewed.

# %%
CTT = pd.read_csv(io.StringIO("""event_type,y0_1,y1_2,y2_3,y3_4,y4_5,y5plus
major coronary event,0.84,0.78,0.67,0.71,0.79,0.71
coronary revascularization,0.88,0.75,0.72,0.64,0.70,0.73
stroke,0.96,0.77,0.83,0.79,0.87,0.82
major vascular event,0.88,0.77,0.73,0.72,0.77,0.76
""")).set_index("event_type")  # rate ratio per 1 mmol/L lower LDL-C by year (CTT 2010 web appendix, Webfigure 1; observed)
display(CTT)  # show the table

# %% [markdown]
# **What Section 1 showed.** In year 0-1 each mmol/L cut major vascular events by 12% (0.88); from year 1-2 on, by
# 23-28%, with no sign of fading. Stroke responds later and less than coronary events.

# %% [markdown]
# ## Section 2. The base case's rate ratios: the CTT values, split into five types
#
# **Where it comes from.** Years 1 and 2: a broker note of 8 September 2026 that reproduced the CTT web appendix
# (secondary). The split into five types and the "year 3 on" values: the 3 Dec model (assumed).
#
# **The case for it.** We can check the base case's table against the CTT table. Combine the base case's two coronary types (CHD
# death, MI) with the step 03 mix and compare with CTT's "major coronary event"; do the same for the two
# revascularization types. If the table is CTT in disguise, the combined values must match.
#
# **Toy example: combining two types.** Type 1 is 30% of events with rate ratio 0.80; type 2 is 70% with 0.90. The
# combined rate ratio is exp(0.3 × ln 0.80 + 0.7 × ln 0.90) = 0.87.

# %%
print(f"Toy: exp(0.3 ln 0.80 + 0.7 ln 0.90) = {np.exp(0.3 * np.log(0.80) + 0.7 * np.log(0.90)):.2f}")  # toy result
RR = pd.read_csv(io.StringIO("""event_type,rr_year1,rr_year2,rr_year3on
CHD death,0.868,0.818,0.758
non-fatal MI,0.826,0.761,0.686
ischaemic stroke,0.960,0.770,0.830
urgent coronary revascularization,0.847,0.688,0.617
other coronary revascularization,0.932,0.854,0.815
"""))  # the base case: rate ratio per mmol/L by type and period (broker note of 8 Sep 2026 for years 1-2; 3 Dec model)
display(RR)  # show the base case's table
MIX1 = np.array(VALUE["mix_year1"])  # event mix in year 1 (step 03)
MIXL = np.array(VALUE["mix_later"])  # event mix later (step 03)
pairs = {"major coronary event": [0, 1], "coronary revascularization": [3, 4], "stroke": [2]}  # base-case types inside each CTT type
rows_cmp = []  # one row per CTT type and period
for ctt_type, idx in pairs.items():  # each CTT type
    for col, mix, ctt_val in [("rr_year1", MIX1, CTT.loc[ctt_type, "y0_1"]), ("rr_year2", MIXL, CTT.loc[ctt_type, "y1_2"]),
                              ("rr_year3on", MIXL, np.exp(np.log(CTT.loc[ctt_type, ["y2_3", "y3_4", "y4_5", "y5plus"]].astype(float)).mean()))]:  # each period
        w = mix[idx] / mix[idx].sum()  # weights of the base case types inside this CTT type
        combined = np.exp(np.sum(w * np.log(RR.loc[idx, col].values)))  # event-weighted combination
        rows_cmp.append({"CTT type": ctt_type, "period": col.replace("rr_", ""), "the base case combined": round(combined, 3), "CTT web appendix": round(float(ctt_val), 3)})  # row
CMP = pd.DataFrame(rows_cmp)  # the comparison table
CMP["difference"] = CMP["the base case combined"] - CMP["CTT web appendix"]  # the base case minus CTT
display(CMP)  # show it ("year3on" compares with the average of CTT years 2-3 to 5+, on the log scale)
if CHECK:  # stop if a quoted number moves
    assert CMP[CMP.period != "year3on"].difference.abs().max() <= 0.01  # years 1 and 2 match CTT within 0.01
    assert CMP[CMP.period == "year3on"].difference.abs().max() <= 0.02  # year 3 on within 0.02 of the CTT average

# %% [markdown]
# **What it shows.** Combined by the event mix, the base case's years 1 and 2 reproduce the CTT web appendix within 0.01 for
# coronary events, revascularization and stroke (observed). Its "year 3 on" values sit within 0.02 of CTT's average
# over years 2-3 to 5+. So the base case's table is the CTT table, split into five types.
#
# **Counter-evidence.** The split of CHD death from MI, and of urgent from other revascularization, is not in CTT; it
# is the 3 Dec model's choice. It hardly matters for MACE-4, because the combined values match CTT.
#
# **What Section 2 showed.** The base case's rate ratios are CTT's values by year; only the split into five types is
# assumed.

# %% [markdown]
# ## Section 3. Base case: no benefit in the first 6 months
#
# **Where it comes from.** Broker notes of 18 May and 13 September 2026, which reported that BROADWAY's curves separate
# at about day 200 (secondary). The company says the same (BROADWAY topline, 10 December 2024: "Kaplan-Meier curve
# separates at day 200").
#
# **The case for it.** (1) The company's landmark split of BROADWAY: HR 0.98 (95% CI 0.55-1.72) in months 0-6 and
# 0.66 (0.40-1.10) in months 6-12 (Investor Day slide 89; company statement; post hoc). (2) The peer-reviewed pooled
# analysis of BROADWAY and BROOKLYN: HR 0.77 over 12 months, with the reduction in the second 6 months (HR 0.60, 95% CI
# 0.37-0.99) (Nicholls et al., JACC 2025; step 04 shows the abstract).
#
# **Counter-evidence.** CTT still shows a 12% cut per mmol/L in year 0-1 (rate ratio 0.88 for major vascular events),
# so "no benefit" for 6 months is stricter than CTT. Here the base case is **more cautious** than the measured-inputs scenario,
# which uses CTT's year 0-1 values from day 0 (step 14 shows the size).

# %%
display(Image(filename="sources/src_invday_slide89_landmark.png", width=620))  # landmark split

# %% [markdown]
# *Source.* NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 89 (BROADWAY MACE-4, landmark analysis at 6
# months). Company statement; post hoc.
#
# **What Section 3 showed.** BROADWAY's own curves show no MACE-4 benefit before about 6 months and a large one after;
# the base case follows this. CTT would allow a small benefit in the first 6 months, so the delay is a cautious choice.

# %% [markdown]
# ## Section 4. Base case: when the events happen
#
# **The question.** What share of the interim and final events comes from each half-year of follow-up?
#
# **Why it matters.** Events late in follow-up see more benefit. The hazard ratio is the event-weighted average.
#
# **Where it comes from.** The 3 Dec model (assumed). **The case for it:** we repeat step 01's accrual calculation and
# split the expected events by half-year of follow-up, at the date the middle later rate reaches 1,200 events (and
# 1,530 for the final). The two should agree.

# %%
TIMING = pd.read_csv(io.StringIO("""half_year,period,share_interim,share_final
1,year 1,0.1802,0.1413
2,year 1,0.1658,0.1300
3,year 2,0.1227,0.0962
4,year 2,0.1192,0.0935
5,year 3 on,0.1136,0.0891
6,year 3 on,0.1103,0.0866
7,year 3 on,0.0902,0.0842
8,year 3 on,0.0558,0.0819
9,year 3 on,0.0295,0.0781
10,year 3 on,0.0114,0.0592
11,year 3 on,0.0013,0.0354
12,year 3 on,0.0000,0.0178
13,year 3 on,0.0000,0.0060
14,year 3 on,0.0000,0.0007
"""))  # 3 Dec model: share of interim and final MACE-4 events in each half-year of follow-up (assumed)

N = VALUE["n_patients"]  # 9,541 patients (step 01)
first, last = VALUE["enrolment_months"]  # enrolment months (step 01)
ENROL = pd.date_range(first + "-01", last + "-01", freq="MS") + pd.Timedelta(days=14)  # mid-month enrolment dates
L1, L2, MU = VALUE["lambda1_per_py"], VALUE["lambda2_per_py"][1], VALUE["other_exit_per_py"]  # rates (step 01), middle later rate
DATES = pd.date_range("2026-01-01", "2028-12-31", freq="D")  # candidate analysis dates
T = np.clip((DATES.values[:, None] - ENROL.values[None, :]) / np.timedelta64(1, "D") / 365.25, 0, None)  # follow-up, years


def cum_events(t):  # expected share of a group with a first MACE-4 event within t years (step 01's formula)
    a1, a2 = L1 + MU, L2 + MU  # total exit rates in year 1 and later
    return L1 / a1 * (1 - np.exp(-a1 * np.minimum(t, 1))) + np.exp(-a1) * L2 / a2 * (1 - np.exp(-a2 * np.clip(t - 1, 0, None)))  # two-piece hazard


total = N / len(ENROL) * cum_events(T).sum(axis=1)  # expected events on each date
model_shares = {}  # share of events by half-year, at the interim and the final
for label, target in [("interim", VALUE["d4_interim"]), ("final", VALUE["d4_final"])]:  # the two analyses
    i = np.searchsorted(total, target)  # date the target is reached
    t = T[i]  # follow-up of each group on that date
    by_half = []  # expected events in each half-year of follow-up
    for h in range(14):  # half-years 1 to 14 (h = 0 is the first)
        upto_end = cum_events(np.minimum(t, (h + 1) / 2))  # events per patient up to the end of this half-year, or to the cut-off date if earlier
        upto_start = cum_events(np.minimum(t, h / 2))  # events per patient up to the start of this half-year
        by_half.append(N / len(ENROL) * (upto_end - upto_start).sum())  # patients per enrolment month x events in this half-year, added over the months
    model_shares[label] = np.array(by_half) / np.sum(by_half)  # shares that add to 1
TIMING["accrual_interim"] = model_shares["interim"].round(4)  # step 01 model, interim
TIMING["accrual_final"] = model_shares["final"].round(4)  # step 01 model, final
display(TIMING)  # show both
YEAR1_DEC3, YEAR1_MODEL = TIMING.share_interim[:2].sum(), TIMING.accrual_interim[:2].sum()  # share of interim events in year 1
LATE_DEC3, LATE_MODEL = TIMING.share_interim[4:].sum(), TIMING.accrual_interim[4:].sum()  # share in year 3 on
print(f"Share of interim events in year 1: 3 Dec model {YEAR1_DEC3:.3f}, accrual model {YEAR1_MODEL:.3f}")  # print
print(f"Share in year 3 on: 3 Dec model {LATE_DEC3:.3f}, accrual model {LATE_MODEL:.3f}")  # print
if CHECK:  # stop if a quoted number moves
    assert abs(TIMING.share_interim.sum() - 1) < 1e-3 and abs(TIMING.share_final.sum() - 1) < 1e-3  # shares add to 1
    assert abs(YEAR1_DEC3 - 0.346) < 0.0005  # quoted below
    assert abs(YEAR1_MODEL - YEAR1_DEC3) < 0.03 and abs(LATE_MODEL - LATE_DEC3) < 0.03, (YEAR1_MODEL, LATE_MODEL)  # the two agree within 3 points

# %% [markdown]
# **What it shows.** Both calculations put about 35% of interim events in year 1 and about 40% in year 3 or later
# (exact values in the table). The 3 Dec timing agrees with the public accrual model within 3 points in each block.
#
# **What Section 4 showed.** About a third of the interim events come from year 1, when LDL-C lowering does little;
# the rest come from years 2 and later, when it does most.

# %% [markdown]
# ## Section 5. The base case's MACE-4 hazard ratio, by hand
#
# **The question.** What true MACE-4 hazard ratio do steps 03-06 imply at k = 1 (the full statin benefit, step 07)?
#
# **What we do.** For each half-year h:
#
# 1. The **mixed log rate ratio per mmol/L** b(h) = Σ over types of (mix share × ln rate ratio), with the year-1 mix
#    in year 1 and the later mix after.
# 2. The **log HR of that half-year** = LDL-C fall in mmol/L (0.97, step 04) × lipid worth (1.0, step 05) × b(h); zero
#    in half-year 1 (no benefit in the first 6 months).
# 3. The **interim log HR** = Σ over half-years of (share of interim events × log HR of that half-year).
#
# The sign: ln of a rate ratio below 1 is negative, so a negative log HR means fewer events on obicetrapib.

# %%
DMMOL = VALUE["ldl_fall_mmol"] * VALUE["lipid_worth"][0]  # effective LDL-C fall, mmol/L (steps 04 and 05)
b = {}  # mixed log rate ratio per mmol/L for each period
for col, mix in [("rr_year1", MIX1), ("rr_year2", MIXL), ("rr_year3on", MIXL)]:  # each period with its mix
    b[col] = float(np.sum(mix / mix.sum() * np.log(RR[col].values)))  # event-weighted log rate ratio per mmol/L
period_col = {"year 1": "rr_year1", "year 2": "rr_year2", "year 3 on": "rr_year3on"}  # period -> column
TIMING["log_hr"] = [0.0 if r.half_year == 1 else DMMOL * b[period_col[r.period]] for r in TIMING.itertuples()]  # log HR of each half-year
TIMING["hr"] = np.exp(TIMING.log_hr)  # HR of each half-year
LOG_HR4_INT = float(np.sum(TIMING.share_interim * TIMING.log_hr))  # interim MACE-4 log HR at k = 1
d4i, d4f = VALUE["d4_interim"], VALUE["d4_final"]  # interim and final events (step 01)
TIMING["share_added"] = (TIMING.share_final * d4f - TIMING.share_interim * d4i) / (d4f - d4i)  # timing of the events added after the interim
LOG_HR4_ADD = float(np.sum(TIMING.share_added * TIMING.log_hr))  # log HR of the added events at k = 1
display(TIMING[["half_year", "period", "share_interim", "share_added", "log_hr", "hr"]].round(4))  # show the build
print("Mixed log rate ratio per mmol/L:", {k: round(v, 4) for k, v in b.items()})  # print
print(f"Interim MACE-4 HR at k = 1: exp({LOG_HR4_INT:.4f}) = {np.exp(LOG_HR4_INT):.3f}; added events: {np.exp(LOG_HR4_ADD):.3f}")  # 0.800
if CHECK:  # stop if a quoted number moves
    assert abs(np.exp(LOG_HR4_INT) - 0.800) < 0.0005  # quoted below
    assert abs(TIMING.share_added.sum() - 1) < 1e-3  # added-event shares add to 1
    assert abs(np.exp(LOG_HR4_ADD) - 0.718) < 0.0005, np.exp(LOG_HR4_ADD)  # quoted below

# %%
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.05], "hspace": 0.12})  # two panels, one time axis
edges = np.r_[0, TIMING.half_year / 2]  # half-year edges, in years
ax1.stairs(TIMING.hr, edges, color=GOLD, lw=2.2, baseline=None)  # the base case: HR in each half-year at k = 1
ax1.axhline(np.exp(LOG_HR4_INT), color=INK, ls="--", lw=0.8)  # event-weighted interim HR
ax1.text(6.95, np.exp(LOG_HR4_INT) + 0.012, f"Interim MACE-4 HR, event-weighted: {np.exp(LOG_HR4_INT):.3f}", fontsize=8, color=INK, ha="right")  # label
ax1.text(0.55, 0.985, "No benefit in months 0-6", fontsize=8, color=INK, va="top")  # label
ax1.text(2.05, TIMING.hr.iloc[-1] - 0.012, f"After 2 years: HR {TIMING.hr.iloc[-1]:.3f} in each half-year", fontsize=8, color=INK, va="top")  # label
ax1.set_ylim(0.68, 1.02)  # HR range
ax1.set_ylabel("HR in that half-year")  # y axis
ax1.set_title("The base case's effect deepens with follow-up, but a third of interim events come in year 1")  # takeaway
x = TIMING.half_year / 2 - 0.25  # middle of each half-year
ax2.bar(x, 100 * TIMING.share_interim, width=0.44, color=GOLD, label="Interim events, 3 Dec model (the base case)")  # the base case's timing
ax2.plot(x, 100 * TIMING.accrual_interim, "o", color=INK, ms=5, mec="white", mew=1.0, label="Interim events, step 01 accrual model (check)")  # public check
ax2.stairs(100 * TIMING.share_final, edges, color=NOTE, lw=1.2, ls="--", baseline=None, label="Final events, 3 Dec model")  # final timing
ax2.set_xlim(0, 7)  # x range
ax2.set_ylim(0, 21)  # share range
ax2.set_xlabel("Years since randomization")  # x axis
ax2.set_ylabel("Share of events (%)")  # y axis
ax2.legend(loc="upper right")  # which mark is which
fig.savefig(FIG_DIR / "fig01_hr_build.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_hr_build.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** At the full statin benefit (k = 1), the base case's MACE-4 hazard ratio falls from 1.00 in months 0-6 to 0.72
# from year 3 on; weighted by when the interim events happen, it is 0.800. Top: hazard ratio in each half-year of
# follow-up, from LDL-C fall 0.97 mmol/L × worth 1.0 × the mixed CTT rate ratio per mmol/L (gold); dashed line: the
# event-weighted interim HR. Bottom: share of interim MACE-4 events in each half-year in the 3 Dec model (gold bars) and
# in step 01's public accrual model (black dots, a check); dashed line: share of final events. Modelled. Source: steps
# 01, 03-05; CTT web appendix; 3 Dec model.
#
# **What it shows.** At k = 1, the base case's true MACE-4 hazard ratio at the interim is 0.800: a 20% risk reduction. The
# events added between the interim and the final come later in follow-up, so their HR is lower (0.718). The company
# expects an 18-22% reduction (fireside chat after the AHA 2026 meeting); the base case matches it.
#
# **What Section 5 showed.** Steps 03-06 give a true interim MACE-4 HR of 0.800 at the full statin benefit per
# mmol/L. Step 07 asks whether obicetrapib delivers that full benefit (k).

# %% [markdown]
# ### Check yourself
#
# 1. CTT's rate ratio per mmol/L is 0.88 in year 0-1 and about 0.77 after. What does that mean for a trial whose events come early?
#
# <details><summary>Answer</summary>
#
# It sees less benefit. Early events happened before the benefit had built up.
#
# </details>
#
# 2. After two years the base case's hazard ratio in each half-year is 0.718. Why is the interim hazard ratio only 0.800?
#
# <details><summary>Answer</summary>
#
# Because it is the event-weighted average, and about a third of the interim events come in year 1, including the first six months with no benefit at all.
#
# </details>
#
# ### Try one change
#
# The base case assumes no benefit in months 0-6. **Predict:** if the benefit started on day 1 at the CTT year-1 value, would the interim hazard ratio at k = 1 move a little or a lot? The next cell removes the delay.

# %%
log_hr_no_delay = TIMING.log_hr.copy()  # ln(HR) of each half-year, as in the base case
log_hr_no_delay.iloc[0] = DMMOL * b["rr_year1"]  # give the first half-year the year-1 benefit in place of none
hr_no_delay = np.exp(np.sum(TIMING.share_interim * log_hr_no_delay))  # event-weighted interim HR without the delay
print(f"Interim MACE-4 HR at k = 1: {np.exp(LOG_HR4_INT):.3f} with the 6-month delay, {hr_no_delay:.3f} without it")  # the two values
if CHECK:  # stop if a number quoted in the answer moves
    assert abs(hr_no_delay - 0.782) < 0.0005, "0.782 without the delay"  # quoted in the answer

# %% [markdown]
# **Answer.** A little: from 0.800 to 0.782. The first half-year holds 18% of the interim events, but its year-1 benefit
# is small. Step 14 measures what this does to the stop chance.

# %% [markdown]
# ### What step 06 passes on

# %%
rows = pd.DataFrame([  # this step's rows: name, value, unit, status, source, alternative
    ("rr_by_type", {c: RR[c].tolist() for c in ["rr_year1", "rr_year2", "rr_year3on"]}, "rate ratio per mmol/L, types in step 03 order", "secondary (years 1-2 = CTT web appendix); assumed (split, year 3 on)", "a broker note of 8 Sep 2026; 3 Dec model", "CTT web appendix values for years 0-1 to 5+"),
    ("half_year_period", TIMING.period.tolist(), "period of each half-year 1-14", "assumed", "3 Dec model", "follow-up years 0-1 to 5+"),
    ("no_benefit_half_years", [1], "half-years with no benefit", "secondary; company statement", "broker notes 18 May and 13 Sep 2026; Investor Day slide 89", "benefit from day 0"),
    ("share_interim_by_half_year", TIMING.share_interim.tolist(), "share of interim MACE-4 events", "assumed (checked against step 01)", "3 Dec model", "v03 accrual model by follow-up year"),
    ("share_final_by_half_year", TIMING.share_final.tolist(), "share of final MACE-4 events", "assumed", "3 Dec model", "v03 accrual model by follow-up year"),
    ("hr4_interim_at_k1", round(float(np.exp(LOG_HR4_INT)), 4), "true MACE-4 HR at the interim, k = 1", "modelled", "Step 06", "not used"),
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
# **What Step 06 showed.** The base case's rate ratios are the CTT web appendix values by year, split into five types. With
# no benefit in months 0-6 (as BROADWAY's curves show) and the 3 Dec event timing (which matches the public accrual
# model), the true interim MACE-4 HR at the full statin benefit is 0.800.
