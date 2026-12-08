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
# # PREVAIL step 06: The CTT benefit per mmol/L for each year
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How much each mmol/L of LDL-C lowering cuts each type of event in each year after randomization.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("06", globals())  # run steps 01 to 05 silently, once per kernel
THIS_STEP = "06"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 06. The CTT benefit per mmol/L for each year
#
# **The question.** How much each mmol/L of LDL-C lowering cuts each type of event in each year after randomization.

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
# ### What step 06 passes on
#
# The values below go to `outputs/step06.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [(f"ctt_rr_{row.event_type.split(' (')[0].replace(' ', '_')}", [row.y0_1, row.y1_2, row.y2_3, row.y3_4, row.y4_5, row.y5plus],
   "rate ratio per mmol/L, years 0-1, 1-2, 2-3, 3-4, 4-5, 5+", "observed", "CTT 2010 web appendix, Webfigure 1") for row in CTT.itertuples()])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 06 showed.** Each mmol/L cuts major vascular events by 12% in year 0-1 and by 23-28% in each later year, with no sign of fading.
