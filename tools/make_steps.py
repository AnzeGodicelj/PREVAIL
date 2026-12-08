"""Build v03/stepNN_*.py: one notebook per modelling step, cut from v02/PREVAIL_main.py without changing its code.

Each step runs the earlier steps silently first (run_earlier_steps, defined in step 00), keeps the v02 section code
as it was, and ends by saving its inputs to outputs/stepNN.json and outputs/inputs_ledger.csv.
Usage: python tools/make_steps.py
"""
from pathlib import Path

import jupytext
from nbformat.v4 import new_code_cell, new_markdown_cell

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "v02" / "PREVAIL_main.py"
DST = REPO / "v03"
main = jupytext.read(SRC)
cells = main.cells

# ---- split v02 cell 42 (LDL-C path text + lipid-worth text) into two cells
SPLIT_AT = "**Which lipid number carries the benefit?**"
c42 = cells[42].source
assert SPLIT_AT in c42
cell_42a = new_markdown_cell(c42[:c42.index(SPLIT_AT)].rstrip())
cell_42b = new_markdown_cell(c42[c42.index(SPLIT_AT):])

# ---- settings cell: version, chart folder, and the step tools
settings = cells[2].source
settings = settings.replace('VERSION = "v02"  # version of this delivery', 'VERSION = "v03"  # version of this delivery')
settings = settings.replace('FIG_DIR = Path("figures_main")', 'FIG_DIR = Path("figures_step00")')
assert 'VERSION = "v03"' in settings and 'figures_step00' in settings
STEP_TOOLS = '''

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
'''
settings = settings + STEP_TOOLS


def prereq(step):
    """Code cell that runs the earlier steps and sets this step's chart folder."""
    return new_code_cell(f'''from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("{step}", globals())  # run steps 01 to {int(step) - 1:02d} silently, once per kernel
THIS_STEP = "{step}"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{{THIS_STEP}}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {{THIS_STEP}}: earlier steps loaded ({{', '.join(STEPS_DONE)}})")  # confirm''')


# ---- the steps: number, file stem, title, what it solves, v02 cells, saved outputs (code), summary
STEPS = [
    ("01", "events", "Trial design and event accrual",
     "How many MACE-4 events PREVAIL will have at the interim and at the final analysis, and when.",
     list(range(3, 21)),
     '''[("lambda1_per_100py", LAMBDA1 * 100, "MACE-4 events per 100 patient-years, year 1, both arms pooled", "company statement (read off a chart)", "investor presentation 4 Nov 2026, slide 26"),
 ("lambda2_range_per_100py", [LAM2_LO * 100, LAM2_HI * 100], "MACE-4 events per 100 patient-years after year 1", "assumed", "press release 7 May 2026 ('lower than expected')"),
 ("interim_cutoff_window", ["2026-11-01", "2026-12-31"], "date", "company statement (4Q 2026)", "press release 4 Nov 2026"),
 ("final_over_interim_events", [1.25, 1.30], "ratio", "company statement", "transcript 30 Nov 2026 (25-30% more events)"),
 ("interim_events_window", [float(d_window.min()), float(d_window.max())], "MACE-4 events", "modelled", "Step 01"),
 ("median_followup_1dec2026", MEDIAN_FU_DEC1, "years", "modelled", "Step 01")]''',
     "The 4Q 2026 interim window holds about 1,065 to 1,360 MACE-4 events, and the final adds 25-30%. A lower event rate delays the analysis; it does not weaken it."),
    ("02", "test_statistic", "From patient records to a test statistic",
     "How noisy an observed hazard ratio is for a given number of events, so the simulation can draw test results.",
     list(range(21, 31)),
     '''[("logrank_variance_ratio", demo_var / (demo_D / 4), "simulated variance / (D / 4)", "modelled (simulation)", "Step 02"),
 ("z_shortcut", "z = -ln(HR) x sqrt(D) / 2 + Normal noise", "formula", "standard result, checked by simulation", "Step 02")]''',
     "With 1:1 randomization the log-rank score's variance is about D/4, so the test statistic is about -ln(HR) x sqrt(D)/2 plus standard Normal noise. The simulation uses this shortcut."),
    ("03", "endpoint_change", "The 2026 endpoint change",
     "How many events counting all coronary revascularizations adds, and whether those events respond to LDL-C lowering.",
     list(range(31, 37)),
     '''[("added_events_low", added_low, "share of the narrower MACE-4 count", "modelled from FOURIER placebo counts", "FOURIER NEJM 2017, Table 2"),
 ("added_events_high", added_high, "share of the narrower MACE-4 count", "modelled from FOURIER placebo counts", "FOURIER NEJM 2017, Table 2")]''',
     "Counting all revascularizations adds about 20-38% MACE-4 events (company: about 20%). It raises power for MACE-4 and does nothing for MACE-3."),
    ("04", "ldl_path", "The LDL-C path obicetrapib keeps",
     "How much LDL-C lowering obicetrapib keeps in year 1 and in later years.",
     list(range(37, 42)) + ["42a"],
     '''[("ldl_fall_year1_pct", LDL_YEAR1, "% placebo-adjusted, time-averaged over year 1", "observed", "BROADWAY NEJM 2025, Table 2"),
 ("ldl_fall_later_pct", [L_LATE_LO, L_LATE_HI], "% placebo-adjusted after year 1", "assumed from BROADWAY days 270-365", "BROADWAY NEJM 2025, Table 2"),
 ("ldl_loss_per_year", [ATT_LO, ATT_HI], "share of the effect lost each later year", "assumed", "Step 04"),
 ("baseline_ldl_mmol", BASE_LDL_MMOL, "mmol/L", "company statement", "investor presentation 4 Nov 2026, slide 25 (103 mg/dL)"),
 ("apob_over_ldl_obicetrapib", APOB_RATIO_OBI, "apoB fall / LDL-C fall", "observed", "BROADWAY NEJM 2025, Table 2")]''',
     "Obicetrapib lowers LDL-C by about 31.5% averaged over year 1 and by 24-30% later in everyone randomized, but apoB by only 0.57 times as much."),
    ("05", "lipid_worth", "Lipid worth: apoB against LDL-C",
     "How much each point of obicetrapib's LDL-C lowering is worth, compared with the drugs behind the CTT and k calibrations.",
     ["42b"] + list(range(43, 46)),
     '''[("apob_over_ldl_evolocumab", APOB_RATIO_REF, "apoB fall / LDL-C fall", "observed", "VESALIUS-CV NEJM 2026, p.120"),
 ("worth_apob_reading", M_LOW, "worth relative to the reference drugs", "observed ratio of ratios", "Step 05"),
 ("ference_apob_ratio", [APOB_RATIO_FER, APOB_RATIO_FER_SE], "per-apoB benefit, discordant / LDL-C variants (estimate, SE)", "observed (genetic)", "Ference JAMA 2017, Figure 4"),
 ("lipid_worth", [WORTH_MEAN, WORTH_SD], "mean and SD, cut at 0 and 1", "assumed formula on observed inputs", "Step 05"),
 ("nonhdl_over_ldl_mgdl", [NONHDL_RATIO[84], NONHDL_RATIO[365]], "non-HDL-C fall / LDL-C fall in mg/dL, days 84 and 365", "observed", "BROADWAY Table 2; Investor Day slide 93")]''',
     "Genetic evidence says the benefit follows apoB, so each point of obicetrapib's LDL-C lowering counts about 0.78 (SD 0.15) of a point for the reference drugs."),
    ("06", "ctt_by_year", "The CTT benefit per mmol/L for each year",
     "How much each mmol/L of LDL-C lowering cuts each type of event in each year after randomization.",
     list(range(46, 51)),
     '''[(f"ctt_rr_{row.event_type.split(' (')[0].replace(' ', '_')}", [row.y0_1, row.y1_2, row.y2_3, row.y3_4, row.y4_5, row.y5plus],
   "rate ratio per mmol/L, years 0-1, 1-2, 2-3, 3-4, 4-5, 5+", "observed", "CTT 2010 web appendix, Webfigure 1") for row in CTT.itertuples()]''',
     "Each mmol/L cuts major vascular events by 12% in year 0-1 and by 23-28% in each later year, with no sign of fading."),
    ("07", "delivery_factor", "How much of the CTT benefit add-on drugs deliver (k)",
     "The share of the CTT-predicted benefit per mmol/L that a new non-statin drug delivers, and a check against the CETP-inhibitor trials.",
     list(range(51, 60)),
     '''[("k", [K_MEAN, K_SD], "mean and SD of the delivered share (cut at 0)", "computed from five trials; SD assumed", "Step 07"),
 ("k_by_trial", dict(zip(ADDON.trial, ADDON.k.round(4))), "delivered share", "modelled from observed HRs", "IMPROVE-IT, FOURIER, ODYSSEY, CLEAR, VESALIUS-CV"),
 ("k_standard_error", K_SE, "standard error of the mean", "modelled", "Step 07"),
 ("reveal_predicted_hr", REVEAL_PRED, "hazard ratio", "modelled (check: observed 0.93)", "REVEAL NEJM 2017"),
 ("cetp_other_predicted_hr", dict(zip(CETP_OTHER.trial, CETP_OTHER.pred_hr.round(4))), "hazard ratio", "modelled (observed 1.25 and 1.04)", "ILLUMINATE 2007; dal-OUTCOMES 2012")]''',
     "Newer add-on drugs delivered on average 59% of the CTT-predicted benefit (spread 0.20). The same method predicts REVEAL well and dal-OUTCOMES' null result; ILLUMINATE's harm was off-target."),
    ("08", "broadway_mace", "BROADWAY's own MACE result as evidence",
     "How BROADWAY's exploratory MACE-4 result (HR 0.79) should weight the possible worlds.",
     list(range(60, 63)),
     '''[("broadway_log_hr", LHR_BW_OBS, "log hazard ratio, MACE-4, 1 year", "observed (exploratory)", "BROADWAY NEJM 2025, p.59"),
 ("broadway_log_hr_se", SE_BW, "standard error", "observed", "BROADWAY NEJM 2025, p.59"),
 ("broadway_baseline_ldl_mmol", BW_BASE_MMOL, "mmol/L", "observed", "BROADWAY NEJM 2025, Table 1")]''',
     "BROADWAY's MACE-4 HR of 0.79 (standard error 0.19 on the log scale) reweights the worlds a little toward a working drug; the company's landmark split fits the CTT lag."),
    ("09", "mace3_ratio", "MACE-3 against MACE-4",
     "How MACE-3's effect relates to MACE-4's, from trials that report both.",
     list(range(63, 66)),
     '''[("mace3_log_ratio", [R3_MEAN, R3_SD], "ln HR3 / ln HR4, mean and SD", "observed in five trials; SD as spread", "six outcome trials, Step 09"),
 ("mace3_log_ratio_pooled", R3_POOLED, "pooled over six trials", "observed", "Step 09"),
 ("mace3_hr_gap_mean", GAP_MEAN, "HR4 - HR3", "observed", "Step 09")]''',
     "In six outcome trials the 3-point HR was 0 to 0.06 below the wider composite's; on the log scale MACE-3's effect is 1.23 times MACE-4's."),
    ("10", "event_rates", "Event rates and the MACE-3 share",
     "How placebo event rates relate to baseline LDL-C in recent outcome trials, what share of MACE-4 events are MACE-3 events, and what the blinded rate can tell.",
     list(range(66, 79)),
     '''[("mace3_share_range_trials", [CVOT.mace3_share.min(), CVOT.mace3_share.max()], "MACE-3 events / MACE-4 events", "observed", "Step 10 table"),
 ("corr_baseline_ldl_vs_rate", CORR_LDL_RATE, "correlation across trials", "observed", "Step 10 table")]''',
     "In nine recent trials baseline LDL-C does not predict the control-arm event rate; 49-72% of 4-point events are 3-point events. The blinded rate cannot separate a drug effect from a lower placebo rate."),
    ("11", "boundaries", "Interim and final boundaries",
     "Which observed hazard ratios clear the interim bars, what the final bar is, and how likely both endpoints are to cross together.",
     list(range(79, 91)),
     '''[("hr_needed_mace4_interim", b.loc["p01_two_sided", "observed HR needed, MACE-4 (1,200 events)"], "observed HR (1,200 events)", "modelled from the company's p < 0.01", "transcript 30 Nov 2026"),
 ("hr_needed_mace3_interim", b.loc["obrien_fleming", "observed HR needed, MACE-3 (690 events)"], "observed HR (690 events)", "modelled (O'Brien-Fleming-type bar, assumed)", "Step 11"),
 ("final_two_sided_p", b.loc["p01_two_sided", "final two-sided p"], "p-value", "modelled (2.5% one-sided overall)", "Step 11")]''',
     "A stop needs an observed MACE-4 HR of about 0.86 or lower and a MACE-3 HR of about 0.85 or lower; the final MACE-4 test then needs two-sided p < 0.049."),
    ("12", "forecast", "The forecast",
     "The chance of a stop at the interim and of a MACE-4 win by the full analysis, combining every input of steps 01-11.",
     list(range(91, 102)),
     '''[("p_stop_interim", P_STOP, "probability", "modelled", "Step 12"),
 ("p_win_by_full_analysis", P_SUCCESS, "probability", "modelled", "Step 12"),
 ("p_win_at_final_if_continued", P_WIN_IF_CONT, "probability", "modelled", "Step 12"),
 ("p_mace4_cross_interim", P_CROSS4, "probability", "modelled", "Step 12"),
 ("p_mace3_cross_interim", P_CROSS3, "probability", "modelled", "Step 12"),
 ("true_hr4_interim_median_drug_works", HR4_MED, "hazard ratio", "modelled", "Step 12"),
 ("mace3_share_of_mace4", [S3_LO, S3_HI], "share", "assumed from Step 10", "Step 12"),
 ("stroke_share_of_mace3", STROKE_SHARE, "share", "observed (REVEAL placebo)", "REVEAL NEJM 2017, Figure 2"),
 ("p_no_benefit", P_NULL, "probability", "assumed", "Step 12")]''',
     "Across 200,000 simulated worlds, PREVAIL stops for efficacy at the interim in about 12% and wins on MACE-4 by the full analysis in about 39%."),
    ("13", "continue_futility", "What \"the trial continues\" means, and futility",
     "How far the interim HR can stray from the truth, what a continue tells us, and what a futility rule would add.",
     list(range(102, 109)),
     '''[("observed_hr4_if_stopped_median", OBS_IF_STOP, "hazard ratio", "modelled", "Step 13"),
 ("p_futility_stop_dal_rule", P_FUT, "probability (conditional on a dal-OUTCOMES-type rule)", "modelled", "dal-OUTCOMES appendix p.3; Step 13"),
 ("p_continue_dal_rule", P_CONT_FUT, "probability", "modelled", "Step 13"),
 ("p_win_after_continue_dal_rule", P_WIN_IF_CONT_FUT, "probability", "modelled", "Step 13")]''',
     "Trials that stop report effects about 0.06 better than the truth. A continue lowers the final-win chance to 31%; with a dal-OUTCOMES-type futility rule, a futility stop (38%) is three times as likely as an efficacy stop and a continue raises it to 53%."),
    ("14", "sensitivity", "Sensitivity to the method",
     "How much the two main chances move when one assumption changes at a time.",
     list(range(109, 113)),
     '''[("stop_range_single_changes", [SENS_TABLE["stop at interim (%)"].min(), SENS_TABLE["stop at interim (%)"].max()], "percent", "modelled", "Step 14"),
 ("win_range_single_changes", [SENS_TABLE["win by full analysis (%)"].min(), SENS_TABLE["win by full analysis (%)"].max()], "percent", "modelled", "Step 14")]''',
     "The answer depends most on k and on whether LDL-C lowering holds; under every single change a stop stays less likely than not (5% to 36%)."),
    ("15", "frozen_forecast", "The frozen forecast and how to score it",
     "What exactly is forecast, frozen with its date, and how each readout will be scored.",
     list(range(113, 120)),
     '''[("frozen_p_stop_interim", FROZEN["p_stop_interim"], "probability", "modelled, frozen 8 Dec 2026", "outputs/results_main.json"),
 ("frozen_p_win_by_full_analysis", FROZEN["p_win_by_full_analysis"], "probability", "modelled, frozen 8 Dec 2026", "outputs/results_main.json")]''',
     "The frozen forecast is a 12% chance of a stop at the interim and a 39% chance of a MACE-4 win by the full analysis (31% if the trial continues)."),
]

SECTION_MAP = """| Step | v02 main-report sections | Input it gives the simulation |
|---|---|---|
| 00 | 0 | settings, seeds, tools |
| 01 | 1, 2 | event counts and timing |
| 02 | 3 | noise of the test statistic |
| 03 | 4 | events added by the 2026 endpoint change |
| 04 | 5.1 (first part) | LDL-C path |
| 05 | 5.1 (second part) | lipid worth |
| 06 | 5.2 | CTT benefit per mmol/L by year |
| 07 | 5.3, 5.4 | delivery factor k, CETP checks |
| 08 | 5.5 | BROADWAY MACE weight |
| 09 | 5.6, 5.7 | MACE-3 against MACE-4 |
| 10 | 6 | event rates, MACE-3 share |
| 11 | 7, 8 | boundaries, double requirement |
| 12 | 9 | the forecast |
| 13 | 10 | interim noise, continue, futility |
| 14 | 11 | sensitivity |
| 15 | 12, 13 | frozen forecast, scoring, sources |"""


def header(step, title, solves, extra=""):
    return new_markdown_cell(f"""# PREVAIL step {step}: {title}

**Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
The forecast numbers are the same as in v02; v03 only splits the work into steps.

**What this step solves.** {solves}

This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
numbers inside the step are those of the v02 main report.{extra}""")


DST.mkdir(exist_ok=True)
# ---- step 00
nb0 = jupytext.read(SRC)
nb0.cells = [header("00", "Settings and tools",
                    "Which settings, seeds and tools every later step uses.",
                    "\n\n**How the steps fit together.** Each later step solves one input of the simulation and saves it to "
                    "`outputs/inputs_ledger.csv`. Run the steps in order, or run any one step alone: it runs the steps "
                    "before it first.\n\n" + SECTION_MAP),
             new_markdown_cell("## Step 00. Settings and tools"),
             cells[1], new_code_cell(settings),
             new_markdown_cell("**What Step 00 showed.** Every later step uses these settings and tools. The seeds fix "
                               "every number, so each run gives the same results on any computer.")]
jupytext.write(nb0, DST / "step00_settings.py", fmt="py:percent")

for step, stem, title, solves, idx, outputs, summary in STEPS:
    body = []
    for i in idx:
        body.append(cell_42a if i == "42a" else cell_42b if i == "42b" else cells[i])
    nb = jupytext.read(SRC)
    nb.cells = ([header(step, title, solves), prereq(step), new_markdown_cell(f"## Step {step}. {title}\n\n**The question.** {solves}")]
                + body
                + [new_markdown_cell(f"### What step {step} passes on\n\nThe values below go to `outputs/step{step}.json` and to "
                                     "the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source."),
                   new_code_cell(f"save_outputs(THIS_STEP, {outputs})  # save this step's inputs to the ledger"),
                   new_markdown_cell(f"**What Step {step} showed.** {summary}")])
    FIGURE_FIXES = {"09": [("in Section 9. Figure 10 there shows it.", "in Section 9 (step 12). Step 12, Figure 1, shows it.")],
                    "10": [("quoted in the Figure 6 legend", "quoted in the Figure 1 legend"), ("(the table and Figure 6)", "(the table and Figure 1)"),
                           ("Figure 7 plots this", "Figure 2 plots this")],
                    "12": [("Figure 12 shows the expected curves", "Figure 3 shows the expected curves")]}  # v02 figure numbers -> step figure numbers
    for c in nb.cells:  # apply the fixes
        for a, b in FIGURE_FIXES.get(step, []):  # this step's fixes
            c.source = c.source.replace(a, b)  # replace
    jupytext.write(nb, DST / f"step{step}_{stem}.py", fmt="py:percent")
    print("wrote", f"step{step}_{stem}.py", len(nb.cells), "cells")
