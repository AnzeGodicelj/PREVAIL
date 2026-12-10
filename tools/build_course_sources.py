"""Build the course's source tables from the forecast (version v08): every PREVAIL input the course uses, with its
value, kind, source text, screenshot files and, where there is no screenshot, the reason.

Writes course/data/sources_v08.csv and course/data/screenshot_citations.csv, and copies the screenshots into
course/data/sources/. The screenshot map is the one of v08 step 19, plus the Investor Day slides 95-98 and 136 and
the trial-paper crops that the course adds.

Usage: python tools/build_course_sources.py
"""
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V, C = ROOT / "v08", ROOT / "course"
s = (V / "step19_assumption_register.py").read_text()
ns = {}
exec(s[s.index('NEJM = "N Engl J Med"'):s.index("LABEL = {}  #")], ns)  # SHOTS, SHOT_OF and NO_SHOT of step 19
SHOTS, SHOT_OF, NO_SHOT = dict(ns["SHOTS"]), {k: list(v) for k, v in ns["SHOT_OF"].items()}, dict(ns["NO_SHOT"])
NEJM = "N Engl J Med"
SHOTS.update({  # screenshots the course adds
    "src_invday_slide95_cvot_rates.png": "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 95 (PREVAIL blinded rates and baseline: age, LDL-C, diabetes, earlier MI, against other trials). Company statement.",
    "src_invday_slide96_dropin.png": "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 96 (event rates across trials; drop-in illustrated as 1% and a 4.5% event rate). Company statement.",
    "src_invday_slide97_dropouts.png": "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 97 (PREVAIL drop-in and dropouts 'in the low single digit percentages'). Company statement.",
    "src_invday_slide98_design.png": "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 98 ('increased number of events at interim and end of study'). Company statement.",
    "src_invday_slide136_timeline.png": "NewAmsterdam Pharma, Investor Day, 5 August 2026, slide 136 (pipeline timeline: PREVAIL initiation 2022, enrolment complete 2024, interim late 2026). Company statement; dates read off a chart.",
    "src_fourier_dropout.png": f"FOURIER. {NEJM} 2017;376:1713-22, Results, page 1715 (drug stopping, consent withdrawal, loss to follow-up). Peer-reviewed.",
    "src_vesalius_dropout.png": f"VESALIUS-CV. {NEJM} 2026;394:117-28, Results, page 120 (drug stopping, consent withdrawal, loss to follow-up). Peer-reviewed.",
    "src_clear_dropout.png": f"CLEAR Outcomes. {NEJM} 2023;388:1353-64, Results, page 1357 (drug stopping, completeness of follow-up). Peer-reviewed.",
    "src_broadway_dropout.png": f"BROADWAY. {NEJM} 2025;393:51-62, Results, page 54 (drug stopping and leaving the trial in year 1). Peer-reviewed.",
    "src_vesalius_ldl.png": f"VESALIUS-CV. {NEJM} 2026;394:117-28, Results (Lipid Data), page 120 (median baseline LDL-C). Peer-reviewed.",
    "src_fourier_tab2.png": f"Sabatine MS et al. Evolocumab and clinical outcomes in patients with cardiovascular disease (FOURIER). {NEJM} 2017;376:1713-22, Table 2, page 1718. Peer-reviewed.",
})
SHOT_OF.update({  # inputs the course uses beyond step 19's 32, and extra screenshots for step 19's inputs
    "d4_interim": SHOT_OF["d4_interim"] + ["src_invday_slide98_design.png"],
    "d4_final": SHOT_OF["d4_final"] + ["src_invday_slide98_design.png"],
    "lambda1_per_py": SHOT_OF["lambda1_per_py"] + ["src_invday_slide96_dropin.png"],
    "enrolment_months": ["src_invday_slide136_timeline.png"],
    "other_exit_per_py": ["src_invday_slide97_dropouts.png", "src_fourier_dropout.png", "src_vesalius_dropout.png", "src_clear_dropout.png", "src_broadway_dropout.png"],
    "prevail_baseline_company": ["src_invday_slide95_cvot_rates.png", "src_deck_prevail_baseline.png"],
    "k_addon_trials": ["src_ctt2010_interpretation.png", "src_improveit_ldl.png", "src_fourier_ldl.png", "src_odyssey_ldl.png", "src_odyssey_tab2.png", "src_clear_abstract.png", "src_vesalius_abstract.png", "src_vesalius_ldl.png"],
    "k_reveal_nonhdl": ["src_reveal_fig2.png"],
    "k_broadway_implied": ["src_broadway_mace.png"],
    "ldl_fall_pct_by_half_year_bw_fade": ["src_broadway_tab2.png", "src_broadway_topline_ldl_ontreatment.png", "src_broadway_topline_disposition.png"],
})
NO_SHOT = {k: v.replace("computed in step 10", "computed in the forecast's step 10; Session 5 derives it").replace("built and checked in step 02", "built and checked in Sessions 3 and 4") for k, v in NO_SHOT.items()}  # course wording
NO_SHOT.update({
    "enrolment_months": "the slide shows the years only; the exact months (March 2022 to April 2024) are from the company press release of 7 May 2026, not held as a document in this project",
    "other_exit_per_py": "the 2% a year is a model choice; the screenshots show the company's statement and what four trials saw",
})
EXTRA = [  # inputs and results the course uses that are not among step 19's 32 assumptions: (name, what, kind, source)
    ("prevail_baseline_company", "PREVAIL baseline: age, LDL-C, share with diabetes, share with an earlier MI", "company statement", "Investor Day 5 Aug 2026, slide 95; investor presentation 4 Nov 2026, slide 25"),
    ("k_addon_trials", "k of the five add-on trials, with 95% intervals", "computed from measured trial results", "trial papers (HR and LDL-C difference); forecast v03 and v08 step 07"),
    ("k_reveal_nonhdl", "k of REVEAL (anacetrapib), from its non-HDL-C difference", "computed from a measured trial result", "REVEAL, N Engl J Med 2017; forecast step 07"),
    ("k_broadway_implied", "k implied by BROADWAY's MACE result, with 95% interval", "computed from a measured (exploratory) result", "BROADWAY, N Engl J Med 2025; forecast step 07"),
    ("ldl_fall_pct_by_half_year_bw_fade", "LDL-C fall by half-year if it fades as in BROADWAY (alternative scenario)", "measured (BROADWAY)", "BROADWAY Table 2 and topline slides; forecast step 04"),
    ("k_pooled_three_ways", "k of the five add-on trials, pooled", "computed", "forecast step 16"),
    ("hr4_interim_at_k1", "True interim MACE-4 HR at k = 1", "computed", "forecast step 06 (from the inputs above)"),
    ("hr_needed", "Observed HR needed to cross each bar", "computed", "forecast step 10 (from the bars and event counts)"),
    ("half_year_period", "Period (year 1, year 2, year 3 on) of each half-year", "model structure", "forecast step 06"),
    ("mgdl_per_mmol", "mg/dL of LDL-C in one mmol/L", "unit conversion", "standard conversion factor for cholesterol"),
    ("p_stop_interim", "Forecast: chance of a stop at the interim", "computed (the forecast)", "forecast step 11"),
    ("p_win_by_full_analysis", "Forecast: chance of a MACE-4 win by the full analysis", "computed (the forecast)", "forecast step 11"),
    ("observed_hr4_if_stopped_pct", "Observed MACE-4 HR in worlds that stop (10th, 50th, 90th percentile)", "computed", "forecast step 11"),
    ("false_win_if_no_effect", "False stop and false win if the drug does nothing", "computed", "forecast step 16"),
    ("one_at_a_time_stop_pct", "Stop chance with one input changed at a time", "computed", "forecast step 14"),
    ("posterior_hr_at_bar_by_prior", "Posterior HR after a result at the bar, by prior", "computed", "forecast step 16"),
    ("p_benefit_at_bar_by_prior", "Chance of benefit after a result at the bar, by prior", "computed", "forecast step 16"),
    ("toy_seed", "Seed of the small teaching examples", "setting", "forecast step 00"),
]
COMPUTED_REASON = "a calculation or setting, not a source document"
reg = pd.read_csv(V / "outputs" / "table_assumption_register.csv")  # step 19's register
ledger = pd.read_csv(V / "outputs" / "inputs_ledger.csv")  # the forecast's values
value_of = dict(zip(ledger.name, ledger.value))  # name -> value as text


def short(text, n=120):  # a value as short text
    text = str(text)
    return text if len(text) <= n else text[:n - 4] + " ..."


rows = []
for r in reg.itertuples():  # step 19's 32 assumptions
    src = re.sub(r"\s*\[(Source|note|no screenshot)[^\]]*\]", "", str(r.source)).strip()  # drop step 19's own labels
    files = SHOT_OF.get(r.name, [])
    reason = NO_SHOT.get(r.name, "") if not files or r.name in ("enrolment_months", "other_exit_per_py") or r.name in NO_SHOT else ""
    rows.append({"input": r.name, "what": r.what, "value": short(value_of[r.name]), "kind": r.kind, "source": src, "screenshots": ";".join(files), "no_screenshot": reason})
for name, what, kind, src in EXTRA:  # the extra inputs
    files = SHOT_OF.get(name, [])
    rows.append({"input": name, "what": what, "value": short(value_of[name]), "kind": kind, "source": src, "screenshots": ";".join(files), "no_screenshot": "" if files else COMPUTED_REASON})
SOURCES = pd.DataFrame(rows)
for f in sorted({f for fs in SOURCES.screenshots for f in fs.split(";") if f}):  # copy every screenshot into the course
    dest = C / "data" / "sources" / f
    if not dest.exists():
        shutil.copy(V / "sources" / f, dest)
    assert f in SHOTS, f"no citation for {f}"
SOURCES.to_csv(C / "data" / "sources_v08.csv", index=False)
pd.DataFrame(sorted(SHOTS.items()), columns=["file", "citation"]).to_csv(C / "data" / "screenshot_citations.csv", index=False)
missing = [f for fs in SOURCES.screenshots for f in fs.split(";") if f and not (C / "data" / "sources" / f).exists()]
print(f"{len(SOURCES)} inputs; {(SOURCES.screenshots != '').sum()} with screenshots; {len(set(f for fs in SOURCES.screenshots for f in fs.split(';') if f))} screenshot files; missing files: {missing}")
