# PREVAIL forecast — version v02 (frozen 8 December 2026)

Second version under the current brief. It replaces v01 of the same day. No PREVAIL outcome data were public on the
freeze date. v01 stays on record in `../v01/` and in appendix Section A1.

## Did any forecast number change? Yes.

| Quantity | v01 | v02 | Change |
|---|---|---|---|
| Stop for efficacy at the interim | 10.5% | **11.9%** | +1.4 points |
| MACE-4 win by the full analysis | 42.6% | **39.3%** | −3.3 points |
| Final win if the trial continues | 35.8% | **31.1%** | −4.7 points |
| MACE-4 crosses at the interim (alone) | 18.2% | 16.0% | −2.2 points |
| MACE-3 crosses at the interim (alone) | 15.4% | 21.7% | +6.3 points |
| True MACE-4 HR at the interim, drug works | median 0.913 (80% range 0.876–0.950) | median 0.920 (0.879–0.955) | weaker by 0.007 |
| True MACE-3 HR at the interim, drug works | — | median 0.904 (0.851–0.947) | now from six trials |
| Observed MACE-4 HR if the trial stops | median 0.828 (0.785–0.856) | median 0.833 (0.790–0.857) | |
| Observed MACE-4 HR at the final if it continues | — | median 0.930 (0.870–1.006) | |
| MACE-4 events at the interim | median 1,210 (1,087–1,337) | unchanged | |

All values are modelled, from 200,000 simulated worlds with seed 20261208 (Monte Carlo error about ±0.2 points).

## What changed in version 02, and how much each change moved the forecast

The main report (Section 12) runs v01's settings in the v02 code, reproduces v01 exactly, then adds the changes one
at a time with the same random draws:

| Step | Stop at interim | MACE-3 crosses | Win by full analysis | Win if continued |
|---|---|---|---|---|
| v01 | 10.5% | 15.4% | 42.6% | 35.8% |
| + MACE-3 from six outcome trials (Section 5.6) | 13.6% | 24.1% | 42.6% | 33.6% |
| + CTT values for each follow-up year, k recalibrated (5.2, 5.3) | 14.8% | 25.7% | 45.2% | 35.7% |
| + lipid worth centred on apoB (5.1) = **v02** | **11.9%** | 21.7% | **39.3%** | 31.1% |

1. **MACE-3 against MACE-4.** In FOURIER, VESALIUS-CV, CLEAR Outcomes, IMPROVE-IT, REVEAL and ACCELERATE the 3-point
   HR was 0 to 0.06 below the wider composite's. MACE-3's log HR is now r × MACE-4's, with r = 1.23 ± 0.16. v01 built
   MACE-3 from CTT event types, which made it slightly weaker than MACE-4, against this evidence.
2. **CTT values for each follow-up year** now come from the CTT 2010 web appendix (Webfigure 1, page 4): 0.88 per
   mmol/L in year 0–1, then 0.72 to 0.77 in each later year for major vascular events, with separate values for
   coronary events, revascularization and stroke. v01 took years 0–1 and 1–2 from the company's reproduction (Investor
   Day slide 91) and used the year 1–2 value for all later years. The delivery factor k is recalibrated on the same
   table: **0.59** (spread 0.20) instead of 0.64 (0.22). Because k and the forecast use the same table, most of the
   change cancels.
3. **Lipid worth centred on apoB.** Ference et al. (JAMA 2017, Figure 4) found that genetic variants with discordant
   LDL-C and apoB effects cut coronary risk per 10 mg/dL of apoB as much as ordinary LDL-C variants (ratio 1.09, SE
   0.21), but per 10 mg/dL of LDL-C only half as much (0.47). The worth is now 0.71 × that ratio: **0.78 ± 0.15**, cut
   at 1.0, instead of evenly 0.71 to 1.00 (mean 0.86).
4. **The company's "35–40% LDL-C lowering"** (investor presentation 4 Nov 2026, slide 3) is an upper scenario in
   Section 11: 25.2% stop, 58.5% win.
5. **The two cases of 3 December 2026** are named scenarios in appendix A10. Run through this model they give
   68.9% / 87.2% (case A) and 19.0% / 53.3% (case B), within about 2 points of what was published then. Most of the gap
   to v02 comes from two assumptions in case A: the full statin-based benefit per mmol/L (about +38 points on the stop
   chance) and 36.5% LDL-C lowering held for the whole trial (about +16 points).

## New conditional result: a futility rule (not part of the main forecast)

PREVAIL's DSMB has pre-specified futility criteria as well as efficacy criteria (Q3 2026 10-Q, page 17); the rule is
not public, so the main forecast leaves it out. With the rule of another CETP-inhibitor trial, dal-OUTCOMES (stop if
the conditional power under the target effect falls below 20%; its supplementary appendix, page 3), applied to MACE-4
with PREVAIL's 15% target (main report, Section 10):

| Interim outcome | Chance |
|---|---|
| Stop for efficacy | 11.9% |
| Stop for futility | 37.7% (84.2% of no-benefit worlds; 33.8% of worlds where the drug works) |
| Continue | 50.4% |
| MACE-4 win by the full analysis | 38.8% (39.3% without the rule) |
| Final win after a continue | 53.5% (31.1% without the rule) |

Across four common rules (target HR 0.85 or 0.80; limit 10% or 20%; appendix A7b), the futility-stop chance runs from
22.9% to 37.7%, the win chance stays at 38.8–39.2%, and the final-win chance after a continue runs from 42.0% to 53.5%.
If such a rule exists, a futility stop is more likely than an efficacy stop, and a "continue" is good news.

New context, with no effect on the numbers:

- **The other two CETP-inhibitor outcome trials** (main report, Section 5.4). The lipid calculation predicts HR 1.00
  for dal-OUTCOMES (no LDL-C change); it observed 1.04 (0.93–1.16). It predicts 0.94 for ILLUMINATE (22.4 mg/dL lower
  LDL-C over a median 1.5 years); it observed 1.25 (1.09–1.44), a hazard 1.33 times the lipid prediction, with higher
  blood pressure and aldosterone on torcetrapib — an off-target harm the lipid model cannot see.

- **The company's own lipid math** (fireside chat after the AHA 2026 meeting) predicts an 18–22% risk reduction. With
  the company's implicit choices (k = 1, LDL-C at face value, no year-1 lag) this model gives a median true MACE-4 HR of
  0.801 and a 79.2% stop chance (main report, Section 12). The main forecast measures those three inputs instead.
- **Design facts now come from primary transcripts and the 10-Q** instead of secondary event summaries: MACE-3 must
  also be significant at the interim, with a lower bar than MACE-4's (9 Jun 2026); the DSMB works from p-value rules for
  efficacy or futility and may decline to stop (7 May 2026; 10-Q page 17); after a "continue" nothing else is disclosed
  (7 May 2026). The extension to end 2027 aims at power for a 15% reduction (Investor Day slide 88; 7 May and 9 Jun 2026).
- The company says the change to all coronary revascularizations added "about 20%" more events (9 Jun 2026); the
  model's FOURIER-based estimate is 22–38%.
- BROADWAY's landmark split (Investor Day slide 89): HR 0.98 in months 0–6 and 0.66 in months 6–12 — the pattern the CTT
  lag predicts; too wide to use as an input.
- The company argues that non-HDL-C predicts a CETP inhibitor's benefit best. In BROADWAY, non-HDL-C fell 1.15–1.22
  times as many mg/dL as LDL-C; that reading would sit near or above "LDL-C at face value" (Section 11: 21.3% stop).
- One conflict is recorded: the Q3 2026 10-Q still lists cardiovascular death and total stroke in the MACE endpoint; the
  Investor Day (slide 87) describes the 2026 change to CHD death and ischaemic stroke. The report follows the Investor Day.

## Addendum: scenario report on the 3 December broker case (forecast unchanged)

`PREVAIL_scenario_A.py` / `.ipynb` and `reports/PREVAIL_scenario_A_v02.pdf` (12 pages) take case A of 3 December 2026
(36.5% LDL-C lowering held for the whole trial, from a broker note of 18 May 2026; the full statin-trial benefit per
mmol/L) and list all 17 of its numbers with their source, status, the case for each and the counter-evidence.
Run in this model it gives a 68.9% stop chance and 87.2% win chance, with a median true MACE-4 HR of 0.800 at the
interim, the same as the company's own 18-22% lipid math. Replacing one assumption at a time with the v02 value:

| Change from case A | Stop at interim | Win by the end |
|---|---|---|
| Case A | 68.9% | 87.2% |
| Benefit per mmol/L as add-on drugs delivered (k 0.59) | 30.7% | 66.8% |
| LDL-C fades as in BROADWAY | 38.7% | 75.5% |
| Lipid worth centred on apoB | 48.5% | 79.1% |
| Effect built as in v02 (CTT by year, benefit from day 0) | 73.9% | 87.7% |
| MACE-3 from the six-trial ratio | 67.4% | 87.2% |
| Event counts from the v02 accrual model | 70.0% | 87.2% |
| Bars and correlation as in v02 | 69.3% | 87.2% |
| LDL-C fade and k 0.59 together | 12.3% | 43.2% |

Two numbers carry the whole gap to the main forecast: how long LDL-C lowering holds, and how much benefit each mmol/L
buys.

## Files

| File | What it is |
|---|---|
| `PREVAIL_main.py`, `.ipynb` | Main report (Sections 0–13, 14 figures, every quoted number asserted) |
| `PREVAIL_appendix.py`, `.ipynb` | Appendix A1–A11 (frozen record, boundaries, power map, patient-level checks, type I error, k × worth, DSMB discretion, final date, formulas, 3 Dec bridge, sources) |
| `PREVAIL_preview.py`, `.ipynb` | Standalone preview, 20 pages; its last section asserts it matches the main report |
| `PREVAIL_scenario_A.py`, `.ipynb` | Scenario report on the 3 Dec broker case, 12 pages (addendum) |
| `reports/*_v02.html`, `reports/*_v02.pdf` | No-code reports (main 47 pages, appendix 15, preview 20) |
| `PREVAIL_v02_run_kit.zip` | Tested run kit: notebooks, .py files, requirements.txt, fonts/, sources/, HOW_TO_RUN.md |
| `outputs/` | Frozen forecast (`results_main.json`, `frozen_forecast_v02.csv`), bridge results, key tables |
| `figures_*/` | Every chart as PNG (300 dpi) and PDF |
| `sources/` | 34 source screenshots (11 new in v02: CTT web appendix, Ference Figure 4, Investor Day slides 87, 88, 89, 95, ILLUMINATE abstract and Table 3, dal-OUTCOMES abstract and DSMB charter) |

## Tests run

- All three notebooks run from a clean kernel, in order, with every `check(...)` assert active.
- v01's published numbers (10.5%, 15.4%, 42.6%, 35.8%) are reproduced exactly by running v01's settings in the v02
  code (main report, Section 12).
- The bridge to the 3 December cases starts exactly at the v02 forecast (appendix A10).
- The preview's headline numbers equal the main report's saved numbers (preview Section P8).
- The run kit was unzipped into an empty folder, installed into a fresh virtual environment from `requirements.txt`
  (plus ipykernel and nbclient to run the notebooks), and all three notebooks ran there.
- With no drug effect, the modelled design wins 2.53% of the time (target 2.5%; appendix A5).
- The excluded name appears nowhere in v02.

## Sources still to supply

1. PDF prints of the ClinicalTrials.gov record (with its last-verified date) and the EU CTR / EudraCT 2021-005092-39 record.
2. Optional for the event table: SPIRE-1/2, STRENGTH, ORION-4 results when published.
3. If it is ever disclosed: PREVAIL's statistical analysis plan or DSMB charter (the efficacy bar sidedness, the
   MACE-3 bar and the futility rule are the three design unknowns that matter most).

v01's list asked for a transcript of a "4 Nov 2026 Q3 call". There was no Q3 2026 call: the Q3 update was the press
release of 4 November 2026 and the 10-Q, both now used.

*Statistical forecast only. Not a prediction of committee or regulatory decisions. Not investment advice.*
