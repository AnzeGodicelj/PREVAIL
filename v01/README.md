# PREVAIL forecast — version v01 (frozen 8 December 2026)

First version under the new brief: an independent analysis of the PREVAIL outcomes trial (NCT05202509; obicetrapib
10 mg against placebo, 9,541 patients) built only from primary sources. No PREVAIL outcome data were public on the
freeze date.

## What changed in version 01

Everything is new. No earlier model, memo or broker forecast is an input. Guggenheim material is not used or named.

**Did any forecast number change? Yes — all of them.** The work of 3 December 2026 gave two cases; v01 gives one
forecast.

| Quantity | 3 Dec 2026 (superseded) | v01 (8 Dec 2026) |
|---|---|---|
| Stop for efficacy at the interim | 67% / 18% (two cases) | **10.5%** (range 4% to 25% across single changes) |
| MACE-4 win by the full analysis | 87% / 52% (two cases) | **42.6%** (range 27% to 74%) |
| Final win if the trial continues | — | **35.8%** |
| MACE-4 crosses at the interim (alone) | — | 18.2% |
| MACE-3 crosses at the interim (alone) | — | 15.4% |
| True MACE-4 HR at the interim, drug works | — | median 0.913 (80% range 0.876–0.950) |
| Observed MACE-4 HR if the trial stops | — | median 0.828 (80% range 0.785–0.856) |
| MACE-4 events at the interim | about 1,200 (input) | median 1,210 (95% range 1,087–1,337), modelled |

Why the numbers are lower than on 3 December:

1. The benefit per mmol/L of LDL-C is **calibrated** on five add-on outcome trials (IMPROVE-IT, FOURIER, ODYSSEY
   OUTCOMES, CLEAR Outcomes, VESALIUS-CV): they delivered on average 64% (k = 0.64, spread 0.22) of the CTT
   statin-based benefit. The same method predicts REVEAL (anacetrapib) at HR 0.94 against 0.93 observed.
2. The lipid "worth" runs between the apoB reading (obicetrapib lowers apoB only 0.57 times as much as LDL-C, against
   0.80 for evolocumab) and LDL-C at face value.
3. The CTT lag (smaller benefit in year 1) applies to every event type.
4. The MACE-3 interim bar is O'Brien-Fleming-type (observed HR 0.845 or lower with about 690 events); the MACE-4 bar
   is p < 0.01 two-sided (observed HR 0.862 or lower with 1,200 events).
5. BROADWAY's own exploratory MACE result (HR 0.79, 0.54–1.15) re-weights the simulated worlds; it adds about 1 point.

Other findings in v01:

- **Baseline LDL-C against placebo event rates** in nine recent outcome trials (new table, main report Section 6 and
  `outputs/table_cvot_baseline_ldl_vs_placebo_rates.csv`): baseline LDL-C does not predict the control-arm event rate
  (correlation −0.26 across 8 trials with a 3-point rate); population risk does.
- The figure of "about 1,200 interim events" was the moderator's arithmetic at the 30 Nov 2026 conference;
  management said "We have not said the numbers". The model estimates 1,065–1,360 from public event rates.
- The model reaches the final event target around February 2028, about two months after the company's "end of 2027".
- The shortcut correlation of the two tests, √(D3/D4) = 0.77, is a little high: simulated patients give 0.71. Effect on
  the stop chance: −0.7 points (appendix A4).

## Files

| File | What it is |
|---|---|
| `PREVAIL_main.py`, `.ipynb` | Main report (14 sections, 14 figures, every quoted number asserted) |
| `PREVAIL_appendix.py`, `.ipynb` | Appendix A0–A10 (alternative boundaries, power map, patient-level checks, type I error, two-way sensitivity, DSMB discretion, final date) |
| `PREVAIL_preview.py`, `.ipynb` | Standalone preview, 17 pages; last section asserts it matches the main report |
| `reports/*_v01.html`, `reports/*_v01.pdf` | No-code reports (cover, contents, In brief boxes, numbered figures, source screenshots, sources) |
| `PREVAIL_v01_run_kit.zip` | Tested run kit: notebooks, .py files, requirements.txt, fonts/, sources/, HOW_TO_RUN.md |
| `outputs/` | Frozen forecast (`results_main.json`, `frozen_forecast_v01.csv`) and key tables |
| `figures_*/` | Every chart as PNG (300 dpi) and PDF |

## Tests run

- All three notebooks run from a clean kernel, in order, with every `check(...)` assert active (main ≈ 12 s,
  appendix ≈ 20 s, preview ≈ 10 s).
- The run kit was unzipped into an empty folder, installed into a fresh virtual environment from `requirements.txt`
  (plus ipykernel), and all three notebooks were run there.
- The preview's headline numbers equal the main report's saved numbers.
- The log-rank code reproduces the four-person hand example (E − O = 1, variance 0.5; with B censored at month 4,
  7/6 and 17/36).
- With no drug effect, the modelled design wins 2.53% of the time (target 2.5%; appendix A5).
- Every DOI was checked (in the PDF in hand, or on Crossref).

## Sources to supply for v02

1. CTT 2010 web appendix (year-by-year rate ratios per mmol/L) — now taken from the company's reproduction (Investor Day slide 91).
2. The Investor Day deck of 5 August 2026 as a PDF (only its text is in the project), for screenshots of slides 87, 88 and 91.
3. ILLUMINATE (NEJM 2007;357:2109-22) and dal-OUTCOMES (NEJM 2012;367:2089-99) PDFs.
4. The company's own transcripts of the May 2026 PREVAIL update call, the 4 Nov 2026 Q3 call and the June 2026 Goldman Sachs talk (double requirement, DSMB discretion, "continue only").
5. PDF prints of the ClinicalTrials.gov record (with its last-verified date) and the EU CTR / EudraCT 2021-005092-39 record.
6. Ference BA et al., JAMA 2017;318:947-56 (CETP variants, apoB and risk).
7. NewAmsterdam's Q3 2026 Form 10-Q.
8. Optional for the event table: SPIRE-1/2, STRENGTH, ORION-4 results when published.

*Statistical forecast only. Not a prediction of committee or regulatory decisions. Not investment advice.*
