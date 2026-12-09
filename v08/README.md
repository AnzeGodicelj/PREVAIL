# PREVAIL forecast — version v08 (9 December 2026; forecast frozen on 8 December 2026)

v08 adds sources and screenshots to the assumptions document (step 19 and `reports/PREVAIL_assumptions_v08.pdf`).
**No forecast number changed**: the 99 ledger rows equal v07's apart from the version tag, and the frozen forecast
equals v07's in every cell. Everything else is as in v07 (see `v07/README.md` for the base case and its alternative
scenarios, the 80% power table, the trial-population step and the assumption register).

## The forecast (unchanged)

| Quantity | Base case | Measured-inputs scenario (v03) |
|---|---|---|
| Stop for efficacy at the interim | 68.9% | 11.9% |
| MACE-4 win by the full analysis | 87.2% | 39.3% |
| Final win if the trial continues | 58.8% | 31.1% |

All values are modelled (200,000 worlds, seed 20261208).

## What changed

**The assumptions document now shows its sources.**

- Each of the 32 assumptions names its source and, in square brackets, the label of its screenshot ("Source 5.1").
- After each family's table, the screenshots follow, each under its full citation (authors, journal, year, table or
  figure, page; or company document, date and slide).
- 36 screenshots are shown, of 31 different pages or slides: 22 from peer-reviewed papers, 14 from company
  documents. 19 of the 32 assumptions have at least one.
- The other 13 say why they have none: the value is computed, a setting or a model choice, or the source is a call
  transcript, meeting notes or a press release that is not held as a document in the project. The interim bars and
  the event counts are in that last group. Broker notes are cited by date and never shown.
- A screenshot marked "evidence for the alternative value" shows the measured number that the base case does not use
  (for example BROADWAY's LDL-C at day 365, or the add-on trials behind k = 0.59).
- New Section 11 lists all sources shown, what each is used for, and the sources that cannot be shown.
- The length of the assumptions report went from 12 to 29 pages.

## Tests run

- All 20 steps run twice from an empty ledger; the ledger (99 rows) is identical after the second pass and equals
  v07's apart from the version tag; frozen forecast identical.
- `tools/check_steps.py v08`: 20 steps, 0 problems. Step 19 checks that every screenshot file exists and is used, and
  that every assumption has a screenshot or a stated reason.
- Visual check of the assumptions report's pages.
- Run kit in a clean folder with a fresh Python environment: `python run_all_steps.py` passes.
- The excluded name does not occur in any v08 file.

## Open points

As in v07. In addition: the call transcript of 30 November 2026, the meeting notes of 2 December 2026 and the press
release of 7 May 2026 are not held as documents in the project, so the event counts, the two interim bars and the
enrolment dates have no screenshot. Attaching them would close that gap.

## Files

- `step00_...` to `step19_...` (`.py`, `.ipynb`): the 20 steps. `HOW_TO_RUN.md`: how to run them.
- `reports/PREVAIL_assumptions_v08.pdf` and `.html`: the assumptions report with sources and screenshots.
- `reports/PREVAIL_steps_00-19_v08.pdf` and `.html`: all steps, code hidden.
- `outputs/`, `sources/` (55 screenshots), `PREVAIL_v08_run_kit.zip`.
