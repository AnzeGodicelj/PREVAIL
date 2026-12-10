# PREVAIL forecast

Independent forecast of the PREVAIL cardiovascular outcomes trial (NCT05202509; obicetrapib 10 mg against placebo):
the DSMB interim review expected in 1Q 2027 and the full analysis expected at the end of 2027.

## Versions

Each delivered change is a new version folder `vNN/` with its own README (what changed, with the numbers), the
notebooks (jupytext `.py` and executed `.ipynb`), the no-code reports (HTML and PDF) and the tested run kit (zip).

| Version | Frozen on | Stop at interim | MACE-4 win by full analysis | Folder |
|---|---|---|---|---|
| v01 | 8 Dec 2026 | 10.5% | 42.6% | [`v01/`](v01/) |
| v02 | 8 Dec 2026 | 11.9% | 39.3% | [`v02/`](v02/) |
| v03 | 8 Dec 2026 | 11.9% | 39.3% | [`v03/`](v03/) (same numbers; split into 16 step notebooks); now the measured alternative |
| v04 | 8 Dec 2026 | 68.9% | 87.2% | [`v04/`](v04/) (main forecast: case A of 3 Dec 2026, each number argued; no shared helpers) |
| v05 | 8 Dec 2026 | 68.9% | 87.2% | [`v05/`](v05/) (same numbers as v04; every chart revised, nine new charts of method and results) |
| v06 | 8 Dec 2026 | 68.9% | 87.2% | [`v06/`](v06/) (same numbers; rewritten for a beginner; new steps on Bayesian against standard statistics and on diabetes; figure and code reviews) |
| v07 | 8 Dec 2026 | 68.9% | 87.2% | [`v07/`](v07/) (same numbers; one base case with every other case as a rated alternative scenario; events for 80% power at the interim and the final; trial-population step; assumption register and report) |
| v08 | 8 Dec 2026 | 68.9% | 87.2% | [`v08/`](v08/) (same numbers; the assumptions document now shows each assumption's source, screenshot and citation) |

## Teaching course

[`course/`](course/) teaches the forecast from scratch in eight 2-hour sessions (notebooks with sliders, exercises that mark themselves, and handouts). Start with [`course/START_HERE.md`](course/START_HERE.md). The course reads its numbers from the v08 ledger and changes no forecast number.

Files at the top level (`PREVAIL_all_in_one.*`, `PREVAIL_simple.ipynb`, `build_data.py`, the CSV files and
`20261203_PREVAIL_notebook.zip`) are earlier work from before the current brief. They are kept for the record and are
not inputs to v01-v08.

`tools/` holds the build helpers used to produce each version: `run_notebook.py` (execute a notebook from a clean
kernel), `make_steps.py` (cut the v02 main report into the v03 steps), `make_preview.py` (copy the main report's code
into the standalone preview) `build_reports.py` (no-code HTML and PDF reports) and `check_steps.py` (checks that the steps of a version stay consistent). They are only needed to build the
reports; the v08 notebooks run on their own in any Jupyter editor.

Each version is one commit on `main`.

*Statistical forecast only. Not a prediction of committee or regulatory decisions. Not investment advice.*
