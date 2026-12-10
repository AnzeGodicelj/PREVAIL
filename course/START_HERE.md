# PREVAIL teaching course: from patient records to a forecast

**Eight 2-hour sessions (about 16 hours). Course version 1.1, 10 December 2026.** The numbers come from the PREVAIL
forecast of version v08 (frozen on 8 December 2026, before any PREVAIL outcome data were public).

The course assumes no statistics and almost no Python. You run each session in a notebook, cell by cell. Every
session has "predict first" questions, worked numbers by hand, code with a comment on every line, charts, sliders
you can move, "Your turn" exercises that mark themselves, and answers you can reveal.

## The sessions

| # | Session | File | You leave able to… |
|---|---|---|---|
| 1 | Python from zero, and PREVAIL as a table of patients | `session01_python_and_trial_data.ipynb` | run cells; use names, lists, loops, functions, arrays, random numbers, tables; see why randomization makes a fair test |
| 2 | Time, events, censoring and dropout | `session02_time_events_censoring.ipynb` | read a record in time; find the risk set; turn rates into chances; draw a Kaplan-Meier curve; tell the two kinds of dropout apart and compare PREVAIL with eight trials |
| 3 | The log-rank test by hand | `session03_logrank_by_hand.ipynb` | compute O, E, variance, score and Z for patients A-D; change a record and predict which row moves; build the null distribution and a p-value |
| 4 | Hazard ratio, precision and power | `session04_hazard_ratio_precision_power.ipynb` | estimate an HR (Cox and Peto); put a 95% interval on it; compute power and the events needed for 80% power |
| 5 | Two looks, two endpoints and the false-positive budget | `session05_two_looks_two_endpoints.ipynb` | derive the bars 2.576 and 1.971; explain the MACE-3 condition; compute the stop chance and the false-win chance |
| 6 | From LDL-C to a hazard ratio | `session06_ldl_to_hazard_ratio.ipynb` | go from 103 mg/dL × 36.5% to a true HR of 0.80; say what k is and why 0.59 vs 1.0 matters |
| 7 | Simulating the trial: from one world to 200,000 | `session07_simulating_the_trial.ipynb` | build one world by hand; reproduce the forecast (68.9% and 87.2%) exactly; tell power from the chance of success; move every key input |
| 8 | A Bayesian reading, and defending the forecast | `session08_bayesian_and_defending.ipynb` | combine a prior with data; read an interim result; stress-test the forecast; build and defend your own scenario |

Each session starts with a timetable (about 110 minutes of work and a 10-minute break). Take the sessions in order:
each one uses the ideas of the one before. The four patients A, B, C and D appear in Sessions 1 to 4 and are the
reference example for everything after.

## How to open the notebooks

**A. The offline kit for a Mac (nothing to install).** If you have `PREVAIL_course_offline_mac.zip`, follow
`START_HERE_OFFLINE.md` in that kit. It ships its own Python and JupyterLab and opens the course in your browser.

**B. With your own Python (3.10 or later).** Open a terminal in this folder and run

```
pip install -r requirements.txt
```

Then open a session file (`.ipynb`) in VS Code (with the Python and Jupyter extensions), Positron, or JupyterLab
(`pip install jupyterlab`, then `jupyter lab` in this folder).

**C. Just read.** `handouts/` has each session as an HTML page (answers folded) and all eight in one PDF (code and
answers shown). The sliders work only in the notebooks.

## How to work through a session

1. Run the cells from the top with **Shift + Enter**, one at a time, and read the output before moving on.
2. When a cell says **Predict first**, write your guess on paper before you run it.
3. In a **Your turn** cell, replace `None` with your answer, run that cell and the next one: it says "correct" or
   "not yet". Then open "Show the answer".
4. Move the **sliders** under a chart. If you see no sliders (some editors need the `ipywidgets` package), change the
   numbers in the plain-Python call just above them and run the cell again. Both ways run the same code.
5. If anything looks wrong, use **Restart and Run All**.

`CHECK = True` in each setup cell makes a session stop if a number quoted in its text ever differs from what the
code computes. You can leave it as it is.

To check all eight sessions at once, run `python run_all_sessions.py` (about 20 seconds). It writes what each
session prints to `run_log/`.

## Where the numbers come from

- Every forecast input is read from `data/inputs_ledger_v08.csv`, the forecast's own table of inputs. Nothing is
  typed twice.
- **Every session ends with "Sources of the PREVAIL numbers in this session":** each PREVAIL input the session uses,
  with its value, the kind of statement it is (measured, company statement, model judgment, calculation), its source,
  and the screenshot of that source. The most important ones are also shown where they are first used. Where no
  screenshot exists, the list says why: the number is a calculation, a setting or a model choice, or its source is a
  call transcript, meeting notes or a press release that is not held as a document (this applies to the 1,200 and
  1,530 event counts, the two interim bars, and the exact enrolment months). The source table is
  `data/sources_v08.csv`; the citation of each screenshot is in `data/screenshot_citations.csv`.
- Trial facts quoted in the sessions come from the trial papers; the screenshots are in `data/sources/` and are shown
  in the sessions with their full citations (journal, year, page).
- Some inputs are company statements or model judgments, not measurements. Session 8 and the forecast's assumptions
  report (version v08) sort them by kind. Two of them carry the answer: k = 1.0 and a 36.5% LDL-C fall held for the
  whole trial.

## Files

| File or folder | What it is |
|---|---|
| `session01_...` to `session08_...` (`.ipynb`, `.py`) | the eight sessions, as notebooks and as plain Python (the same content) |
| `handouts/` | each session as HTML, and all sessions in one PDF |
| `data/inputs_ledger_v08.csv` | the forecast's inputs and results (version v08) |
| `data/table_assumption_register_v08.csv` | the forecast's 32 assumptions with their sources (Session 8) |
| `data/sources/` | screenshots of the trial papers and company slides used in the sessions |
| `data/sources_v08.csv`, `data/screenshot_citations.csv` | every PREVAIL input with its source and screenshots; the citation of each screenshot |
| `prevail.mplstyle`, `fonts/` | the chart style and its font |
| `requirements.txt` | the Python packages the course needs |
| `run_all_sessions.py` | runs and checks all eight sessions |
