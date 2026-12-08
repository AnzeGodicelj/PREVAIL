# How to run the PREVAIL forecast (version v03)

## What is in this kit

| File or folder | What it is |
|---|---|
| `step00_settings.py` ... `step15_frozen_forecast.py` / `.ipynb` | The forecast in 16 steps. Each step solves one input of the simulation and saves it to `outputs/inputs_ledger.csv` |
| `PREVAIL_appendix.py` / `.ipynb` | Appendix: alternatives, sensitivity analyses, method checks, earlier frozen versions |
| `PREVAIL_preview.py` / `.ipynb` | Short standalone preview (about 20 pages); its last section checks that it matches the steps |
| `PREVAIL_scenario_A.py` / `.ipynb` | Scenario report: the broker case of 3 December 2026, assumption by assumption |
| `requirements.txt` | The five Python packages the notebooks need |
| `fonts/` | Roboto Condensed (regular, bold, italic) and its licence; charts fall back to Arial if missing |
| `sources/` | Cropped screenshots of the source pages that the notebooks show next to their numbers |
| `reports/*.html` | The no-code reports as web pages: one per step, all steps in one file (`PREVAIL_steps_00-15_v03.html`), the appendix, the preview and the scenario report. Open them in any browser |
| `HOW_TO_RUN.md` | This file |

The `.py` files are the notebooks in jupytext "percent" format: plain Python with `# %%` cell markers. The `.ipynb`
files are the same notebooks, already run, with all outputs.

## Steps (Mac or Windows)

1. Install Python 3.10 or later.
2. Unzip the kit into one folder. Keep the folder structure.
3. Open a terminal in that folder and install the packages:
   `pip install -r requirements.txt`
4. Open the folder in **Positron**, **VS Code** (with the Python and Jupyter extensions) or **Jupyter Lab**.
5. Open any step and run it from top to bottom (Restart kernel and Run All). Each step first runs the steps before it
   silently, so any one step works on its own; step 15 (about 15 seconds) runs them all and writes
   `outputs/results_main.json`.
6. Then, in any order: `PREVAIL_appendix.ipynb` (about 25 seconds), `PREVAIL_preview.ipynb` (about 10 seconds; its last
   section compares its numbers with `outputs/results_main.json`) and `PREVAIL_scenario_A.ipynb` (about 15 seconds).

In Positron or VS Code you can open a `.py` file and run its cells one by one; each `# %%` line starts a cell.

## What the run writes

- `figures_stepNN/`, `figures_appendix/`, `figures_preview/`, `figures_scenario/`: every chart as PNG (300 dpi) and PDF, named by figure number.
- `outputs/`: `inputs_ledger.csv` (every input of the simulation, with unit, status and source, one row each), `stepNN.json`,
  `results_main.json` (the frozen forecast), `frozen_forecast_v03.csv`, and CSV copies of the key tables
  (`table_cvot_baseline_ldl_vs_placebo_rates.csv`, `table_boundaries.csv`, `table_sensitivity_main.csv`).

## Changing an assumption

All settings are in step 00 and in the typed tables of the step that uses them. Each has a
comment with its source. Change one value and re-run that step and the later ones (step 15 re-runs everything). Every number quoted in the text has
an assert (`check(...)`): if your change moves a quoted number, the run stops and names it. To explore freely, set
`CHECK_MODE = "record"` in Section 0; the run then prints the new values instead of stopping.

## Seeds

The model uses seed 20261208; the toy examples use their own seed (7), so changing a toy never moves the model.
With the same settings, every run gives the same numbers on any computer.
