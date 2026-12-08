# How to run the PREVAIL forecast (version v02)

## What is in this kit

| File or folder | What it is |
|---|---|
| `PREVAIL_main.py` / `.ipynb` | Main report: one argument, one main model for each question |
| `PREVAIL_appendix.py` / `.ipynb` | Appendix: alternatives, sensitivity analyses, method checks, earlier frozen versions |
| `PREVAIL_preview.py` / `.ipynb` | Short standalone preview (about 20 pages); its last section checks that it matches the main report |
| `PREVAIL_scenario_A.py` / `.ipynb` | Scenario report: the broker case of 3 December 2026, assumption by assumption (runs the main report silently first) |
| `requirements.txt` | The five Python packages the notebooks need |
| `fonts/` | Roboto Condensed (regular, bold, italic) and its licence; charts fall back to Arial if missing |
| `sources/` | Cropped screenshots of the source pages that the notebooks show next to their numbers |
| `HOW_TO_RUN.md` | This file |

The `.py` files are the notebooks in jupytext "percent" format: plain Python with `# %%` cell markers. The `.ipynb`
files are the same notebooks, already run, with all outputs.

## Steps (Mac or Windows)

1. Install Python 3.10 or later.
2. Unzip the kit into one folder. Keep the folder structure.
3. Open a terminal in that folder and install the packages:
   `pip install -r requirements.txt`
4. Open the folder in **Positron**, **VS Code** (with the Python and Jupyter extensions) or **Jupyter Lab**.
5. Run the notebooks **in this order**, each from top to bottom (Restart kernel and Run All):
   1. `PREVAIL_main.ipynb` (or `PREVAIL_main.py`): about 15 seconds. It writes `outputs/results_main.json`.
   2. `PREVAIL_appendix.ipynb`: about 25 seconds. It re-runs the main code silently, then the alternatives.
   3. `PREVAIL_preview.ipynb`: about 10 seconds. Its last section compares its numbers with `outputs/results_main.json`.
   4. `PREVAIL_scenario_A.ipynb` (optional): about 15 seconds. It re-runs the main code silently, then the broker scenario.

In Positron or VS Code you can open a `.py` file and run its cells one by one; each `# %%` line starts a cell.

## What the run writes

- `figures_main/`, `figures_appendix/`, `figures_preview/`: every chart as PNG (300 dpi) and PDF, named by figure number.
- `outputs/`: `results_main.json` (the frozen forecast), `frozen_forecast_v02.csv`, and CSV copies of the key tables
  (`table_cvot_baseline_ldl_vs_placebo_rates.csv`, `table_boundaries.csv`, `table_sensitivity_main.csv`).

## Changing an assumption

All settings are in Section 0 of the main report and in the typed tables of the section that uses them. Each has a
comment with its source. Change one value and re-run all three notebooks in order. Every number quoted in the text has
an assert (`check(...)`): if your change moves a quoted number, the run stops and names it. To explore freely, set
`CHECK_MODE = "record"` in Section 0; the run then prints the new values instead of stopping.

## Seeds

The model uses seed 20261208; the toy examples use their own seed (7), so changing a toy never moves the model.
With the same settings, every run gives the same numbers on any computer.
