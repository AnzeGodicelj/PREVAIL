# How to run the PREVAIL forecast (version v05)

## What is in this kit

| File or folder | What it is |
|---|---|
| `step00_settings_and_map.ipynb` ... `step15_frozen_forecast.ipynb` | The forecast in 16 steps, already run, with all outputs |
| `step00_settings_and_map.py` ... | The same notebooks as plain Python ("percent" format: each `# %%` line starts a cell) |
| `prevail.mplstyle` | The chart style every step loads |
| `requirements.txt` | The Python packages the notebooks need |
| `fonts/` | Roboto Condensed and its licence; charts fall back to DejaVu Sans (ships with matplotlib) if it is missing |
| `sources/` | Cropped screenshots of the source pages that the steps show next to their numbers |
| `inputs/` | The measured alternative's results (copies of v03's ledger and tables) |
| `outputs/` | The ledger (`inputs_ledger.csv`) and every saved result; shipped full, so any step runs alone |
| `reports/*.html` | The no-code reports as web pages: one per step and all steps in one file. Open them in any browser |

## Steps (Mac or Windows)

1. Install Python 3.10 or later.
2. Unzip the kit into one folder. Keep the folder structure.
3. Open a terminal in that folder and install the packages: `pip install -r requirements.txt`
4. Open the folder in **Positron**, **VS Code** (with the Python and Jupyter extensions) or **Jupyter Lab**.
5. Open any step and choose **Restart kernel and Run All**. Each step takes a few seconds (steps 12 and 14 up to about 15).

Every step is a complete notebook. It reads earlier results from `outputs/inputs_ledger.csv`, so you can run one
step alone. To rebuild everything from scratch, delete `outputs/inputs_ledger.csv` and run the steps in order from 00
to 15.

## Changing an assumption

1. Open the step that argues the number (step 00's map lists them), change the value in its code, and run that step.
   Its new value goes to the ledger.
2. Run the later steps in order (at least 11, then 12-15) to see the effect.
3. Every number quoted in the text has a plain `assert`. If your change moves a quoted number, the run stops and
   names it. To explore freely, set `CHECK = False` at the top of the steps you run.

## Seeds

The model uses seed 20261208, the same as v01-v04, and draws its random streams in the same order, so case A and the
measured alternative share the same noise. Toy examples use seed 7. With the same settings, every run gives the same
numbers on any computer.
