# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PREVAIL step 00: Settings and tools
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** Which settings, seeds and tools every later step uses.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.
#
# **How the steps fit together.** Each later step solves one input of the simulation and saves it to `outputs/inputs_ledger.csv`. Run the steps in order, or run any one step alone: it runs the steps before it first.
#
# | Step | v02 main-report sections | Input it gives the simulation |
# |---|---|---|
# | 00 | 0 | settings, seeds, tools |
# | 01 | 1, 2 | event counts and timing |
# | 02 | 3 | noise of the test statistic |
# | 03 | 4 | events added by the 2026 endpoint change |
# | 04 | 5.1 (first part) | LDL-C path |
# | 05 | 5.1 (second part) | lipid worth |
# | 06 | 5.2 | CTT benefit per mmol/L by year |
# | 07 | 5.3, 5.4 | delivery factor k, CETP checks |
# | 08 | 5.5 | BROADWAY MACE weight |
# | 09 | 5.6, 5.7 | MACE-3 against MACE-4 |
# | 10 | 6 | event rates, MACE-3 share |
# | 11 | 7, 8 | boundaries, double requirement |
# | 12 | 9 | the forecast |
# | 13 | 10 | interim noise, continue, futility |
# | 14 | 11 | sensitivity |
# | 15 | 12, 13 | frozen forecast, scoring, sources |

# %% [markdown]
# ## Step 00. Settings and tools

# %% [markdown]
# ## Section 0. Settings and tools
#
# **The question.** Which settings control every number in this report?
#
# **Why it matters.** A reader must be able to change one assumption and re-run the report. All settings are here,
# each with its source. The code below also defines the small tools that draw charts and show source screenshots.
#
# **What we do.** We set the random seeds, the number of simulated worlds and the colours. We load the font.
# We define three tools: `show_plot` saves and shows a chart and prints its caption; `show_source` shows a
# screenshot of a source page; `check` stops the run if a number quoted in the text moves.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # read small text tables typed into this notebook
import json  # save results for the appendix and the preview
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # Normal and Poisson distributions
from scipy.optimize import brentq  # find the value where a function crosses zero
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the font that ships with the report
from IPython.display import display, Markdown, Image  # show tables, captions and screenshots

VERSION = "v03"  # version of this delivery
AS_OF = "2026-12-08"  # freeze date; no PREVAIL outcome data are public on this date
SEED = 20261208  # seed for the model's random numbers (modelling choice)
TOY_SEED = 7  # separate seed for toy examples, so toys never move the model's numbers (modelling choice)
N_WORLDS = 200_000  # number of simulated possible worlds; Monte Carlo error on a probability is below 0.25 points
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values

PLUM = "#442142"  # Velvet Plum: placebo, in every chart
TEAL = "#3F8373"  # Verdigris Teal: obicetrapib, in every chart
GOLD = "#B4A87D"  # Stone Gold: both arms pooled, MACE-4, or a third series
TEXT = "#000000"  # text colour
NOTE = "#585858"  # notes colour
BACK = "#8F8F8F"  # background data colour
GRID = "#DDDEDF"  # gridline colour

FIG_DIR = Path("figures_step00")  # folder for this notebook's charts
OUT_DIR = Path("outputs")  # folder for saved results
SRC_DIR = Path("sources")  # folder with the source screenshots
FIG_DIR.mkdir(exist_ok=True)  # make the chart folder if it is missing
OUT_DIR.mkdir(exist_ok=True)  # make the results folder if it is missing

import logging  # control warning messages
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # hide font-fallback notes
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it with matplotlib
installed = {f.name for f in font_manager.fontManager.ttflist}  # font families on this computer
FONTS = [f for f in ["Roboto Condensed", "Arial", "DejaVu Sans"] if f in installed]  # Roboto Condensed, then Arial as the fallback
plt.rcParams.update({  # one style for all charts
    "font.family": FONTS,  # Roboto Condensed first
    "font.size": 9,  # base text size in points
    "figure.figsize": (6.5, 3.7),  # chart size in inches, as the brief asks
    "figure.dpi": 110,  # screen resolution for the notebook view
    "axes.edgecolor": TEXT,  # axis line colour
    "axes.labelcolor": TEXT,  # axis label colour
    "axes.spines.top": False,  # no top frame
    "axes.spines.right": False,  # no right frame
    "axes.grid": True,  # light gridlines
    "grid.color": GRID,  # gridline colour
    "grid.linewidth": 0.6,  # thin gridlines
    "xtick.color": TEXT,  # tick label colour
    "ytick.color": TEXT,  # tick label colour
    "legend.frameon": False,  # no box around legends
})

FIG_NO = 0  # running figure number
pd.set_option("display.max_colwidth", None)  # show full text in table cells
pd.set_option("display.width", 200)  # wide plain-text tables


def show_plot(name, legend, source):
    """Save the current chart as PNG (300 dpi) and PDF, show it, and print its numbered caption and source."""
    global FIG_NO  # the figure counter lives outside this function
    FIG_NO += 1  # next figure number
    fig = plt.gcf()  # the chart that the cell just drew
    stem = FIG_DIR / f"fig{FIG_NO:02d}_{name}"  # file name without extension, named by figure number
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")  # PNG at 300 dpi
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")  # PDF copy
    plt.show()  # show the chart in the notebook
    plt.close(fig)  # free the memory
    display(Markdown(f"**Figure {FIG_NO}.** {legend}\n\nSource: {source}"))  # caption as copyable text


def show_source(file, caption):
    """Show a cropped screenshot of a source page with a caption that names the document and page."""
    from PIL import Image as PILImage  # read the screenshot size
    px = PILImage.open(SRC_DIR / file).width  # width in pixels (crops are rendered at 216 or 144 pixels per inch)
    display(Image(filename=str(SRC_DIR / file), width=min(620, int(px * 0.45))))  # about the printed size, at most the page width
    display(Markdown(f"*Source.* {caption}"))  # the caption under it


def check(name, value, quoted, tol):
    """Stop the run if `value` differs from the number quoted in the text by more than `tol`."""
    if CHECK_MODE == "record":  # recording mode: only print
        print(f"CHECK {name}: computed {value:.4f}, quoted {quoted}")  # show both numbers
        return  # do not stop
    assert abs(value - quoted) <= tol, f"{name}: computed {value:.4f} but the text quotes {quoted}"  # stop if moved


toy_rng = np.random.default_rng(TOY_SEED)  # random stream for toy examples only
print(f"Version {VERSION}, frozen {AS_OF}, {N_WORLDS:,} worlds, seed {SEED}")  # confirm the settings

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


# %% [markdown]
# **What Step 00 showed.** Every later step uses these settings and tools. The seeds fix every number, so each run gives the same results on any computer.
