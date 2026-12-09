"""Run every step of the PREVAIL forecast in order, from an empty ledger, and check the result.

Use:  python run_all_steps.py        (or: bash run_all_steps.sh, which uses the Python shipped in this folder)

Each step is a plain Python file. This script runs steps 00 to 19 one after the other, each in its own fresh Python
process, writes what each step prints to run_log/stepNN.txt, and at the end compares the two headline numbers with
the frozen forecast. It needs no internet connection and installs nothing."""
import csv  # read the ledger
import json  # ledger values are stored as JSON text
import os  # environment variables for the child processes
import shutil  # copy and restore the ledger
import subprocess  # start one Python process per step
import sys  # the Python that runs this script also runs the steps
import time  # time each step
from pathlib import Path  # file paths

HERE = Path(__file__).resolve().parent  # the kit folder
STEPS = sorted(HERE.glob("step[0-9][0-9]_*.py"))  # step00 ... step19, in order
LEDGER = HERE / "outputs" / "inputs_ledger.csv"  # the table through which the steps pass numbers on
BACKUP = HERE / "outputs" / "inputs_ledger_shipped.csv"  # a copy of the ledger as shipped
LOGS = HERE / "run_log"  # one text file of output per step
EXPECTED = {"p_stop_interim": 0.688525, "p_win_by_full_analysis": 0.871555}  # the frozen forecast of 8 December 2026

LOGS.mkdir(exist_ok=True)  # make the log folder
if LEDGER.exists():  # keep the shipped ledger safe, then start from an empty one
    shutil.copy(LEDGER, BACKUP)  # backup
    LEDGER.unlink()  # empty start: step 00 creates a new ledger
env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore")  # draw charts to files only; hide the "cannot show" warning
print(f"Running {len(STEPS)} steps with {sys.executable}")  # which Python is used
failed = None  # name of the first step that fails, if any
for step in STEPS:  # one step at a time, in order
    start = time.time()  # start the clock
    result = subprocess.run([sys.executable, str(step)], cwd=HERE, env=env, capture_output=True, text=True)  # run the step in a fresh process
    (LOGS / f"{step.stem}.txt").write_text(result.stdout + ("\n--- errors ---\n" + result.stderr if result.returncode else ""))  # keep what it printed
    status = "ok" if result.returncode == 0 else "FAILED"  # did it finish?
    print(f"  {step.stem:<40} {status:>6}  {time.time() - start:5.1f} s")  # one line per step
    if result.returncode != 0:  # stop at the first failure
        failed = step.stem  # remember which step
        print(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "(no error text)")  # its last error line
        break  # later steps depend on this one
if failed:  # put the shipped ledger back so that single steps still run
    if BACKUP.exists():  # only if there was one
        shutil.copy(BACKUP, LEDGER)  # restore
    sys.exit(f"Stopped at {failed}. See run_log/{failed}.txt. The shipped ledger was restored.")  # report and stop
with open(LEDGER, newline="") as handle:  # read the new ledger
    values = {row["name"]: json.loads(row["value"]) for row in csv.DictReader(handle)}  # name -> value
print()  # blank line
all_match = True  # becomes False if a headline number differs
for name, expected in EXPECTED.items():  # the two headline numbers
    match = abs(values[name] - expected) < 1e-6  # equal to 6 decimals?
    all_match = all_match and match  # keep track
    print(f"  {name:<26} {values[name]:.6f}   frozen forecast {expected:.6f}   {'matches' if match else 'DIFFERS'}")  # show both
print()  # blank line
print("All steps ran. The forecast equals the frozen forecast." if all_match else "All steps ran, but a headline number differs from the frozen forecast.")  # the verdict
print("Charts are in figures_stepNN/, tables in outputs/, each step's printed output in run_log/.")  # where to look
