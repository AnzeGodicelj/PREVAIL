"""Run all eight sessions of the PREVAIL teaching course and check that each one works.

Use:  python run_all_sessions.py

Each session is also a plain Python file. This script runs sessions 1 to 8 one after the other, each in its own
fresh Python process (charts are drawn to memory only, sliders are skipped), writes what each session prints to
run_log/sessionNN.txt, and reports whether it finished. Every session checks its own quoted numbers as it runs, so
"ok" also means that the numbers in the text are the numbers the code computes. It needs no internet connection."""
import os  # environment variables for the child processes
import subprocess  # start one Python process per session
import sys  # the Python that runs this script also runs the sessions
import time  # time each session
from pathlib import Path  # file paths

HERE = Path(__file__).resolve().parent  # the course folder
SESSIONS = sorted(HERE.glob("session[0-9][0-9]_*.py"))  # session01 ... session08, in order
LOGS = HERE / "run_log"  # one text file of output per session
LOGS.mkdir(exist_ok=True)  # make the log folder
env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore")  # draw charts to memory only
print(f"Running {len(SESSIONS)} sessions with {sys.executable}")  # which Python is used
failed = []  # sessions that did not finish
for path in SESSIONS:  # one session at a time
    start = time.time()  # start the clock
    result = subprocess.run([sys.executable, path.name], cwd=HERE, env=env, capture_output=True, text=True)  # run it in its own process
    (LOGS / f"{path.stem[:9]}.txt").write_text(result.stdout + result.stderr, encoding="utf-8")  # keep what it printed
    status = "ok" if result.returncode == 0 else "FAILED (see run_log)"  # finished or not
    print(f"  {path.stem:<45} {status:<22} {time.time() - start:5.1f} s")  # one line per session
    if result.returncode != 0:  # it failed
        failed.append(path.stem)  # remember it
print()  # blank line
print("All sessions ran, and every number they quote was checked." if not failed else f"Failed: {', '.join(failed)}. The end of each log file in run_log/ shows the error.")  # the verdict
sys.exit(1 if failed else 0)  # a non-zero exit code if anything failed
