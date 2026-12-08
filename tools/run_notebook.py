"""Convert a jupytext .py notebook to .ipynb and execute it from a clean kernel in its own folder.

Usage: python tools/run_notebook.py v01/PREVAIL_main.py [--record]
--record runs a temporary copy with CHECK_MODE = "record" (prints computed values instead of asserting).
"""
import sys
import time
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

src = Path(sys.argv[1]).resolve()  # the .py notebook
record = "--record" in sys.argv  # recording mode
nb = jupytext.read(src)  # parse the percent-format file
if record:  # switch the check mode in the settings cell only
    for cell in nb.cells:
        if cell.cell_type == "code" and 'CHECK_MODE = "assert"' in cell.source:
            cell.source = cell.source.replace('CHECK_MODE = "assert"', 'CHECK_MODE = "record"')
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
t0 = time.time()
client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(src.parent)}})
try:
    client.execute()
finally:
    out = src.with_suffix(".ipynb") if not record else src.with_name(src.stem + "_record.ipynb")
    nbformat.write(nb, out)
    print(f"wrote {out} in {time.time() - t0:.0f} s")
    for cell in nb.cells:  # print CHECK lines and errors
        for o in cell.get("outputs", []):
            text = o.get("text", "") if o.get("output_type") == "stream" else ""
            for line in text.splitlines():
                if line.startswith("CHECK"):
                    print(line)
            if o.get("output_type") == "error":
                print("ERROR:", o.get("ename"), o.get("evalue"))
