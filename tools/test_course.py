"""Test the teaching course: run every session from a clean kernel, answer every "Your turn" exercise with the
worked answer and check that it is marked correct, and exercise every slider control at its ends.

Usage: python tools/test_course.py course [--no-widgets]
--no-widgets hides ipywidgets from every session, to test the plain-Python way of using the controls.
Also checks that every code line has a comment, that the excluded name appears nowhere, and that every PREVAIL input
a session reads from the ledger is in that session's list of sources (each with its screenshot or the reason for none).
"""
import io
import tokenize
import re
import sys
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

cdir = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "course").resolve()
NO_WIDGETS = "--no-widgets" in sys.argv


def uncommented(text):  # code lines (logical lines) without a comment, in a jupytext percent file
    code, md = [], False
    for line in text.split("\n")[14:]:
        if line.startswith("# %%"):
            md = "[markdown]" in line
            continue
        if not md:
            code.append(line)
    bad, has, first = [], False, None
    for tok in tokenize.generate_tokens(io.StringIO("\n".join(code) + "\n").readline):
        if tok.type == tokenize.COMMENT:
            has = True
        elif tok.type == tokenize.NEWLINE:
            if not has and first:
                bad.append(first)
            has, first = False, None
        elif tok.type not in (tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER) and first is None:
            first = tok.line.strip()[:70]
    return bad
SOLUTIONS = {  # session -> {exercise number: code that sets my_answer_N}
    "01": {1: "my_answer_1 = 100 * 1530 / 9541",
           2: "placebo_events = 0\nfor arm, event in zip(arms, events):\n    if arm == 'placebo' and event == 1:\n        placebo_events = placebo_events + 1\nmy_answer_2 = placebo_events",
           3: "def percent(part, whole):\n    return 100 * part / whole\nmy_answer_3 = percent(2, 4)",
           4: "my_answer_4 = float(np.std((np.random.default_rng(11).random((500, n_patients)) < 0.5).sum(axis=1)))"},
    "02": {1: 'my_answer_1 = show_risk_set(month=3, B_month=4)', 2: "my_answer_2 = 100 * (1 - np.exp(-0.036))", 3: "my_answer_3 = show_dilution(stop_per_year_pct=8) * 40"},
    "03": {1: "my_answer_1 = (2 / 3) * (1 - 2 / 3)", 2: "my_answer_2 = show_logrank(C_event=False, D_month=3, D_event=True)[0]", 3: "my_answer_3 = VALUE['z_final_bar'] * np.sqrt(1530 / 4)"},
    "04": {1: "my_answer_1 = float(np.exp(np.log(0.8) + 1.96 * 2 / np.sqrt(300)))", 2: "my_answer_2 = float(stats.norm.cdf(-np.log(0.85) * np.sqrt(1530) / 2 - BAR_F))"},
    "05": {1: "my_answer_1 = optimize.brentq(lambda c: false_win(c, interim_bar=2.326) - 0.025, 1.5, 3.0)", 2: "my_answer_2 = float(p_stop(0.85))"},
    "06": {1: "my_answer_1 = float(np.exp(interim_log_hr(no_benefit_half_years=0)[0]))", 2: "my_answer_2 = float(np.exp(interim_log_hr(fall_pct=34.7)[0]))"},
    "07": {1: "my_answer_1 = show_forecast(k_mean=0.8)[0]"},
    "08": {1: "my_answer_1 = float(np.exp(update(0.0, S0, np.log(0.78), SE)[0]))"},
}
WIDGET_TEST = '''
import ipywidgets as _w
from ipywidgets.widgets import widget as _widget_module
_found, _calls, _errors = 0, 0, []
for _obj in list(_widget_module._instances.values()):
    if isinstance(_obj, _w.interactive):
        _found += 1
        _base = dict(_obj.kwargs)
        for _ctrl in _obj.kwargs_widgets:
            for _end in ("min", "max", "flip"):
                _kw = dict(_base)
                if _end == "flip" and isinstance(_ctrl, _w.Checkbox):
                    _kw[_ctrl._kwarg] = not _ctrl.value
                elif _end in ("min", "max") and hasattr(_ctrl, _end):
                    _kw[_ctrl._kwarg] = getattr(_ctrl, _end)
                else:
                    continue
                try:
                    _obj.f(**_kw)
                    _calls += 1
                except Exception as _e:
                    _errors.append(f"{_obj.f.__name__}({_ctrl._kwarg}={_kw[_ctrl._kwarg]}): {type(_e).__name__}: {_e}")
plt.close("all")
print(f"WIDGETS found={_found} calls={_calls} errors={len(_errors)}")
for _e in _errors:
    print("WIDGET ERROR", _e)
'''
import pandas as _pd
SOURCE_INPUTS = set(_pd.read_csv(cdir / "data" / "sources_v08.csv").input)  # every PREVAIL input with a source entry
total_problems = 0
for path in sorted(cdir.glob("session[0-9][0-9]_*.py")):
    num = path.name[7:9]
    nb = jupytext.read(path)
    src = path.read_text()
    tests = []
    for n, code in SOLUTIONS.get(num, {}).items():
        line = re.search(rf'^check\("Your turn {n}".*$', src, re.M)
        if not line:
            line = re.search(rf'^\s*check\("Your turn {n}".*$', src, re.M)
        tests.append(code + "\n" + line.group(0).strip())
    for code in tests:
        nb.cells.append(nbformat.v4.new_code_cell(code))
    if NO_WIDGETS:  # hide ipywidgets: the first code cell then takes the plain-Python way
        nb.cells.insert(0, nbformat.v4.new_code_cell("import sys\nsys.modules['ipywidgets'] = None"))
    else:
        nb.cells.append(nbformat.v4.new_code_cell(WIDGET_TEST))
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(cdir)}})
    errors = []
    try:
        client.execute()
    except Exception as e:
        errors.append(f"execution stopped: {type(e).__name__}: {str(e)[-300:]}")
    verdicts, widget_line = [], ""
    for cell in nb.cells:
        for o in cell.get("outputs", []):
            if o.get("output_type") == "stream":
                for l in o.get("text", "").splitlines():
                    if l.startswith("Your turn"):
                        verdicts.append(l)
                    if "PREVAIL inputs listed" in l:
                        widget_line += "sources: " + l.split(";")[1].strip() + " | "
                    if l.startswith("WIDGET"):
                        widget_line += l + " | "
            if o.get("output_type") == "error":
                errors.append(f"{o.get('ename')}: {o.get('evalue')[:200]}")
    answered = [v for v in verdicts if "no answer yet" not in v]
    wrong = [v for v in answered if not v.endswith("correct.")]
    n_ex = len(SOLUTIONS.get(num, {}))
    used_list = re.search(r"SOURCES_USED = \[(.*?)\]  # end of the list", src, re.S)  # the session's list of PREVAIL inputs
    listed_inputs = set(re.findall(r'"([a-z0-9_]+)"', used_list.group(1))) if used_list else set()  # names in that list
    read_inputs = set(re.findall(r"(?:VALUE|ALT)\[[\"']([a-z0-9_]+)[\"']\]", src)) & SOURCE_INPUTS  # PREVAIL inputs the session reads
    unlisted = sorted(read_inputs - listed_inputs)  # read but without a source entry
    static = [f"no comment: {b}" for b in uncommented(src)] + [f"input without its source in the session's list: {n}" for n in unlisted] + ([] if used_list else ["no list of sources"]) + (["the excluded name appears"] if re.search("gugg" + "enheim", src, re.I) else [])
    errors += static
    problems = len(errors) + len(wrong) + (len(answered) != n_ex) + (0 if NO_WIDGETS else ("errors=0" not in widget_line))
    total_problems += problems
    print(f"session {num}: run {'ok' if not errors else 'FAILED'}; exercises answered {len(answered)}/{n_ex}, correct {len(answered) - len(wrong)}; {widget_line.strip(' |')}")
    for e in errors + wrong:
        print("   -", e)
print(f"TOTAL PROBLEMS{' (without sliders)' if NO_WIDGETS else ''}: {total_problems}")
sys.exit(1 if total_problems else 0)
