"""Check that the step notebooks of one version are consistent with each other.

Usage: python tools/check_steps.py v06
The steps share no code by design (user decision of 8 December 2026), so the lines they repeat can drift apart.
This test fails if they do. It checks: (1) the colour line and the chart style line are identical in every step;
(2) every step sets THIS_STEP to its own number and CHECK to True; (3) every code line has a comment;
(4) the excluded name appears nowhere; (5) every figure file a step saves is numbered in order."""
import io
import re
import sys
import tokenize
from pathlib import Path

vdir = Path(sys.argv[1] if len(sys.argv) > 1 else "v06")
steps = sorted(vdir.glob("step[0-9][0-9]_*.py"))
problems = []
colour_lines, style_lines = set(), set()
for path in steps:
    text = path.read_text()
    number = path.name[4:6]
    code_lines = []
    in_markdown = False
    for line in text.split("\n")[14:]:
        if line.startswith("# %%"):
            in_markdown = "[markdown]" in line
            continue
        if not in_markdown:
            code_lines.append(line)
    colour = [l for l in code_lines if l.startswith("PLUM, TEAL, GOLD")]
    style = [l for l in code_lines if l.startswith("plt.style.use")]
    if len(colour) != 1 or len(style) != 1:
        problems.append(f"{path.name}: expected one colour line and one style line")
    colour_lines.update(l.split("#")[0].strip() + "#" + "#".join(l.split("#")[1:7]) for l in colour)
    style_lines.update(l.split("  #")[0] for l in style)
    if f'THIS_STEP = "{number}"' not in text:
        problems.append(f"{path.name}: THIS_STEP is not {number}")
    if not any(l.startswith("CHECK = True") for l in code_lines):
        problems.append(f"{path.name}: CHECK is not True")
    code_text = "\n".join(code_lines) + "\n"
    has_comment, first_line, first_text = False, None, ""
    for tok in tokenize.generate_tokens(io.StringIO(code_text).readline):  # walk the code one logical line at a time
        if tok.type == tokenize.COMMENT:
            has_comment = True
        elif tok.type == tokenize.NEWLINE:  # end of a logical line (a statement, however many physical lines)
            if not has_comment and first_line is not None:
                problems.append(f"{path.name}: code line without a comment: {first_text[:70]}")
            has_comment, first_line, first_text = False, None, ""
        elif tok.type not in (tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER) and first_line is None:
            first_line, first_text = tok.start[0], tok.line.strip()
    if re.search("gugg" + "enheim", text, re.I):
        problems.append(f"{path.name}: the excluded name appears")
    figures = re.findall(r'fig(\d\d)_[a-z0-9_]+\.png', text)
    wanted = [f"{i:02d}" for i in range(1, len(dict.fromkeys(figures)) + 1)]
    if list(dict.fromkeys(figures)) != wanted:
        problems.append(f"{path.name}: figure numbers {list(dict.fromkeys(figures))} are not {wanted}")
if len(colour_lines) != 1:
    problems.append(f"the colour line differs between steps: {len(colour_lines)} versions")
if len(style_lines) != 1:
    problems.append(f"the style line differs between steps: {len(style_lines)} versions")
print(f"{vdir.name}: {len(steps)} steps checked; {len(problems)} problems")
for line in problems:
    print("  -", line)
sys.exit(1 if problems else 0)
