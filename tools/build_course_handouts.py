"""Build the course handouts: one HTML file per session (code shown, answers folded) and one PDF of all eight
sessions (code shown, answers open), from the executed session notebooks.

Usage: python tools/build_course_handouts.py course
"""
import base64
import re
import sys
from pathlib import Path

import nbformat
import pypdfium2 as pdfium
from nbconvert import HTMLExporter
from playwright.sync_api import sync_playwright

CDIR = Path(sys.argv[1] if len(sys.argv) > 1 else "course").resolve()
OUT = CDIR / "handouts"
OUT.mkdir(exist_ok=True)
CHROME = "/usr/bin/google-chrome"
DATE = "10 December 2026"
LABEL = "PREVAIL teaching course · version 1.1"


def font_face():
    rules = []
    for name, weight, style in [("Regular", 400, "normal"), ("Bold", 700, "normal"), ("Italic", 400, "italic")]:
        data = base64.b64encode((CDIR / "fonts" / f"RobotoCondensed-{name}.ttf").read_bytes()).decode()
        rules.append(f"@font-face{{font-family:'Roboto Condensed';src:url(data:font/ttf;base64,{data}) format('truetype');font-weight:{weight};font-style:{style};}}")
    return "\n".join(rules)


CSS = """
body{font-family:'Roboto Condensed',Arial,sans-serif;color:#000;max-width:820px;margin:0 auto;padding:0 18px 60px;font-size:10.5pt;line-height:1.42;}
h1{color:#442142;font-size:20pt;margin-top:0.6em;} h2{color:#442142;font-size:14.5pt;margin-top:1.5em;border-bottom:1px solid #DDDEDF;padding-bottom:3px;page-break-after:avoid;}
h3{color:#3F8373;font-size:12pt;page-break-after:avoid;} a.anchor-link{display:none;} a{color:#3F8373;}
table{border-collapse:collapse;font-size:8.5pt;margin:8px 0;} th,td{border:1px solid #DDDEDF;padding:2px 5px;text-align:left;vertical-align:top;} th{background:#F1F0EA;}
.jp-InputArea pre, .input_area pre{font-family:'DejaVu Sans Mono',Menlo,Consolas,monospace;font-size:7.4pt;line-height:1.35;white-space:pre-wrap;word-break:break-word;margin:0;}
.jp-InputArea, .input_area{background:#F6F6F4;border-left:3px solid #3F8373;padding:5px 8px;margin:6px 0 2px;page-break-inside:avoid;}
.jp-OutputArea pre, .output_area pre{font-family:'DejaVu Sans Mono',Menlo,Consolas,monospace;font-size:7.4pt;white-space:pre-wrap;margin:2px 0;color:#222;}
.jp-OutputArea, .output_area{border-left:3px solid #DDDEDF;padding:2px 8px;margin:0 0 8px;}
.jp-InputPrompt,.jp-OutputPrompt,.prompt{display:none;}
img{max-width:100%;height:auto;page-break-inside:avoid;} .dataframe{font-size:7.5pt;}
details{border-left:3px solid #B4A87D;background:#FBFAF6;padding:3px 10px;margin:4px 0 10px;} summary{color:#585858;font-size:9.5pt;cursor:pointer;}
.cover{height:96vh;display:flex;flex-direction:column;justify-content:center;page-break-after:always;}
.cover .kind{color:#3F8373;font-size:15pt;margin:0;} .cover h1{font-size:28pt;margin:6px 0 12px;} .cover .meta{color:#585858;font-size:11pt;line-height:1.6;}
.cover .bar{height:6px;width:120px;background:#B4A87D;margin:14px 0;} .session{page-break-before:always;}
@media print{body{max-width:none;padding:0;} .cover{height:auto;min-height:230mm;}}
"""


def session_body(path):
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:  # drop the slider outputs, which cannot be shown on paper
        if cell.cell_type == "code":
            cell.outputs = [o for o in cell.outputs if "application/vnd.jupyter.widget-view+json" not in o.get("data", {})]
    exp = HTMLExporter(template_name="basic")
    exp.exclude_input_prompt = True
    exp.exclude_output_prompt = True
    body, _ = exp.from_notebook_node(nb)
    title = next(re.sub(r"^#\s*", "", c.source.splitlines()[0]) for c in nb.cells if c.cell_type == "markdown")
    return title, body


def page(title, body):
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{font_face()}{CSS}</style></head><body>{body}</body></html>")


sessions = sorted(CDIR.glob("session[0-9][0-9]_*.ipynb"))
parts, htmls = [], []
for s in sessions:
    title, body = session_body(s)
    note = ("<p style='color:#585858;font-size:9pt'>Handout of the executed notebook. The sliders work only in the notebook itself; "
            "here each chart shows its default setting. The answers are folded: click “Show the answer”.</p>")
    h = OUT / f"{s.stem}.html"
    h.write_text(page(title, note + body), encoding="utf-8")
    htmls.append(h)
    parts.append((title, body))
    print("wrote", h)
toc = "".join(f"<li>{t}</li>" for t, _ in parts)
cover = (f"<div class='cover'><p class='kind'>{LABEL}</p><h1>From patient records to a forecast of PREVAIL</h1><div class='bar'></div>"
         f"<div class='meta'>Eight 2-hour sessions · {DATE}<br>Numbers from the forecast of version v08 (frozen on 8 December 2026).<br>"
         f"This printed handout shows all code and all answers. Use the notebooks for the sliders and exercises.</div></div>"
         f"<div class='session'><h2>Contents</h2><ol>{toc}</ol></div>")
combined = cover + "".join(f"<div class='session'>{b}</div>" for _, b in parts)
combined = combined.replace("<details>", "<details open>")
all_html = OUT / "PREVAIL_course_all_sessions.html"
all_html.write_text(page("PREVAIL teaching course: all sessions", combined), encoding="utf-8")
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
    pg = browser.new_page()
    pg.goto(all_html.as_uri(), wait_until="load")
    footer = (f"<div style='font-family:Arial;font-size:7.5px;color:#585858;width:100%;text-align:center;'>{LABEL} · {DATE} · page "
              f"<span class='pageNumber'></span> of <span class='totalPages'></span></div>")
    pdf_path = OUT / "PREVAIL_course_all_sessions.pdf"
    pg.pdf(path=str(pdf_path), format="A4", print_background=True, display_header_footer=True, header_template="<div></div>",
           footer_template=footer, margin={"top": "14mm", "bottom": "15mm", "left": "13mm", "right": "13mm"})
    browser.close()
print("wrote", pdf_path, len(pdfium.PdfDocument(str(pdf_path))), "pages")
all_html.unlink()  # the per-session HTML files and the PDF are the handouts
