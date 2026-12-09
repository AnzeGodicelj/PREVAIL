"""Build the no-code HTML and PDF reports from executed notebooks.

Each report has a cover (title, date, version), a contents list, an "In brief" box under each section heading
(taken from that section's "What Section N showed." paragraph), numbered figures, source screenshots and the sources
at the end. Code is hidden. The PDF has a footer with the date, version and page number.

Usage: python tools/build_reports.py v01
"""
import base64
import copy
import re
import sys
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from playwright.sync_api import sync_playwright

VDIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path("v01").resolve()
VERSION = VDIR.name
DATE = {"v06": "9 December 2026 (forecast frozen on 8 December 2026)", "v07": "9 December 2026 (forecast frozen on 8 December 2026)", "v08": "9 December 2026 (forecast frozen on 8 December 2026)"}.get(VERSION, "8 December 2026")  # v06 was written a day after the freeze
CHROME = "/usr/bin/google-chrome"
REPORTS = ([(f.stem, f"Step {f.stem[4:6]}") for f in sorted(VDIR.glob("step[0-9][0-9]_*.ipynb"))]
           + [("PREVAIL_main", "Main report"), ("PREVAIL_appendix", "Appendix"), ("PREVAIL_preview", "Short preview"),
              ("PREVAIL_scenario_A", "Scenario report")])  # step notebooks first (v03 on), then the reports


def font_face():
    """CSS @font-face rules with the shipped Roboto Condensed files embedded."""
    rules = []
    for name, weight, style in [("Regular", 400, "normal"), ("Bold", 700, "normal"), ("Italic", 400, "italic")]:
        data = base64.b64encode((VDIR / "fonts" / f"RobotoCondensed-{name}.ttf").read_bytes()).decode()
        rules.append(f"@font-face{{font-family:'Roboto Condensed';src:url(data:font/ttf;base64,{data}) format('truetype');"
                     f"font-weight:{weight};font-style:{style};}}")
    return "\n".join(rules)


CSS = """
body{font-family:'Roboto Condensed',Arial,sans-serif;color:#000;max-width:780px;margin:0 auto;padding:0 18px 60px;
     font-size:10.5pt;line-height:1.42;}
h1{color:#442142;font-size:21pt;margin-top:0.6em;} h2{color:#442142;font-size:15pt;margin-top:1.6em;
   border-bottom:1px solid #DDDEDF;padding-bottom:3px;page-break-after:avoid;} h3{color:#3F8373;font-size:12pt;page-break-after:avoid;}
a.anchor-link{display:none;} a{color:#3F8373;word-break:break-all;}
.inbrief{border-left:4px solid #442142;background:#F4F1F4;padding:8px 12px;margin:8px 0 14px;font-size:10pt;page-break-inside:avoid;}
.inbrief b.lab{color:#442142;}
table{border-collapse:collapse;font-size:8pt;margin:8px 0;max-width:100%;page-break-inside:auto;}
th,td{border:1px solid #DDDEDF;padding:2px 5px;text-align:left;vertical-align:top;}
th{background:#F1F0EA;} tr{page-break-inside:avoid;}
pre{font-family:'Roboto Condensed',Arial,sans-serif;font-size:9pt;background:#F7F7F7;padding:6px 9px;white-space:pre-wrap;
    border-left:3px solid #B4A87D;page-break-inside:avoid;}
img{max-width:100%;height:auto;page-break-inside:avoid;}
.jp-RenderedImage img, .output_png img{display:block;margin:6px auto;}
.cover{height:96vh;display:flex;flex-direction:column;justify-content:center;page-break-after:always;}
.cover .kind{color:#3F8373;font-size:15pt;margin:0;} .cover h1{font-size:28pt;margin:6px 0 12px;}
.cover .meta{color:#585858;font-size:11pt;line-height:1.6;} .cover .bar{height:6px;width:120px;background:#B4A87D;margin:14px 0;}
.toc{page-break-after:always;} .toc ol{padding-left:18px;} .toc li{margin:3px 0;}
.footer{position:fixed;bottom:0;left:0;right:0;text-align:center;font-size:8pt;color:#585858;background:#fff;padding:3px;
        border-top:1px solid #DDDEDF;}
@media print{.footer{display:none;} body{max-width:none;padding:0;} .cover{height:auto;min-height:230mm;}}
.dataframe{font-size:7.5pt;}
details{border-left:3px solid #DDDEDF;padding:2px 10px;margin:4px 0 10px;} summary{color:#585858;font-size:9.5pt;}
"""


def add_inbrief(nb):
    """Insert an 'In brief' box under each section heading, from the section's 'What Section N showed.' paragraph."""
    nb = copy.deepcopy(nb)
    md_text = "\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        m = re.match(r"## (Section|Step) ([A-Z]?\d+[a-z]?)\.([^\n]*)\n?", cell.source)
        if not m:
            continue
        word, sec = m.group(1), m.group(2)
        found = re.search(r"\*\*What " + word + " " + re.escape(sec) + r" showed\.\*\*(.*?)(?:\n\n|\Z)", md_text, re.S)
        if not found:
            continue
        brief = " ".join(found.group(1).split())
        box = f'\n\n<div class="inbrief"><b class="lab">In brief.</b> {brief}</div>\n\n'
        cell.source = cell.source[:m.end()].rstrip("\n") + box + cell.source[m.end():]
    return nb


def build(stem, kind):
    nb = nbformat.read(VDIR / f"{stem}.ipynb", as_version=4)
    title = next(re.sub(r"^#\s*", "", c.source.splitlines()[0]) for c in nb.cells if c.cell_type == "markdown")
    nb = add_inbrief(nb)
    exp = HTMLExporter(template_name="basic")
    exp.exclude_input = True
    exp.exclude_input_prompt = True
    exp.exclude_output_prompt = True
    body, _ = exp.from_notebook_node(nb)
    body = re.sub(r"<h1[^>]*>.*?</h1>", "", body, count=1, flags=re.S)  # the cover carries the title
    heads = re.findall(r'<h2 id="([^"]+)"[^>]*>(.*?)</h2>', body, flags=re.S)
    toc = "".join(f'<li><a href="#{hid}">{re.sub("<[^>]+>", "", txt).replace("¶", "").strip()}</a></li>' for hid, txt in heads)
    cover = (f'<div class="cover"><p class="kind">{kind}</p><h1>{title}</h1><div class="bar"></div>'
             f'<div class="meta">Version {VERSION}<br>Date: {DATE}<br>Frozen before any PREVAIL outcome data were public.'
             f'<br>Code is hidden; the notebooks in the run kit hold every calculation.</div></div>')
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title} ({VERSION})</title>"
            f"<style>{font_face()}{CSS}</style></head><body>{cover}"
            f'<div class="toc"><h2>Contents</h2><ol>{toc}</ol></div>{body}'
            f'<div class="footer">PREVAIL · {kind} · version {VERSION} · {DATE}</div></body></html>')
    out_html = VDIR / "reports" / f"{stem}_{VERSION}.html"
    out_html.parent.mkdir(exist_ok=True)
    html = html.replace("<details>", "<details open>")  # the no-code reports show the answers to the self-checks
    out_html.write_text(html, encoding="utf-8")
    return out_html, kind


def to_pdf(items):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        page = browser.new_page()
        for html_path, kind in items:
            page.goto(html_path.as_uri(), wait_until="load")
            footer = (f'<div style="font-family:Arial;font-size:7.5px;color:#585858;width:100%;text-align:center;">'
                      f'PREVAIL · {kind} · version {VERSION} · {DATE} · page <span class="pageNumber"></span> of '
                      f'<span class="totalPages"></span></div>')
            pdf_path = html_path.with_suffix(".pdf")
            page.pdf(path=str(pdf_path), format="A4", print_background=True, display_header_footer=True,
                     header_template="<div></div>", footer_template=footer,
                     margin={"top": "16mm", "bottom": "16mm", "left": "15mm", "right": "15mm"})
            print("wrote", pdf_path)
        browser.close()


def combine_steps():
    """Join the step reports into one HTML file and one PDF file (fonts and styles kept once)."""
    steps = [(stem, kind) for stem, kind in REPORTS if stem.startswith("step") and (VDIR / "reports" / f"{stem}_{VERSION}.html").exists()]
    if not steps:
        return
    parts, index = [], []
    for stem, kind in steps:
        html = (VDIR / "reports" / f"{stem}_{VERSION}.html").read_text(encoding="utf-8")
        body = re.search(r"<body>(.*)</body>", html, re.S).group(1)
        body = re.sub(r'<div class="footer">.*?</div>', "", body, flags=re.S)  # one footer at the end
        title = re.search(r"<h1>(.*?)</h1>", body, re.S).group(1)
        anchor = f"report-{stem}"
        body = body.replace('<div class="cover">', f'<div class="cover" id="{anchor}">', 1)
        body = re.sub(r'(href|id)="#?([^"]+)"', lambda m: f'{m.group(1)}="{"#" if m.group(1) == "href" else ""}{stem}-{m.group(2)}"'
                      if not m.group(2).startswith("report-") else m.group(0), body)  # keep anchors unique across steps
        parts.append(body)
        index.append(f'<li><a href="#{anchor}">{title}</a></li>')
    first = (VDIR / "reports" / f"{steps[0][0]}_{VERSION}.html").read_text(encoding="utf-8")
    head = re.search(r"<head>(.*)</head>", first, re.S).group(1)
    head = re.sub(r"<title>.*?</title>", f"<title>PREVAIL forecast in {len(steps)} steps ({VERSION})</title>", head, flags=re.S)
    cover = (f'<div class="cover"><p class="kind">All steps</p><h1>PREVAIL forecast in {len(steps)} steps</h1><div class="bar"></div>'
             f'<div class="meta">Version {VERSION}<br>Date: {DATE}<br>Frozen before any PREVAIL outcome data were public.</div></div>'
             f'<div class="toc"><h2>Contents</h2><ol>{"".join(index)}</ol></div>')
    out = VDIR / "reports" / f"PREVAIL_steps_{steps[0][0][4:6]}-{steps[-1][0][4:6]}_{VERSION}.html"
    out.write_text(f"<!DOCTYPE html><html><head>{head}</head><body>{cover}{''.join(parts)}"
                   f'<div class="footer">PREVAIL · all steps · version {VERSION} · {DATE}</div></body></html>', encoding="utf-8")
    print("wrote", out)
    import pypdfium2 as pdfium  # join the step PDFs
    pdf = pdfium.PdfDocument.new()
    for stem, _ in steps:
        pdf.import_pages(pdfium.PdfDocument(str(VDIR / "reports" / f"{stem}_{VERSION}.pdf")))
    pdf.save(str(out.with_suffix(".pdf")))
    print("wrote", out.with_suffix(".pdf"))


if __name__ == "__main__":
    built = [build(stem, kind) for stem, kind in REPORTS if (VDIR / f"{stem}.ipynb").exists()]
    for h, _ in built:
        print("wrote", h)
    to_pdf(built)
    combine_steps()
