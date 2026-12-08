"""Print stream outputs and tables of an executed notebook, compactly."""
import json, sys
nb = json.load(open(sys.argv[1]))
skip = sys.argv[2:]  # substrings that mark tables to skip
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    for o in c.get("outputs", []):
        if o["output_type"] == "stream":
            t = o["text"] if isinstance(o["text"], str) else "".join(o["text"])
            t = "\n".join(l for l in t.splitlines() if not l.startswith("CHECK") and "findfont" not in l)
            if t.strip():
                print(f"[{i}]", t[:1200])
        elif o["output_type"] in ("execute_result", "display_data"):
            d = o["data"]
            if "text/html" in d and "<table" in "".join(d["text/html"]):
                t = "".join(d.get("text/plain", ""))
                if any(sk in t for sk in skip):
                    continue
                print(f"[{i}] TABLE\n", t[:2500])
        elif o["output_type"] == "error":
            print("ERROR", o["ename"], o["evalue"])
