#!/usr/bin/env python
"""Put the run data into the report template -> report/run1_report.html.

Inputs (all produced on Rhea and pulled through the bridge; nothing is computed here):
  run1_full.json, run2_full.json   output of extract_run.py for the first run and the retrain
  run2_data.json                   the retrain's summary used by the side-by-side section
"""
import json
from pathlib import Path

here = Path(__file__).parent
load = lambda n: json.loads((here / n).read_text(encoding="utf-8"))  # noqa: E731
r1, r2 = load("run1_full.json"), load("run2_full.json")
data = {"dataset": r1.pop("dataset"), "runs": {"r1": r1, "r2": r2}, "r2": load("run2_data.json")}
data["edx"] = load("eval_detail_examples.json")   # real scored episodes used as worked examples
data["ed"] = load("eval_detail.json")   # detailed evaluation: base against the retrained adapter
r2.pop("dataset", None)
blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
html = (here / "template.html").read_text(encoding="utf-8")
assert html.count("/*DATA*/") == 1
out = html.replace("/*DATA*/", blob)
(here / "run1_report.html").write_text(out, encoding="utf-8")
print("wrote", here / "run1_report.html", round(len(out) / 1024), "KiB")
