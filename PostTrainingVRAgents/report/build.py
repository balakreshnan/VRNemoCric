#!/usr/bin/env python
"""Put the run data into the report template: report/template.html + report/run1_data.json -> report/run1_report.html.

The data file is produced on Rhea from the run's logs and pulled through the bridge; nothing is computed here.
"""
import json
from pathlib import Path

here = Path(__file__).parent
data = json.loads((here / "run1_data.json").read_text(encoding="utf-8"))
data["x"] = json.loads((here / "run1_data2.json").read_text(encoding="utf-8"))   # per-GPU traces, benchmark distributions, adapter changes
blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
html = (here / "template.html").read_text(encoding="utf-8")
assert html.count("/*DATA*/") == 1
(here / "run1_report.html").write_text(html.replace("/*DATA*/", blob), encoding="utf-8")
print("wrote", here / "run1_report.html", round(len(html.replace("/*DATA*/", blob)) / 1024), "KiB")
