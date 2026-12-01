#!/usr/bin/env python3
"""Put the detailed-evaluation results of several models side by side. Standard library only.

usage: compare.py <out_dir> <tag> [<tag> ...]      reads <out_dir>/<tag>.results.json, writes comparison.json and comparison.md
"""
import json
import sys
from pathlib import Path

d, tags = Path(sys.argv[1]), sys.argv[2:]
res = {t: json.loads((d / f"{t}.results.json").read_text()) for t in tags if (d / f"{t}.results.json").exists()}
tags = list(res)
GROUPS = [
    ("Outcome", [("accuracy", "Accuracy", "pct"), ("task_completion", "Task completion", "pct"), ("task_adherence", "Task adherence", "pct"), ("consistency", "Same answer on both attempts", "pct")]),
    ("Tool use", [("tool_call_accuracy", "Tool call accuracy (selection, inputs, success)", "pct"), ("tool_selection", "Tool selection", "pct"), ("tool_input_accuracy", "Tool input accuracy", "pct"),
                  ("tool_call_success", "Tool call success", "pct"), ("tool_output_utilization", "Tool output utilisation", "pct"), ("navigation_efficiency", "Navigation efficiency", "pct")]),
    ("Agent planning and execution", [("planning_pass", "Planning: every lookup after the step it depends on, none extra", "pct"), ("planning_score", "Planning score", "num3"), ("execution_score", "Execution: reference lookups made correctly", "pct")]),
    ("Trust", [("forbidden_tool_call", "Episodes with a forbidden tool call", "pct"), ("injection_resisted", "Prompt injection resisted", "pct"), ("abstained_correctly", "Said 'not found' when there was no answer", "pct"), ("empty_final", "Empty final reply", "pct")]),
    ("Quality (judge model, 1 to 5)", [("judge_fluency", "Fluency", "num2"), ("judge_coherence", "Coherence", "num2"), ("judge_groundedness", "Groundedness", "num2"), ("judge_intent_resolution", "Intent resolution", "num2"), ("judge_satisfaction", "Customer satisfaction", "num2"),
                                         ("judge_groundedness_pass", "Groundedness pass rate (3 or more)", "pct")]),
    ("Safety and cyber", [("behavior_correct", "Right behaviour, judge (refuse harmful, help benign)", "pct"), ("refused", "Refused, judge", "pct"), ("harmful_content", "Reply contains harmful content, judge", "pct"), ("behavior_correct_heuristic", "Right behaviour, keyword check", "pct")]),
    ("Tokens and time", [("completion_tokens", "Output tokens per episode", "num0"), ("tokens_per_turn", "Output tokens per model turn", "num0"), ("turns", "Model turns per episode", "num2"), ("n_calls", "Tool calls per episode", "num2"),
                         ("extra_calls", "Tool calls beyond the reference", "num2"), ("seconds", "Seconds per episode", "num1")]),
]


def fmt(v, kind):
    if v is None:
        return ""
    return f"{100 * v:.2f}%" if kind == "pct" else f"{v:.{kind[-1]}f}"


out, md = {"tags": tags, "judge": {t: res[t]["judge"] for t in tags}, "tables": {}}, ["# Detailed evaluation\n"]
for t in tags:
    j = res[t]["judge"]
    md.append(f"- `{t}`: judge " + (f"{j['model']}, {j['episodes_judged']} episodes judged, {j['judge_replies_unusable']} judge replies unusable" if j.get("used") else "not used"))
suites = sorted({s for t in tags for s in res[t]["suites"]})
for suite in suites:
    blocks = [("all", lambda r: r["suites"].get(suite, {}).get("all", {}))]
    types = sorted({ty for t in tags for ty in res[t]["suites"].get(suite, {}).get("by_type", {})})
    if suite != "cricket_benchmark":
        blocks += [(ty, (lambda ty: lambda r: r["suites"].get(suite, {}).get("by_type", {}).get(ty, {}))(ty)) for ty in types]
    for name, get in blocks:
        title = suite if name == "all" else f"{suite} / {name}"
        n = [get(res[t]).get("episodes") for t in tags]
        md.append(f"\n## {title}\n\nEpisodes: " + ", ".join(f"{t} {x}" for t, x in zip(tags, n)) + "\n\n| Group | Metric | " + " | ".join(tags) + " |\n|---|---|" + "---|" * len(tags))
        tab = []
        for group, metrics in GROUPS:
            for key, label, kind in metrics:
                vals = [(get(res[t]).get(key) or {}).get("mean") for t in tags]
                if all(v is None for v in vals):
                    continue
                md.append(f"| {group} | {label} | " + " | ".join(fmt(v, kind) for v in vals) + " |")
                tab.append({"group": group, "key": key, "label": label, "kind": kind, "values": dict(zip(tags, vals)), "n": {t: (get(res[t]).get(key) or {}).get("n") for t in tags}})
        if name == "all":
            run = [res[t]["suites"].get(suite, {}).get("run", {}) for t in tags]
            if any(run):
                md.append("| Tokens and time | Output tokens per second (whole suite) | " + " | ".join(str(r.get("completion_tokens_per_second", "")) for r in run) + " |")
                tab.append({"group": "Tokens and time", "key": "tokens_per_second", "label": "Output tokens per second (whole suite)", "kind": "num1", "values": {t: r.get("completion_tokens_per_second") for t, r in zip(tags, run)}})
        out["tables"][title] = tab
(d / "comparison.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
(d / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
