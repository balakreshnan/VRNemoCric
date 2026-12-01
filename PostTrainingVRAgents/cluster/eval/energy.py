#!/usr/bin/env python3
"""Join the benchmark summaries with the telemetry windows: energy and throughput per answer. Standard library only.

usage: energy.py <eval_out_dir> <tag> [<tag> ...]
Reads <dir>/<tag>.jsonl.summary.json and <dir>/telemetry.summary.json; writes <dir>/results.json and prints a table.
Energy is that of GPU 0 (the serving GPU) over the evaluation window of the tag.
"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
tel = json.loads((d / "telemetry.summary.json").read_text()) if (d / "telemetry.summary.json").exists() else {"windows": {}}
res = {}
for tag in sys.argv[2:]:
    f = d / f"{tag}.jsonl.summary.json"
    if not f.exists():
        continue
    s = json.loads(f.read_text())
    o = s["overall"]
    r = {"accuracy": o["accuracy"], "accuracy_incl_reasoning": o.get("accuracy_incl_reasoning"), "empty_final_rate": o.get("empty_final_rate"), "pass_at_k": o["pass_at_k"], "finished_rate": o["finished_rate"], "mean_tool_calls": o["mean_tool_calls"],
         "mean_extra_calls": o["mean_extra_calls"], "tool_error_rate": o["tool_error_rate"], "no_tool_call_rate": o["no_tool_call_rate"],
         "raw_tool_markup_rate": o["raw_tool_markup_rate"], "request_error_rate": o["request_error_rate"],
         "mean_completion_tokens": o["mean_completion_tokens"], "mean_turns": o["mean_turns"], "episodes": o["episodes"],
         "wall_seconds": s["wall_seconds"], "completion_tokens_per_second": s["completion_tokens_per_second"],
         "episodes_per_second": s["episodes_per_second"], "by_type": {q: {"accuracy": v["accuracy"], "accuracy_incl_reasoning": v.get("accuracy_incl_reasoning"), "mean_tool_calls": v["mean_tool_calls"],
                                                                         "mean_completion_tokens": v["mean_completion_tokens"]} for q, v in s["by_type"].items()}}
    w = tel["windows"].get(tag)
    if w and w["nodes"]:
        g0 = next(iter(w["nodes"].values()))["gpus"].get("0")
        if g0:
            correct = o["accuracy"] * o["episodes"]
            r.update(gpu0_energy_kwh=g0["energy_kwh"], gpu0_power_w_mean=g0["power_w"]["mean"], gpu0_util_pct_mean=g0["util_pct"]["mean"],
                     gpu0_mem_used_mib_max=g0["mem_used_mib"]["max"],
                     mwh_per_episode=round(g0["energy_kwh"] * 1e6 / o["episodes"], 2),
                     mwh_per_correct_answer=round(g0["energy_kwh"] * 1e6 / correct, 2) if correct else None)
    res[tag] = r
(d / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
cols = ["accuracy", "accuracy_incl_reasoning", "pass_at_k", "mean_tool_calls", "tool_error_rate", "mean_completion_tokens", "completion_tokens_per_second", "mwh_per_correct_answer"]
print("tag".ljust(14) + "".join(c[:22].rjust(24) for c in cols))
for tag, r in res.items():
    print(tag.ljust(14) + "".join(str(r.get(c, "")).rjust(24) for c in cols))
