#!/usr/bin/env python
"""Log telemetry and benchmark results of a run to Weights & Biases (one run named <RUN_NAME>-analytics).

usage: log_wandb.py <run_dir> <eval_dir>
  <run_dir>/telemetry.timeseries.csv, telemetry.summary.json   from telemetry/analyze.py (training jobs)
  <eval_dir>/results.json, telemetry.summary.json              from eval/eval.sbatch (optional)
"""
import csv
import json
import os
import sys
from pathlib import Path

import wandb

run_dir, eval_dir = Path(sys.argv[1]), Path(sys.argv[2])
name = os.environ.get("RUN_NAME", run_dir.name)
run = wandb.init(project=os.environ.get("WANDB_PROJECT", "nemotron35-cricket-agentic-rhea"), name=os.environ.get("ANALYTICS_NAME") or f"{name}-analytics", job_type="analytics",
                 notes=os.environ.get("ANALYTICS_NOTES") or None, dir=str(run_dir))
ts = run_dir / "telemetry.timeseries.csv"
if ts.exists():
    for k in ("gpu_util_mean_pct", "gpu_power_total_w", "gpu_mem_used_mean_mib", "gpu_mem_used_max_mib", "cpu_util_mean_pct",
              "host_mem_used_mean_mib", "nvlink_mib_per_s", "roce_mib_per_s", "net_mib_per_s"):
        wandb.define_metric(f"telemetry/{k}", step_metric="telemetry/minutes")
    for row in csv.DictReader(open(ts, encoding="utf-8")):
        rec = {f"telemetry/{k}": float(v) for k, v in row.items() if v not in ("", None) and k not in ("seconds", "unix_time")}
        rec["telemetry/minutes"] = float(row["seconds"]) / 60
        wandb.log(rec)
sm = run_dir / "telemetry.summary.json"
if sm.exists():
    s = json.loads(sm.read_text())
    for label, w in s["windows"].items():
        t = w["totals"]
        for k, v in t.items():
            run.summary[f"training_telemetry/{label}/{k}"] = v["mean"] if isinstance(v, dict) and k != "gpu_mem_used_mib" else (v["max"] if isinstance(v, dict) else v)
        run.summary[f"training_telemetry/{label}/seconds"] = w["seconds"]
    tab = wandb.Table(columns=["window", "node", "gpu", "util_mean_pct", "util_max_pct", "mem_used_max_mib", "power_mean_w", "power_max_w", "temp_max_c", "energy_kwh"])
    for label, w in s["windows"].items():
        for host, n in w["nodes"].items():
            for gi, g in n["gpus"].items():
                tab.add_data(label, host, int(gi), g["util_pct"]["mean"], g["util_pct"]["max"], g["mem_used_mib"]["max"], g["power_w"]["mean"],
                             g["power_w"]["max"], g["temp_c"]["max"], g["energy_kwh"])
    wandb.log({"telemetry/per_gpu": tab})
    net = wandb.Table(columns=["window", "node", "cpu_util_mean_pct", "host_mem_peak_gib", "nvlink_gib", "roce_gib", "ethernet_gib"])
    for label, w in s["windows"].items():
        for host, n in w["nodes"].items():
            net.add_data(label, host, n["cpu_util_pct"]["mean"], round(n["host_mem_used_mib"]["max"] / 1024, 1),
                         round(sum(v["tx"] + v["rx"] for v in n["nvlink_gib"].values()), 2),
                         round(n["roce_gib"]["tx"] + n["roce_gib"]["rx"], 2), round(n["net_gib"]["tx"] + n["net_gib"]["rx"], 2))
    wandb.log({"telemetry/per_node": net})
res = eval_dir / "results.json"
if res.exists():
    r = json.loads(res.read_text())
    cols = ["model", "accuracy", "pass_at_k", "mean_tool_calls", "mean_extra_calls", "tool_error_rate", "mean_completion_tokens",
            "completion_tokens_per_second", "gpu0_power_w_mean", "mwh_per_correct_answer"]
    tab = wandb.Table(columns=cols)
    for tag, v in r.items():
        tab.add_data(tag, *[v.get(c) for c in cols[1:]])
        for k, x in v.items():
            if not isinstance(x, dict):
                run.summary[f"benchmark/{tag}/{k}"] = x
        for q, x in v["by_type"].items():
            run.summary[f"benchmark/{tag}/accuracy_{q}"] = x["accuracy"]
    wandb.log({"benchmark/results": tab})
print("W&B run:", run.url)
run.finish()
