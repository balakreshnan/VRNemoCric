#!/usr/bin/env python3
"""Summarise telemetry written by collect.py. Standard library only.

usage: analyze.py <telemetry_dir> <out_prefix> [--window LABEL:START:END ...] [--bucket 30]
Writes <out_prefix>.summary.json (per window: per node and per GPU statistics, energy, network volumes) and
<out_prefix>.timeseries.csv (one row per time bucket, all nodes together) for plotting.
Without --window the whole recording is one window called "all".

Definitions
  GPU energy        sum over samples of power x time between samples (W x s -> kWh)
  NVLink volume     increase of the NVLink data counters over the window (per GPU, transmit + receive)
  RoCE volume       increase of the RDMA port counters (/sys/class/infiniband); traffic between nodes that uses
                    RDMA (NCCL between nodes, Lustre) is counted here
  net volume        increase of the Ethernet interface byte counters (TCP traffic: Ray, HTTP, object transfers)
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

args = sys.argv[1:]
tdir, prefix = args[0], args[1]
windows, bucket = [], 30.0
i = 2
while i < len(args):
    if args[i] == "--window":
        label, s, e = args[i + 1].rsplit(":", 2)
        windows.append((label, float(s), float(e)))
        i += 2
    elif args[i] == "--bucket":
        bucket = float(args[i + 1])
        i += 2
    else:
        raise SystemExit(f"unknown argument {args[i]}")

samples = defaultdict(list)       # host -> samples sorted by time
notes = []
for f in sorted(glob.glob(os.path.join(tdir, "*.jsonl"))):
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "note" in r:
            if r["note"] not in ("start", "stop"):
                notes.append(f"{r['host']}: {r['note']}")
            continue
        samples[r["host"]].append(r)
for h in samples:
    samples[h].sort(key=lambda r: r["t"])
if not samples:
    raise SystemExit(f"no telemetry samples in {tdir}")
t_min = min(s[0]["t"] for s in samples.values())
t_max = max(s[-1]["t"] for s in samples.values())
if not windows:
    windows = [("all", t_min, t_max)]


def stat(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": round(sum(vals) / len(vals), 2), "max": round(max(vals), 2), "min": round(min(vals), 2)}


def counter_delta(rs, section, key_fields):
    """Increase of cumulative counters between the first and last sample of rs, per entry name."""
    first, last = {}, {}
    for r in rs:
        sec = r.get(section)
        if not sec:
            continue
        items = sec.items() if isinstance(sec, dict) else ((x["i"], x) for x in sec)
        for name, v in items:
            first.setdefault(name, v)
            last[name] = v
    out = {}
    for name in last:
        d = {k: max(0, last[name].get(k, 0) - first[name].get(k, 0)) for k in key_fields}
        if any(d.values()):
            out[str(name)] = d
    return out


GIB = 1024 ** 3
summary = {"telemetry_dir": tdir, "hosts": sorted(samples), "recorded_seconds": round(t_max - t_min, 1), "notes": sorted(set(notes)), "windows": {}}
for label, ws, we in windows:
    w = {"start": ws, "end": we, "seconds": round(we - ws, 1), "nodes": {}}
    tot_energy = tot_nvl = tot_roce = tot_net = 0.0
    all_util, all_power, all_mem = [], [], []
    for host, rs_all in samples.items():
        rs = [r for r in rs_all if ws <= r["t"] <= we]
        if len(rs) < 2:
            continue
        gpus = defaultdict(lambda: {"util": [], "mem_util": [], "mem_used": [], "power": [], "temp": [], "energy_j": 0.0, "mem_total": None})
        for a, b in zip(rs, rs[1:]):
            dt = b["t"] - a["t"]
            for g in b.get("gpu", []):
                d = gpus[g["i"]]
                d["util"].append(g["util"]); d["mem_util"].append(g["mem_util"]); d["mem_used"].append(g["mem_used"])
                d["power"].append(g["power_w"]); d["temp"].append(g["temp_c"]); d["mem_total"] = g["mem_total"]
                if g["power_w"] is not None and dt < 120:
                    d["energy_j"] += g["power_w"] * dt
        node = {"samples": len(rs), "gpus": {}}
        for gi, d in sorted(gpus.items()):
            node["gpus"][str(gi)] = {"util_pct": stat(d["util"]), "mem_controller_pct": stat(d["mem_util"]), "mem_used_mib": stat(d["mem_used"]),
                                      "mem_total_mib": d["mem_total"], "power_w": stat(d["power"]), "temp_c": stat(d["temp"]),
                                      "energy_kwh": round(d["energy_j"] / 3.6e6, 4)}
            tot_energy += d["energy_j"]
            all_util += [v for v in d["util"] if v is not None]
            all_power += [v for v in d["power"] if v is not None]
            all_mem += [v for v in d["mem_used"] if v is not None]
        node["cpu_util_pct"] = stat([r["cpu"]["util"] for r in rs if r.get("cpu")])
        node["load1"] = stat([r["cpu"]["load1"] for r in rs if r.get("cpu")])
        node["host_mem_used_mib"] = stat([r["mem"]["used"] for r in rs if r.get("mem")])
        node["host_mem_total_mib"] = rs[-1].get("mem", {}).get("total")
        nvl = counter_delta(rs, "nvlink", ("tx_kib", "rx_kib"))
        node["nvlink_gib"] = {g: {"tx": round(v["tx_kib"] / 1048576, 2), "rx": round(v["rx_kib"] / 1048576, 2)} for g, v in nvl.items()}
        roce = counter_delta(rs, "ib", ("tx", "rx"))
        node["roce_gib"] = {"tx": round(sum(v["tx"] for v in roce.values()) / GIB, 2), "rx": round(sum(v["rx"] for v in roce.values()) / GIB, 2),
                            "ports_with_traffic": len(roce),
                            "busiest_ports": {k: round((v["tx"] + v["rx"]) / GIB, 2) for k, v in sorted(roce.items(), key=lambda kv: -(kv[1]["tx"] + kv[1]["rx"]))[:6]}}
        net = counter_delta(rs, "net", ("tx", "rx"))
        node["net_gib"] = {"tx": round(sum(v["tx"] for v in net.values()) / GIB, 2), "rx": round(sum(v["rx"] for v in net.values()) / GIB, 2),
                           "busiest_interfaces": {k: round((v["tx"] + v["rx"]) / GIB, 2) for k, v in sorted(net.items(), key=lambda kv: -(kv[1]["tx"] + kv[1]["rx"]))[:6]}}
        tot_nvl += sum(v["tx_kib"] + v["rx_kib"] for v in nvl.values()) / 1048576
        tot_roce += sum(v["tx"] + v["rx"] for v in roce.values()) / GIB
        tot_net += sum(v["tx"] + v["rx"] for v in net.values()) / GIB
        w["nodes"][host] = node
    w["totals"] = {"gpus": sum(len(n["gpus"]) for n in w["nodes"].values()), "gpu_util_pct": stat(all_util), "gpu_power_w": stat(all_power),
                   "gpu_mem_used_mib": stat(all_mem), "gpu_energy_kwh": round(tot_energy / 3.6e6, 3),
                   "nvlink_gib_tx_plus_rx": round(tot_nvl, 2), "roce_gib_tx_plus_rx": round(tot_roce, 2), "net_gib_tx_plus_rx": round(tot_net, 2)}
    summary["windows"][label] = w
with open(prefix + ".summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1)

# time series, all nodes together
# Totals (GPU power, NVLink, RoCE, Ethernet) are the sum over the nodes that have samples in the bucket of that node's
# own mean over its samples. Nodes that were not recording in a bucket add nothing, so jobs that ran one after another
# on different nodes are not multiplied by the number of nodes ever seen.
RATES = ("power", "nvl", "roce", "net")
buckets = defaultdict(lambda: {"util": [], "mem": [], "cpu": [], "hmem": [], "n": defaultdict(int), "gpus": 0,
                               **{k: defaultdict(float) for k in RATES}, "power_n": defaultdict(int)})
for host, rs in samples.items():
    for r in rs:
        b = buckets[int((r["t"] - t_min) // bucket)]
        b["n"][host] += 1
        powers = [g["power_w"] for g in r.get("gpu", []) if g["power_w"] is not None]
        if powers:
            b["power"][host] += sum(powers); b["power_n"][host] += 1
        for g in r.get("gpu", []):
            if g["util"] is not None:
                b["util"].append(g["util"])
            if g["mem_used"] is not None:
                b["mem"].append(g["mem_used"])
        if r.get("cpu") and r["cpu"]["util"] is not None:
            b["cpu"].append(r["cpu"]["util"])
        if r.get("mem"):
            b["hmem"].append(r["mem"]["used"])
        b["nvl"][host] += sum((x.get("tx_kib_ps") or 0) + (x.get("rx_kib_ps") or 0) for x in r.get("nvlink", []))
        b["roce"][host] += sum((x.get("tx_ps") or 0) + (x.get("rx_ps") or 0) for x in r.get("ib", {}).values())
        b["net"][host] += sum((x.get("tx_ps") or 0) + (x.get("rx_ps") or 0) for x in r.get("net", {}).values())
with open(prefix + ".timeseries.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["seconds", "unix_time", "gpu_util_mean_pct", "gpu_power_total_w", "gpu_mem_used_mean_mib", "gpu_mem_used_max_mib",
                 "cpu_util_mean_pct", "host_mem_used_mean_mib", "nvlink_mib_per_s", "roce_mib_per_s", "net_mib_per_s", "nodes_recording"])
    for k in sorted(buckets):
        b = buckets[k]
        mean = lambda v: round(sum(v) / len(v), 2) if v else ""  # noqa: E731
        total = lambda key, cnt: sum(v / cnt[h] for h, v in b[key].items() if cnt[h])  # noqa: E731
        wr.writerow([round(k * bucket), round(t_min + k * bucket), mean(b["util"]),
                     round(total("power", b["power_n"]), 1) if b["power_n"] else "", mean(b["mem"]), max(b["mem"]) if b["mem"] else "",
                     mean(b["cpu"]), mean(b["hmem"]), round(total("nvl", b["n"]) / 1024, 2), round(total("roce", b["n"]) / 1048576, 2),
                     round(total("net", b["n"]) / 1048576, 2), len(b["n"])])
for label, w in summary["windows"].items():
    t = w["totals"]
    print(f"[{label}] {w['seconds']:.0f} s, {len(w['nodes'])} node(s), {t['gpus']} GPUs: util mean {t['gpu_util_pct'] and t['gpu_util_pct']['mean']}%, "
          f"power mean {t['gpu_power_w'] and t['gpu_power_w']['mean']} W/GPU, energy {t['gpu_energy_kwh']} kWh, GPU mem peak {t['gpu_mem_used_mib'] and t['gpu_mem_used_mib']['max']} MiB, "
          f"NVLink {t['nvlink_gib_tx_plus_rx']} GiB, RoCE {t['roce_gib_tx_plus_rx']} GiB, Ethernet {t['net_gib_tx_plus_rx']} GiB")
    for host, n in w["nodes"].items():
        print(f"   {host}: CPU {n['cpu_util_pct'] and n['cpu_util_pct']['mean']}% (max {n['cpu_util_pct'] and n['cpu_util_pct']['max']}%), "
              f"host mem peak {n['host_mem_used_mib'] and round(n['host_mem_used_mib']['max'] / 1024)} GiB of {n['host_mem_total_mib'] and round(n['host_mem_total_mib'] / 1024)} GiB")
if summary["notes"]:
    print("notes:", "; ".join(summary["notes"])[:600])
