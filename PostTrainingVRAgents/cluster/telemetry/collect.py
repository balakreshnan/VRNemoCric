#!/usr/bin/env python3
"""Per-node telemetry sampler for Rhea jobs. Standard library only; runs on the host (outside the container).

Writes one JSON line per sample to <out_dir>/<hostname>-<job>.jsonl:
  gpu     per GPU: utilisation %, memory-controller %, memory used/total MiB, power W, temperature C
  nvlink  per GPU: NVLink transmit/receive KiB counters summed over links, and KiB/s since the last sample
  cpu     utilisation % over the interval (all cores), load average, core count
  mem     host memory total/available/used/cached MiB
  net     per network interface: receive/transmit bytes counters and bytes/s
  ib      per InfiniBand/RoCE port: receive/transmit bytes counters and bytes/s (multi-node NCCL traffic goes here)
  procs   GPU compute processes: pid, name, GPU memory MiB (every 6th sample)

usage: collect.py <out_dir> [interval_seconds=5] [tag]
Stops on SIGTERM/SIGINT. Sources that are missing on a node are reported once in a "note" line and then skipped.
"""
import glob
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time

out_dir = sys.argv[1]
interval = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
tag = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("SLURM_JOB_ID", "nojob")
host = socket.gethostname().split(".")[0]
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, f"{host}-{tag}.jsonl")
stop = False


def _stop(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)

GPU_FIELDS = ["index", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "power.draw", "temperature.gpu"]
GPU_KEYS = ["i", "util", "mem_util", "mem_used", "mem_total", "power_w", "temp_c"]
disabled = set()


def run(cmd, timeout=20):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def gpus():
    r = run(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"])
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:200] or "nvidia-smi failed")
    rows = []
    for line in r.stdout.strip().splitlines():
        vals = [v.strip() for v in line.split(",")]
        d = {k: num(v) for k, v in zip(GPU_KEYS, vals)}
        d["i"] = int(d["i"])
        rows.append(d)
    return rows


UNIT = {"kib": 1.0, "kb": 1.0, "mib": 1024.0, "mb": 1024.0, "gib": 1048576.0, "gb": 1048576.0, "b": 1 / 1024.0}


def nvlink():
    """Sum of NVLink data counters per GPU, from `nvidia-smi nvlink -gt d` (KiB)."""
    r = run(["nvidia-smi", "nvlink", "-gt", "d"])
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[:200] or "nvidia-smi nvlink failed")
    per, cur = {}, None
    for line in r.stdout.splitlines():
        m = re.match(r"\s*GPU\s+(\d+)", line)
        if m:
            cur = int(m.group(1))
            per[cur] = {"i": cur, "tx_kib": 0.0, "rx_kib": 0.0, "links": 0}
            continue
        if cur is None:
            continue
        found = False
        for kind, val, unit in re.findall(r"Data\s+(Tx|Rx)\s*:\s*([0-9.]+)\s*([A-Za-z]+)", line):
            per[cur][f"{kind.lower()}_kib"] += float(val) * UNIT.get(unit.lower(), 1.0)
            found = True
        if found and "Tx" in line:
            per[cur]["links"] += 1
    if not per:
        raise RuntimeError("no NVLink counters in output: " + r.stdout.strip()[:160])
    return list(per.values())


def cpu_times():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    return sum(v), idle


def mem():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, _, rest = line.partition(":")
            if k in ("MemTotal", "MemAvailable", "Cached", "MemFree"):
                d[k] = int(rest.split()[0]) // 1024
    return {"total": d.get("MemTotal"), "avail": d.get("MemAvailable"), "cached": d.get("Cached"),
            "used": (d.get("MemTotal", 0) - d.get("MemAvailable", 0))}


def read_int(p):
    try:
        with open(p) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def net():
    d = {}
    for p in glob.glob("/sys/class/net/*"):
        name = os.path.basename(p)
        if name == "lo" or name.startswith(("veth", "docker", "virbr")):
            continue
        rx, tx = read_int(f"{p}/statistics/rx_bytes"), read_int(f"{p}/statistics/tx_bytes")
        if rx is not None and tx is not None and (rx or tx):
            d[name] = {"rx": rx, "tx": tx}
    return d


def ib():
    d = {}
    for p in glob.glob("/sys/class/infiniband/*/ports/*"):
        dev, port = p.split("/")[4], p.split("/")[6]
        # port_*_data counts 4-byte words (InfiniBand spec); 64-bit counters where the driver provides them
        rx = read_int(f"{p}/counters/port_rcv_data")
        tx = read_int(f"{p}/counters/port_xmit_data")
        if rx is None or tx is None:
            continue
        d[f"{dev}:{port}"] = {"rx": rx * 4, "tx": tx * 4, "state": (open(f"{p}/state").read().strip() if os.path.exists(f"{p}/state") else "")}
    return d


def procs():
    r = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    out = []
    for line in r.stdout.strip().splitlines():
        v = [x.strip() for x in line.split(",")]
        if len(v) == 3:
            out.append({"pid": int(v[0]), "name": os.path.basename(v[1])[:40], "mem": num(v[2])})
    return out


def rates(cur, prev, dt, keys):
    """Add <key>_ps (per second) to every entry of cur that also exists in prev."""
    for name, c in cur.items():
        p = prev.get(name) if prev else None
        if p and dt > 0:
            for k in keys:
                if c.get(k) is not None and p.get(k) is not None and c[k] >= p[k]:
                    c[f"{k}_ps"] = round((c[k] - p[k]) / dt, 1)
    return cur


def safe(name, fn, f):
    if name in disabled:
        return None
    try:
        return fn()
    except Exception as e:  # noqa: BLE001  a missing source must not stop the sampler
        disabled.add(name)
        f.write(json.dumps({"t": round(time.time(), 2), "host": host, "note": f"{name} disabled: {e}"[:300]}) + "\n")
        return None


with open(path, "a", buffering=1) as f:
    f.write(json.dumps({"t": round(time.time(), 2), "host": host, "note": "start", "interval": interval,
                        "cores": os.cpu_count(), "job": tag}) + "\n")
    prev_t = time.time()
    prev_cpu = cpu_times()
    prev_net, prev_ib, prev_nvl = net(), safe("ib", ib, f) or {}, None
    n = 0
    while not stop:
        time.sleep(max(0.2, interval - (time.time() - prev_t) % interval) if n else interval)
        t = time.time()
        dt = t - prev_t
        rec = {"t": round(t, 2), "host": host}
        g = safe("gpu", gpus, f)
        if g is not None:
            rec["gpu"] = g
        nv = safe("nvlink", nvlink, f)
        if nv is not None:
            cur = {x["i"]: x for x in nv}
            rates(cur, prev_nvl, dt, ("tx_kib", "rx_kib"))
            prev_nvl = {k: dict(v) for k, v in cur.items()}
            rec["nvlink"] = list(cur.values())
        tot, idle = cpu_times()
        dtot = tot - prev_cpu[0]
        rec["cpu"] = {"util": round(100.0 * (1 - (idle - prev_cpu[1]) / dtot), 2) if dtot > 0 else None,
                      "load1": os.getloadavg()[0]}
        prev_cpu = (tot, idle)
        rec["mem"] = mem()
        cn = net()
        rec["net"] = rates({k: dict(v) for k, v in cn.items()}, prev_net, dt, ("rx", "tx"))
        prev_net = cn
        ci = safe("ib", ib, f)
        if ci is not None:
            rec["ib"] = rates({k: dict(v) for k, v in ci.items()}, prev_ib, dt, ("rx", "tx"))
            prev_ib = ci
        if n % 6 == 0:
            pr = safe("procs", procs, f)
            if pr is not None:
                rec["procs"] = pr
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        prev_t = t
        n += 1
    f.write(json.dumps({"t": round(time.time(), 2), "host": host, "note": "stop", "samples": n}) + "\n")
