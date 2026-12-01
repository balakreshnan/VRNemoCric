"""Extract everything the run report needs for one run (run on the Rhea login node, standard library only).

usage: extract_run.py <agentic_dir> <run_name> <eval_name> [<eval_name of the benchmark with reasoning dropped>]
Prints one JSON document: per-step metrics, rollout batches, jobs, telemetry, benchmark results and distributions,
example episodes, per-GPU traces and per-tensor adapter changes.
"""
import json, glob, re, csv, sys, os, collections
AG, RUN, EVAL = sys.argv[1:4]; DROP = sys.argv[4] if len(sys.argv) > 4 else ""; R = AG + "/runs/" + RUN; E = AG + "/eval/" + EVAL
out = {}
# per-step metrics from the training logs (a resumed job repeats nothing: it continues after the last checkpoint)
steps = {}
for f in sorted(glob.glob(R + "/train-*.log")):
    cur = None
    for line in open(f, errors="replace"):
        m = re.search(r"=+ Step (\d+)/60 =+", line)
        if m:
            cur = int(m.group(1)); steps.setdefault(cur, {"job": os.path.basename(f)[6:-4]}); continue
        m = re.match(r"\s*• ([A-Za-z_/ ]+): ([-0-9.]+)s?\b", line)
        if m and cur:
            k = m.group(1).strip()
            if k in ("Avg Reward", "Mean Generation Length", "Total step time", "Loss", "Generation KL Error", "generation", "policy_training", "reward_calculation", "policy_and_reference_logprobs", "prepare_for_generation/total", "checkpointing", "data_processing", "advantage_calculation"):
                steps[cur][k] = float(m.group(2))
out["steps"] = [dict(step=s, **v) for s, v in sorted(steps.items()) if "Avg Reward" in v]
# episodes: batches of 256 in time order
rs = [json.loads(l) for l in open(R + "/answers.jsonl")]
rs.sort(key=lambda r: r["t"])
B = 256; batches = []
for i in range(0, len(rs) - B + 1, B):
    p = rs[i:i + B]; by = collections.defaultdict(list)
    for r in p: by[r["qtype"]].append(r["correct"])
    batches.append({"i": i // B + 1, "t": p[0]["t"], "acc": round(sum(r["correct"] for r in p) / B, 4), "calls": round(sum(r["tool_calls"] for r in p) / B, 3),
                    "tok": round(sum(r["out_tokens"] or 0 for r in p) / B, 1), "reward": round(sum(r["reward"] for r in p) / B, 4),
                    "errs": round(sum(r["tool_errors"] for r in p) / B, 4), "calls_dist": dict(collections.Counter(min(r["tool_calls"], 6) for r in p)),
                    "by": {q: round(sum(v) / len(v), 3) for q, v in by.items()}})
out["batches"] = batches; out["episodes_logged"] = len(rs)
out["jobs"] = [l.split() for l in open(R + "/jobs.tsv")]
out["tel_summary"] = json.load(open(R + "/telemetry.summary.json"))["windows"]["training"]
out["tel_ts"] = [r for r in csv.DictReader(open(R + "/telemetry.timeseries.csv"))]
out["eval"] = {"replay": json.load(open(E + "/results.json"))}
if DROP:
    out["eval"]["drop"] = json.load(open(AG + "/eval/" + DROP + "/results.json"))
out["eval_tel"] = json.load(open(E + "/telemetry.summary.json"))["windows"]
out["dataset"] = json.load(open(AG + "/data/hf/stats.json"))
out["merge"] = {k: v for k, v in json.load(open(R + "/merged/merge_report.json")).items() if k != "tensors"}
# one task where the base model fails and the tuned model succeeds, with both trajectories
bs = {(r["qid"], r["rep"]): r for r in map(json.loads, open(E + "/base.jsonl"))}
ts = {(r["qid"], r["rep"]): r for r in map(json.loads, open(E + "/tuned.jsonl"))}
tasks = {json.loads(l)["qid"]: json.loads(l) for l in open(AG + "/data/gym/validation.jsonl")}
ex = []
for want in ("projection", "required_rate", "phase_rate"):
    for k, b in bs.items():
        t = ts.get(k)
        if b["qtype"] == want and b["finished"] and not b["correct"] and t and t["correct"]:
            pick = lambda r: {x: r[x] for x in ("calls", "pred", "gold", "completion_tokens", "turns", "seconds", "answer_tail", "correct")}
            ex.append({"qid": k[0], "qtype": want, "question": tasks[k[0]]["responses_create_params"]["input"][1]["content"], "base": pick(b), "tuned": pick(t)}); break
out["examples"] = ex
X = {}
# per-GPU 30 s buckets aligned with the published time series
ts = [int(r["unix_time"]) for r in csv.DictReader(open(R + "/telemetry.timeseries.csv"))]
t0, B = ts[0], 30.0
acc = collections.defaultdict(lambda: [[0.0, 0] for _ in range(16)])   # bucket -> gpu*4 + metric
for f in glob.glob(R + "/telemetry/*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if "gpu" not in r: continue
        b = int((r["t"] - t0) // B)
        for g in r["gpu"]:
            for m, k in enumerate(("util", "power_w", "mem_used", "temp_c")):
                if g[k] is not None:
                    c = acc[b][g["i"] * 4 + m]; c[0] += g[k]; c[1] += 1
names = ("util", "power", "mem", "temp")
X["gpu_ts"] = {n: [[(round(acc[b][g * 4 + m][0] / acc[b][g * 4 + m][1] / (1024 if n == "mem" else 1), 1) if b in acc and acc[b][g * 4 + m][1] else None) for b in range(len(ts))] for g in range(4)] for m, n in enumerate(names)}
# benchmark distributions
def hist(vals, edges):
    h = [0] * (len(edges)); 
    for v in vals:
        i = 0
        while i < len(edges) - 1 and v >= edges[i + 1]: i += 1
        h[i] += 1
    return h
tok_e = [0, 100, 200, 300, 400, 600, 800, 1200, 1600, 2400, 3200]; sec_e = [0, 2, 4, 6, 8, 12, 16, 24, 32, 48]
bench = {"tok_edges": tok_e, "sec_edges": sec_e}
for tag in ("base", "tuned"):
    rs = [json.loads(l) for l in open(f"{E}/{tag}.jsonl")]
    by = collections.defaultdict(list)
    for r in rs: by[r["qid"]].append(r["correct"])
    seqs = collections.Counter(" → ".join(c["name"] for c in r["calls"]) or "(no tool call)" for r in rs)
    qt = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rs:
        q = qt[r["qtype"]]; q[0] += 1; q[1] += any(c["name"] == "calculate" for c in r["calls"]); q[2] += r["correct"]; q[3] += r["n_calls"]
    wrong = [r for r in rs if not r["correct"]]
    bench[tag] = {"tok": hist([r["completion_tokens"] for r in rs], tok_e), "sec": hist([r["seconds"] for r in rs], sec_e),
                  "turns": dict(collections.Counter(r["turns"] for r in rs)), "passk": dict(collections.Counter(sum(v) for v in by.values())),
                  "seqs": seqs.most_common(8), "seq_correct": {s: round(sum(r["correct"] for r in rs if (" → ".join(c["name"] for c in r["calls"]) or "(no tool call)") == s) / n, 4) for s, n in seqs.most_common(8)},
                  "calc": {q: {"n": v[0], "calc": round(v[1] / v[0], 4), "acc": round(v[2] / v[0], 4), "calls": round(v[3] / v[0], 3)} for q, v in sorted(qt.items())},
                  "fail": {"wrong_number": sum(r["pred"] is not None for r in wrong), "no_answer_line": sum(r["finished"] and r["pred"] is None for r in wrong), "unfinished": sum(not r["finished"] for r in wrong), "total": len(wrong)},
                  "wrong_examples": [{"qid": r["qid"], "qtype": r["qtype"], "gold": r["gold"], "pred": r["pred"], "calls": [c["name"] for c in r["calls"]], "expr": next((c["args"].get("expression") for c in r["calls"] if c["name"] == "calculate" and c["args"]), None)} for r in wrong[:10]],
                  "tool_errors": sum(r["tool_errors"] for r in rs), "n": len(rs)}
X["bench"] = bench
# adapter change per tensor
X["merge_tensors"] = [[t["tensor"], t["rel_change"]] for t in json.load(open(R + "/merged/merge_report.json"))["tensors"]]
out["x"] = X
json.dump(out, sys.stdout, separators=(",", ":"))
