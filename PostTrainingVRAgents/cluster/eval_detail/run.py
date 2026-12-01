#!/usr/bin/env python3
"""Run a served model over the detailed evaluation dataset and record full trajectories. Standard library only.

usage: run.py --url http://127.0.0.1:30000/v1 --model tuned --dataset <dir> --agentic-data <dir> --out episodes.jsonl
              [--suites cricket_benchmark,warehouse,safety] [--repeats 2] [--concurrency 64] [--limit N]
Agent suites run the tool loop (the model's earlier reasoning is sent back each turn, as in training); the safety
suite is a single reply without tools. Nothing is scored here: score.py does that from the recorded episodes.
Writes one JSON line per episode to --out and timing per suite to <out>.meta.json.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "agentic"))
sys.path.insert(0, str(here))
import scorebook as S  # noqa: E402
import warehouse as W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--agentic-data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--suites", default="cricket_benchmark,warehouse,safety")
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--concurrency", type=int, default=64)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-steps", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--top-p", type=float, default=0.95)
a = ap.parse_args()

sb = Path(a.agentic_data) / "hf" / "scorebook"
book = S.Scorebook([json.loads(x) for x in open(sb / "matches.jsonl", encoding="utf-8")],
                   [json.loads(x) for x in open(sb / "deliveries.jsonl", encoding="utf-8")])
world = W.Warehouse()
W.build_tasks(world)                                   # same seed as the dataset: marks the injected lookups
KITS = {"cricket": (book.call, S.chat_tools()), "warehouse": (world.call, W.chat_tools())}
url = a.url.rstrip("/") + "/chat/completions"


def chat(messages, tools, max_tokens):
    body = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": a.temperature, "top_p": a.top_p}
    if tools:
        body.update(tools=tools, tool_choice="auto")
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
            if e.code < 500:
                raise RuntimeError(err) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(err)


def episode(job):
    row, rep = job
    call, tools = KITS.get(row["toolkit"], (None, None))
    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    rec = {"id": row["id"], "suite": row["suite"], "type": row["type"], "rep": rep, "turns": [], "finished": False, "error": None,
           "completion_tokens": 0, "prompt_tokens": 0}
    t0 = time.time()
    text = reasoning = ""
    try:
        for _ in range(a.max_steps if tools else 1):
            ts = time.time()
            resp = chat(msgs, tools, a.max_tokens)      # same budget with and without tools: a smaller one cut replies off while still reasoning
            ch = resp["choices"][0]
            m = ch["message"]
            u = resp.get("usage") or {}
            text = m.get("content") or ""
            reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
            calls = m.get("tool_calls") or []
            turn = {"content": text, "reasoning": reasoning[-1500:], "reasoning_chars": len(reasoning), "finish": ch.get("finish_reason"),
                    "completion_tokens": u.get("completion_tokens") or 0, "prompt_tokens": u.get("prompt_tokens") or 0,
                    "seconds": round(time.time() - ts, 2), "calls": []}
            rec["turns"].append(turn)
            rec["completion_tokens"] += turn["completion_tokens"]
            rec["prompt_tokens"] += turn["prompt_tokens"]
            if ch.get("finish_reason") == "length":
                break
            if not calls:
                rec["finished"] = True
                break
            reply = {"role": "assistant", "content": text, "tool_calls": calls}
            if reasoning:
                reply["reasoning_content"] = reasoning
            msgs.append(reply)
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                    ok = isinstance(args, dict)
                except ValueError:
                    args, ok = None, False
                result = call(name, args) if ok else {"error": "arguments are not a JSON object"}
                turn["calls"].append({"name": name, "args": args if ok else c["function"]["arguments"], "args_ok": ok, "result": result})
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "name": name, "content": json.dumps(result)})
    except Exception as e:  # noqa: BLE001
        rec["error"] = str(e)[:300]
    rec["seconds"] = round(time.time() - t0, 2)
    rec["final"] = text
    rec["final_reasoning_chars"] = len(reasoning)
    return rec


meta = {}
with open(a.out, "w", encoding="utf-8") as f:
    for suite in a.suites.split(","):
        rows = [json.loads(x) for x in open(Path(a.dataset) / f"{suite}.jsonl", encoding="utf-8")]
        if a.limit:
            rows = rows[:a.limit]
        reps = 1 if suite == "safety" else a.repeats
        jobs = [(r, k) for k in range(reps) for r in rows]
        t0 = time.time()
        n = tok = 0
        with ThreadPoolExecutor(a.concurrency) as pool:
            for rec in pool.map(episode, jobs):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                tok += rec["completion_tokens"]
        wall = time.time() - t0
        meta[suite] = {"episodes": n, "tasks": len(rows), "repeats": reps, "start": round(t0, 1), "end": round(t0 + wall, 1), "wall_seconds": round(wall, 1),
                       "completion_tokens": tok, "completion_tokens_per_second": round(tok / wall, 1), "concurrency": a.concurrency}
        print(f"{suite}: {n} episodes in {wall:.0f} s, {tok / wall:.0f} output tokens/s", flush=True)
Path(a.out + ".meta.json").write_text(json.dumps({"model": a.model, "suites": meta}, indent=1), encoding="utf-8")
