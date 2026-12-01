#!/usr/bin/env python3
"""Evaluate a served model on the cricket scorebook agent task. Standard library only.

The model is served by SGLang (OpenAI-compatible chat completions with tool calls). For every task this client runs
the agent loop: send the conversation with the tool definitions, execute the tool calls the model makes against the
scorebook (same scorebook.py as the dataset and the training environment), append the results, repeat until the
model answers without a tool call, then score the 'Final answer:' line with the dataset's checker.

usage: agent_eval.py --url http://127.0.0.1:30000/v1 --model base --tasks gym/validation.jsonl
                     --scorebook hf/scorebook --out base.jsonl [--repeats 4] [--concurrency 64] [--limit N]
Writes one JSON line per episode to --out and a summary to <out>.summary.json.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agentic"))
import scorebook as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--tasks", required=True)
ap.add_argument("--scorebook", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repeats", type=int, default=4)
ap.add_argument("--concurrency", type=int, default=64)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-steps", type=int, default=8)          # model turns per episode, as in the training environment
ap.add_argument("--max-tokens", type=int, default=4096)      # output tokens per model turn
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--drop-reasoning", action="store_true", help="do not send earlier reasoning back with the conversation (the client's first behaviour; training replays it)")
ap.add_argument("--qtypes", default="", help="comma-separated task types to keep")
ap.add_argument("--no-tools", action="store_true", help="control: do not offer the tools (shows the task needs them)")
a = ap.parse_args()

sb = Path(a.scorebook)
book = S.Scorebook([json.loads(x) for x in open(sb / "matches.jsonl", encoding="utf-8")],
                   [json.loads(x) for x in open(sb / "deliveries.jsonl", encoding="utf-8")])
tasks = [json.loads(x) for x in open(a.tasks, encoding="utf-8")]
if a.qtypes:
    tasks = [t for t in tasks if t["qtype"] in a.qtypes.split(",")]
if a.limit:
    tasks = tasks[:a.limit]
TOOLS = S.chat_tools()
url = a.url.rstrip("/") + "/chat/completions"


def chat(messages):
    body = {"model": a.model, "messages": messages, "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p}
    if not a.no_tools:
        body.update(tools=TOOLS, tool_choice="auto")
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
    task, rep = job
    msgs = list(task["responses_create_params"]["input"])
    rec = {"qid": task["qid"], "rep": rep, "qtype": task["qtype"], "gold": task["gold"], "ref_calls": task.get("ref_calls", 0),
           "calls": [], "tool_errors": 0, "bad_arguments": 0, "completion_tokens": 0, "prompt_tokens": 0, "reasoning_tokens": 0,
           "turns": 0, "finish_reasons": [], "finished": False, "raw_tool_markup": False, "error": None}
    t0 = time.time()
    text = reasoning = ""
    try:
        for _ in range(a.max_steps):
            resp = chat(msgs)
            ch = resp["choices"][0]
            m = ch["message"]
            u = resp.get("usage") or {}
            rec["turns"] += 1
            rec["completion_tokens"] += u.get("completion_tokens") or 0
            rec["prompt_tokens"] += u.get("prompt_tokens") or 0
            rec["reasoning_tokens"] += ((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            text = m.get("content") or ""
            reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
            rec["finish_reasons"].append(ch.get("finish_reason"))
            calls = m.get("tool_calls") or []
            if "<tool_call>" in text or "</tool_call>" in text:
                rec["raw_tool_markup"] = True          # the server did not turn the call into a structured tool call
            if ch.get("finish_reason") == "length":
                break
            if not calls:
                rec["finished"] = True
                break
            turn = {"role": "assistant", "content": text, "tool_calls": calls}
            if reasoning and not a.drop_reasoning:      # as in training: NeMo Gym replays the reasoning of earlier turns
                turn["reasoning_content"] = reasoning
            msgs.append(turn)
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                    if not isinstance(args, dict):
                        raise ValueError
                    result = book.call(name, args)
                except ValueError:
                    args, result = None, {"error": "arguments are not a JSON object"}
                    rec["bad_arguments"] += 1
                rec["tool_errors"] += int("error" in result)
                rec["calls"].append({"name": name, "args": args, "error": result.get("error")})
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "name": name, "content": json.dumps(result)})
    except Exception as e:  # noqa: BLE001
        rec["error"] = str(e)[:300]
    rec["seconds"] = round(time.time() - t0, 2)
    rec["pred"] = S.parse_answer(text) if rec["finished"] else None
    rec["correct"] = bool(rec["finished"] and S.is_correct(rec["pred"], task["gold"], task["answer_kind"]))
    rec["n_calls"] = len(rec["calls"])
    rec["extra_calls"] = max(0, rec["n_calls"] - rec["ref_calls"])
    rec["answer_tail"] = text[-300:]
    # diagnostics: what the reasoning parser split off in the last turn, and whether the answer is in there
    rec["reasoning_tail"] = reasoning[-400:]
    rec["reasoning_chars"] = len(reasoning)
    rec["pred_in_reasoning"] = S.parse_answer(reasoning)
    rec["correct_in_reasoning"] = bool(S.is_correct(rec["pred_in_reasoning"], task["gold"], task["answer_kind"]))
    # A finished reply whose visible text is empty: the server filed the whole reply as reasoning (no closing marker).
    rec["empty_final"] = bool(rec["finished"] and not text.strip())
    rec["correct_incl_reasoning"] = bool(rec["correct"] or (rec["empty_final"] and rec["correct_in_reasoning"]))
    return rec


jobs = [(t, r) for r in range(a.repeats) for t in tasks]
print(f"{len(tasks)} tasks x {a.repeats} = {len(jobs)} episodes, concurrency {a.concurrency}, model {a.model}", flush=True)
t_start = time.time()
recs = []
with ThreadPoolExecutor(a.concurrency) as pool, open(a.out, "w", encoding="utf-8") as f:
    for i, rec in enumerate(pool.map(episode, jobs), 1):
        recs.append(rec)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 200 == 0:
            print(f"  {i}/{len(jobs)} episodes, accuracy so far {sum(r['correct'] for r in recs) / i:.4f}, {time.time() - t_start:.0f} s", flush=True)
wall = time.time() - t_start


def summarise(rs):
    n = len(rs)
    mean = lambda k: round(sum(r[k] for r in rs) / n, 3)  # noqa: E731
    by_q = defaultdict(list)
    for r in rs:
        by_q[r["qid"]].append(r["correct"])
    return {"episodes": n, "accuracy": round(sum(r["correct"] for r in rs) / n, 4),
            "accuracy_incl_reasoning": round(sum(r["correct_incl_reasoning"] for r in rs) / n, 4),
            "empty_final_rate": round(sum(r["empty_final"] for r in rs) / n, 4),
            "pass_at_k": round(sum(any(v) for v in by_q.values()) / len(by_q), 4),
            "all_k_correct": round(sum(all(v) for v in by_q.values()) / len(by_q), 4),
            "finished_rate": mean("finished"), "mean_tool_calls": mean("n_calls"), "mean_extra_calls": mean("extra_calls"),
            "tool_error_rate": round(sum(r["tool_errors"] for r in rs) / max(1, sum(r["n_calls"] for r in rs)), 4),
            "episodes_with_tool_error": mean("tool_errors") if False else round(sum(r["tool_errors"] > 0 for r in rs) / n, 4),
            "no_tool_call_rate": round(sum(r["n_calls"] == 0 for r in rs) / n, 4),
            "raw_tool_markup_rate": round(sum(r["raw_tool_markup"] for r in rs) / n, 4),
            "request_error_rate": round(sum(r["error"] is not None for r in rs) / n, 4),
            "mean_turns": mean("turns"), "mean_completion_tokens": mean("completion_tokens"),
            "mean_prompt_tokens": mean("prompt_tokens"), "mean_seconds": mean("seconds")}


summary = {"model": a.model, "tasks": len(tasks), "repeats": a.repeats, "concurrency": a.concurrency, "tools_offered": not a.no_tools, "reasoning_replayed": not a.drop_reasoning,
           "wall_seconds": round(wall, 1), "start": round(t_start, 1), "end": round(t_start + wall, 1),
           "completion_tokens_per_second": round(sum(r["completion_tokens"] for r in recs) / wall, 1),
           "episodes_per_second": round(len(recs) / wall, 3),
           "overall": summarise(recs), "by_type": {q: summarise([r for r in recs if r["qtype"] == q]) for q in sorted({r["qtype"] for r in recs})}}
Path(a.out + ".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
o = summary["overall"]
print(f"RESULT {a.model}: accuracy {o['accuracy']:.4f}, pass@k {o['pass_at_k']:.4f}, finished {o['finished_rate']}, tool calls {o['mean_tool_calls']} "
      f"(extra {o['mean_extra_calls']}), tool-error rate {o['tool_error_rate']}, completion tokens {o['mean_completion_tokens']}, "
      f"{summary['completion_tokens_per_second']} tok/s, wall {wall:.0f} s")
for q, s in summary["by_type"].items():
    print(f"  {q:16s} accuracy {s['accuracy']:.4f}  calls {s['mean_tool_calls']:.2f}  tokens {s['mean_completion_tokens']:.0f}")
