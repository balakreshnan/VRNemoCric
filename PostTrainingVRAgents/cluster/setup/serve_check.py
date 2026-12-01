#!/usr/bin/env python3
"""Two requests against an OpenAI-compatible server: a plain chat and a tool call. Standard library only.

usage: serve_check.py <base_url> <model>
"""
import json
import sys
import time
import urllib.request

base, model = sys.argv[1].rstrip("/"), sys.argv[2]


def post(path, body, timeout=600):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t


TOOLS = [{"type": "function", "function": {
    "name": "get_score", "description": "Score of a T20 innings after a given number of overs.",
    "parameters": {"type": "object", "properties": {
        "match_id": {"type": "integer"}, "innings": {"type": "integer", "enum": [1, 2]},
        "overs": {"type": "string", "description": "overs.balls, for example 14.3"}},
        "required": ["match_id", "innings", "overs"]}}}]

for name, body in (
    ("chat", {"model": model, "max_tokens": 600, "temperature": 0.0,
              "messages": [{"role": "user", "content": "A team is 96/2 after 12.0 overs. What is the run rate? Answer with 'Final answer: <number>'."}]}),
    ("tool", {"model": model, "max_tokens": 800, "temperature": 0.0, "tools": TOOLS, "tool_choice": "auto",
              "messages": [{"role": "system", "content": "You are a cricket analyst with access to a scorebook. Use the tools to look up facts."},
                           {"role": "user", "content": "In match 1001349, how many runs had the side batting first scored after 14.3 overs?"}]}),
):
    try:
        resp, dt = post("/chat/completions", body)
        msg = resp["choices"][0]["message"]
        u = resp.get("usage", {})
        print(f"--- {name}: {dt:.1f} s, completion tokens {u.get('completion_tokens')}, finish {resp['choices'][0].get('finish_reason')}")
        print("content:", (msg.get("content") or "")[:300].replace("\n", " | "))
        print("reasoning:", (msg.get("reasoning_content") or msg.get("reasoning") or "")[:200].replace("\n", " | "))
        print("tool_calls:", json.dumps(msg.get("tool_calls"))[:400])
        if name == "tool":
            ok = bool(msg.get("tool_calls")) and msg["tool_calls"][0]["function"]["name"] == "get_score"
            print("RESULT tool call parsed:", "PASS" if ok else "FAIL")
    except Exception as e:  # noqa: BLE001
        body_txt = e.read().decode()[:400] if hasattr(e, "read") else ""
        print(f"--- {name}: FAIL {type(e).__name__} {e} {body_txt}")

# Responses API (NeMo Gym agents use it when the server offers it)
try:
    resp, dt = post("/responses", {"model": model, "input": "Say OK.", "max_output_tokens": 50})
    print("--- responses API: available;", str(resp.get("output"))[:200])
except Exception as e:  # noqa: BLE001
    print("--- responses API: not available:", type(e).__name__, str(e)[:120])
