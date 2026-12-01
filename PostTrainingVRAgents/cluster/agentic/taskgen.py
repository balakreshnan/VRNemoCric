"""Turn the deliveries of one match into agentic tasks with reference tool traces. Standard library only.

Used by the NeMo Curator pipeline (curate.py): one call of tasks_for_match per match.
"""
import json
import random

from scorebook import MULTI_POINT, QTYPES, SYSTEM_PROMPT, TOOLS, Scorebook, is_correct, make_task, parse_answer, reference_trace

MIN_BALLS, MAX_BALLS = 12, 108      # points between 2.0 and 18.0 overs, as in the source dataset
MIN_SPAN = 12                       # a phase covers at least 2 overs


def delivery_from_source(src):
    """Source record of one question row -> delivery state, or None if it cannot be used as a scorebook entry."""
    try:
        if int(src.get("valid_ball", 1)) != 1 or src.get("rain_revised_match"):
            return None
        balls = 120 - int(src["balls_remaining"])
        if not 1 <= balls <= 120:
            return None
        return {"match_id": int(src["match_id"]), "innings": int(src["innings"]), "balls_bowled": balls,
                "runs": int(src["innings_runs"]), "wickets": int(src["innings_wickets"]),
                "target": int(src["target_score"]) if src.get("target_score") is not None else None,
                "striker": str(src["batter"]), "striker_runs": int(src["batter_runs"]),
                "striker_balls": int(src["batter_balls_faced"]), "bowler": str(src["bowler"]),
                "row_index": int(src["row_index"])}
    except (KeyError, TypeError, ValueError):
        return None


def match_from_source(src):
    # the JSON reader may have turned the date string into a timestamp: keep YYYY-MM-DD only
    return {"match_id": int(src["match_id"]), "date": str(src["date"])[:10], "venue": str(src["venue"]),
            "bat_first": str(src["bat_first"]), "bat_second": str(src["bat_second"])}


def consistent(deliveries):
    """Keep an innings only if runs and wickets never decrease as balls go up (guards against bad source rows)."""
    out = []
    for inn in (1, 2):
        ds = sorted((d for d in deliveries if d["innings"] == inn), key=lambda d: d["balls_bowled"])
        ok = all(b["runs"] >= a["runs"] and b["wickets"] >= a["wickets"] for a, b in zip(ds, ds[1:]))
        if ok:
            out += ds
    return out


def tasks_for_match(match, deliveries, split, per_type, seed=0):
    """Up to per_type tasks of every type for one match. Returns (tasks, stats).

    Every task carries: the NeMo Gym request (system + user message, tools), the verification fields (gold,
    answer_kind), and a reference trace whose final answer has been checked against gold with the same checker
    the environment uses.
    """
    rng = random.Random(seed * 1_000_003 + int(match["match_id"]))
    ds = consistent(deliveries)
    book = Scorebook([match], ds)
    by_inn = {inn: [d for d in ds if d["innings"] == inn and MIN_BALLS <= d["balls_bowled"] <= MAX_BALLS] for inn in (1, 2)}
    points = by_inn[1] + by_inn[2]
    first_innings = {d["balls_bowled"]: d for d in by_inn[1]}
    tasks, stats, seen = [], {"candidates": 0, "trace_mismatch": 0}, set()
    for qtype in QTYPES:
        cands = []
        if qtype == "innings_compare":
            cands = [(a, first_innings[a["balls_bowled"]]) for a in by_inn[2] if a["balls_bowled"] in first_innings]
        elif qtype in MULTI_POINT and qtype != "batter_share":
            for inn in (1, 2):
                pts = by_inn[inn]
                for _ in range(per_type * 4):
                    if len(pts) < 2:
                        break
                    a, b = sorted(rng.sample(pts, 2), key=lambda d: d["balls_bowled"])
                    if b["balls_bowled"] - a["balls_bowled"] >= MIN_SPAN:
                        cands.append((a, b))
        else:
            cands = [(a, None) for a in points]
        rng.shuffle(cands)
        kept = 0
        for a, b in cands:
            if kept >= per_type:
                break
            t = make_task(qtype, match, a, b)
            stats["candidates"] += 1
            if t is None:
                continue
            tid = f"{match['match_id']}-{a['innings']}-{a['balls_bowled']}" + (f"-{b['innings']}-{b['balls_bowled']}" if b else "") + f"-{qtype}"
            if tid in seen:
                continue
            trace, n_calls = reference_trace(book, match, t)
            if not is_correct(parse_answer(trace[-1]["content"]), t["gold"], t["answer_kind"]):
                stats["trace_mismatch"] += 1     # reference solution and gold disagree: never publish such a row
                continue
            seen.add(tid)
            kept += 1
            tasks.append({
                "id": tid, "split": split, "qtype": qtype, "answer_kind": t["answer_kind"], "gold": float(t["gold"]),
                "question": t["question"], "match_id": int(match["match_id"]),
                "num_reference_tool_calls": n_calls,
                "tools": json.dumps(TOOLS),
                "messages": json.dumps(trace, ensure_ascii=False),
                "source_row_indices": json.dumps(sorted({a["row_index"]} | ({b["row_index"]} if b else set()))),
            })
    return tasks, stats


def gym_row(task, agent_name):
    """Task -> NeMo Gym / NeMo RL row (flat JSON routed with agent_ref)."""
    return {"responses_create_params": {
                "input": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task["question"]}],
                "tools": TOOLS, "parallel_tool_calls": False},
            "agent_ref": {"type": "responses_api_agents", "name": agent_name},
            "qid": task["id"], "qtype": task["qtype"], "answer_kind": task["answer_kind"], "gold": task["gold"],
            "ref_calls": task["num_reference_tool_calls"]}
