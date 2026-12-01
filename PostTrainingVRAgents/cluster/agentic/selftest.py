#!/usr/bin/env python3
"""Checks of scorebook.py and taskgen.py on a hand-made match. Standard library only; exits non-zero on failure."""
import json

import scorebook as S
import taskgen as T

m = {"match_id": 7, "date": "2020-01-02", "venue": "Test Ground", "bat_first": "Alpha", "bat_second": "Beta"}
ds = []
for inn, per_ball in ((1, 1.5), (2, 1.25)):
    for b in range(1, 121):
        ds.append({"match_id": 7, "innings": inn, "balls_bowled": b, "runs": int(b * per_ball), "wickets": b // 30,
                   "target": 181 if inn == 2 else None, "striker": "A Batter", "striker_runs": max(1, b // 3),
                   "striker_balls": max(1, b // 2), "bowler": "B Bowler", "row_index": inn * 1000 + b})
book = S.Scorebook([m], ds)

assert S.parse_overs("14.3") == 87 and S.overs_str(87) == "14.3" and S.parse_overs("20") == 120
for bad in ("14.6", "abc", "1.2.3"):
    try:
        S.parse_overs(bad)
        raise SystemExit(f"parse_overs accepted {bad}")
    except ValueError:
        pass
assert S.calculate("round((181 - 108) * 6 / 33, 2)") == 13.27 and S.calculate("ceil(7 / 2)") == 4 and S.calculate("2 ** 10") == 1024
for bad in ("__import__('os')", "a + 1", "9 ** 999", "open('x')"):
    try:
        S.calculate(bad)
        raise SystemExit(f"calculate accepted {bad}")
    except (ValueError, SyntaxError):
        pass
assert book.call("find_match", {"team_a": "beta", "team_b": "ALPHA", "date": "2020-01-02"})["match_id"] == 7
assert "error" in book.call("find_match", {"team_a": "Beta", "team_b": "Gamma", "date": "2020-01-02"})
assert book.call("get_score", {"match_id": "7", "innings": 2, "overs": "14.3"})["runs"] == int(87 * 1.25)
assert "error" in book.call("get_score", {"match_id": 7, "innings": 3, "overs": "14.3"})
assert "error" in book.call("get_score", {"match_id": 8, "innings": 1, "overs": "14.3"})
assert "error" in book.call("nope", {}) and "error" in book.call("calculate", {"expression": None})
assert S.parse_answer("x\nFinal answer: 1,234.50\nFinal answer: **7.25**") == 7.25 and S.parse_answer("no") is None
assert S.is_correct(7.26, 7.25, "rate") and not S.is_correct(7.3, 7.25, "rate") and not S.is_correct(8.0, 7, "int")
assert S.round_half_up(2.5) == 3 and S.round_half_up(3.49) == 3

assert T.match_from_source({"match_id": 7, "date": "2020-01-02 00:00:00", "venue": "V", "bat_first": "A", "bat_second": "B"})["date"] == "2020-01-02"
assert book.call("find_match", {"team_a": "Alpha", "team_b": "Beta", "date": "2020-01-02 00:00:00"})["match_id"] == 7
tasks, st = T.tasks_for_match(m, ds, "train", 4, seed=1)
kinds = {t["qtype"] for t in tasks}
assert kinds == set(S.QTYPES), f"missing task types: {set(S.QTYPES) - kinds}"
assert st["trace_mismatch"] == 0, st
assert len({t["id"] for t in tasks}) == len(tasks)
for t in tasks:
    msgs = json.loads(t["messages"])
    assert S.is_correct(S.parse_answer(msgs[-1]["content"]), t["gold"], t["answer_kind"]), t["id"]
    row = T.gym_row(t, "agent")
    assert row["responses_create_params"]["tools"][0]["name"] == "find_match" and row["gold"] == t["gold"]
# a deliberately wrong reference must be caught: the gold of a tampered task no longer matches its trace
t = dict(tasks[0])
assert not S.is_correct(S.parse_answer(json.loads(t["messages"])[-1]["content"]), t["gold"] + 5, t["answer_kind"])
# inconsistent innings are dropped
bad = [dict(d) for d in ds]
bad[50]["runs"] = 0
assert all(d["innings"] == 2 for d in T.consistent(bad))
print(f"selftest OK: {len(tasks)} tasks over {len(kinds)} types; sample: {tasks[0]['question'].splitlines()[-1]} -> {tasks[0]['gold']}")
