#!/usr/bin/env python
"""Write the dataset card and upload the curated dataset folder to the Hugging Face Hub as a PUBLIC dataset.

usage: push_dataset.py <hf_dir> <repo_id> [--dry-run]
<hf_dir> is <out>/hf from agentic/curate.py. HF_TOKEN comes from the environment (secrets file on Lustre).
"""
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq

hf, repo = Path(sys.argv[1]), sys.argv[2]
dry = "--dry-run" in sys.argv
stats = json.loads((hf / "stats.json").read_text())
by = stats["tasks_by_split_and_type"]
DESC = {
    "run_rate": ("1", "run rate after a given point"),
    "required_rate": ("1", "run rate a chasing side still needs"),
    "projection": ("1", "projected 20-over total at the current rate"),
    "phase_runs": ("2", "runs scored between two points of an innings"),
    "phase_rate": ("2", "run rate between two points of an innings"),
    "phase_wickets": ("2", "wickets lost between two points of an innings"),
    "innings_compare": ("2", "lead of the chasing side over the other side at the same stage (two innings)"),
    "strike_rate": ("1", "strike rate of the batter on strike"),
    "milestone": ("1", "balls the batter on strike needs for the next multiple of 50"),
    "batter_share": ("2", "share of the team's runs scored by the batter on strike"),
}
rows = "\n".join(f"| `{q}` | {DESC[q][1]} | {DESC[q][0]} | {by['train'][q]:,} | {by['test'][q]:,} | {by['benchmark'][q]:,} |" for q in by["train"])
ex = pq.read_table(next(iter(sorted((hf / "data").glob("benchmark-*.parquet"))))).slice(0, 1).to_pylist()[0]
trace = json.loads(ex["messages"])
steps = []
for m in trace[2:]:
    if m["role"] == "assistant" and m.get("tool_calls"):
        f = m["tool_calls"][0]["function"]
        steps.append(f"assistant -> {f['name']}({f['arguments']})")
    elif m["role"] == "tool":
        steps.append(f"tool      <- {m['content']}")
    else:
        steps.append("assistant: " + m["content"].replace("\n\n", " / "))
card = f"""---
license: cc0-1.0
task_categories: [question-answering, text-generation]
tags: [agents, tool-use, function-calling, reinforcement-learning, rlvr, cricket, t20, synthetic, nemo-curator, nemo-gym]
size_categories: [100K<n<1M]
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
  - split: test
    path: data/test-*.parquet
  - split: benchmark
    path: data/benchmark-*.parquet
---

# Cricket T20I scorebook agent tasks (multi-step tool use, exact answers)

**{stats['tasks_train'] + stats['tasks_test']:,} tool-use tasks** built from
[{stats['source_dataset']}](https://huggingface.co/datasets/{stats['source_dataset']}) with
[NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) ({stats['curator']}).

The source dataset asks cricket arithmetic questions with all numbers given in the prompt. Here the numbers are
removed from the question and placed behind tools: the agent has to find the match, look up the state of an innings
at one or two points, calculate, and report a number. Every answer is computed exactly from the data, so a run can be
scored without a judge model. The dataset is meant for post-training and evaluating agents with verifiable rewards.

## What is in the repository

| Path | Content |
|---|---|
| `data/train-*.parquet` | {stats['tasks_train']:,} tasks from {stats['matches_train']:,} matches |
| `data/test-*.parquet` | {stats['tasks_test']:,} tasks from {stats['matches_test']:,} other matches (no match is in both splits) |
| `data/benchmark-*.parquet` | {stats['tasks_benchmark']:,} test tasks, {stats['settings']['benchmark_per_type']} per task type (subset of `test`) |
| `scorebook/matches.jsonl` | {stats['matches_in_scorebook']:,} matches: id, date, venue, team batting first, team batting second |
| `scorebook/deliveries.jsonl` | {stats['deliveries_in_scorebook']:,} innings states, one per legal delivery |
| `scorebook.py` | the four tools, the task builders and the answer checker (Python standard library only) |
| `stats.json` | counts from every pipeline stage |

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `find_match` | `team_a`, `team_b`, `date` | `match_id`, venue, which team batted first and second |
| `get_score` | `match_id`, `innings`, `overs` | runs, wickets, balls bowled, balls remaining, target (second innings) |
| `get_batter` | `match_id`, `innings`, `overs` | batter on strike, that batter's runs and balls faced, bowler |
| `calculate` | `expression` | value of an arithmetic expression |

A point in an innings is written `overs.balls` (`14.3` = 14 overs and 3 balls). A lookup returns the state right after
the legal delivery that completed that point. Tool errors come back as `{{"error": "..."}}`.

## Task types

| Type | Question | Score/batter lookups in the reference solution | train | test | benchmark |
|---|---|---|---|---|---|
{rows}

Every reference solution is: `find_match`, then the lookups, then one `calculate` call, then the answer
({stats['reference_tool_calls_mean']} tool calls on average).

## Columns

| Column | Meaning |
|---|---|
| `id` | `<match_id>-<innings>-<balls>[-<innings>-<balls>]-<type>` |
| `split`, `qtype`, `match_id` | split, task type, match |
| `question` | user message |
| `gold`, `answer_kind` | exact answer; `rate` answers are accepted within 0.011, `int` answers must match |
| `tools` | JSON string: the four tool definitions (OpenAI Responses format) |
| `messages` | JSON string: reference conversation (system, user, assistant tool calls, tool results, final answer) |
| `num_reference_tool_calls` | tool calls in the reference conversation |
| `source_row_indices` | JSON string: row numbers in `Valarmathy/CricketData` that the task uses |

## Example

```
{ex['question']}
```

Reference solution (answer {ex['gold']:g}):

```
{chr(10).join(steps)}
```

## How it was built

1. **Extract** - the `source` record of every question row becomes one scorebook entry (state after a delivery).
   Rows for wides and no-balls and rain-revised matches are dropped: {stats.get('question_rows', 0):,} question rows,
   {stats.get('rows_unusable', 0):,} unusable, {stats.get('rows_same_delivery', 0):,} repeats of a delivery already seen.
2. **Clean** - exact de-duplication per match, innings and ball ({stats.get('dedup_removed', 0):,} removed); rows with
   impossible values ({stats.get('rows_impossible', 0):,}) and innings whose score ever decreases
   ({stats.get('innings_inconsistent', 0):,}) are dropped.
3. **Exclude double-headers** - {stats.get('matches_same_teams_same_day_excluded', 0)} matches share both teams and the date with
   another match (same venue too), so a question could not say which one is meant. They stay in the scorebook, but no
   task is built on them.
4. **Generate** - per match, up to {stats['settings']['train_per_type']} tasks of each type for training matches and
   {stats['settings']['test_per_type']} for test matches, at points between 2.0 and 18.0 overs; two-point tasks span
   at least 2 overs.
5. **Validate** - the reference conversation of every task is replayed through the scorebook and its final answer is
   checked against the gold answer with the dataset's own checker ({stats.get('trace_mismatch', 0):,} mismatches and
   {stats.get('tasks_invalid', 0):,} malformed tasks were dropped; {stats.get('tasks_valid', 0):,} kept).

The train/test split follows the source dataset: a match that has any test row is a test match.

## Use

```python
import json
from datasets import load_dataset
ds = load_dataset("{repo}", split="benchmark")
row = ds[0]
tools, reference = json.loads(row["tools"]), json.loads(row["messages"])
```

To run an agent, download `scorebook.py` and the `scorebook/` folder:

```python
import json, scorebook as S
book = S.Scorebook(map(json.loads, open("scorebook/matches.jsonl")), map(json.loads, open("scorebook/deliveries.jsonl")))
result = book.call("get_score", {{"match_id": 1001349, "innings": 1, "overs": "14.3"}})
ok = S.is_correct(S.parse_answer("Final answer: 7.25"), 7.25, "rate")
```

## Versions

- 2026-12-01, second upload: tasks on same-day double-headers removed (they were ambiguous; 1.9% of the first upload).

## Limits

- The reference conversations are produced by a program, not by a model. They show one valid tool sequence without
  reasoning text.
- All tasks are arithmetic over scorebook lookups in one domain. Results here say little about open-ended agent work.
- Numbers come from `Valarmathy/CricketData` as they are; they were checked for internal consistency, not against
  official scorecards.

## Licence

CC0-1.0, the same as the source data.
"""
(hf / "README.md").write_text(card, encoding="utf-8")
files = sorted(str(p.relative_to(hf)) for p in hf.rglob("*") if p.is_file())
print(f"card written; {len(files)} files, {sum((hf / f).stat().st_size for f in files) / 1e6:.1f} MB: {files}")
if dry:
    print(card[:3000])
    sys.exit(0)
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
api.upload_folder(folder_path=str(hf), repo_id=repo, repo_type="dataset", commit_message="Agentic cricket scorebook tasks built with NeMo Curator")
info = api.dataset_info(repo)
print(f"uploaded to https://huggingface.co/datasets/{repo} (private={info.private}, files={len(info.siblings)})")
