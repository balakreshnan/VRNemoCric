#!/usr/bin/env python
"""Build the agentic cricket tool-use dataset from Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full with NeMo Curator.

usage: curate.py <source_dataset_dir> <out_dir>
Env: TRAIN_PER_TYPE (6), TEST_PER_TYPE (3) tasks per task type and match; BENCHMARK_PER_TYPE (60); SEED (0); LIMIT_FILES.

Three NeMo Curator pipelines (stages in curator_stages.py), run on one node with the Xenna executor:
  1 extract   JsonlReader (question rows) -> ExtractDeliveries
  2 clean     whole-match batches -> DedupDeliveries -> ConsistencyFilter              = the scorebook
  3 generate  whole-match batches -> GenerateTasks -> ValidateTasks                    = the tasks
  4 write     ParquetWriter / JsonlWriter
Between 1 and 2 the driver regroups rows so that one batch holds whole matches (a match must be seen in one piece
to de-duplicate it and to build questions that span two points of an innings).

Output (<out_dir>):
  hf/                      what is uploaded to the Hugging Face dataset repo
    data/train-*.parquet, data/test-*.parquet, data/benchmark-*.parquet
    scorebook/matches.jsonl, scorebook/deliveries.jsonl, scorebook.py, stats.json
  gym/train.jsonl, gym/validation.jsonl     NeMo Gym rows for NeMo RL (validation = the 600-question benchmark)
"""
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.text.io.reader import JsonlReader
from nemo_curator.stages.text.io.writer import JsonlWriter, ParquetWriter
from nemo_curator.tasks import DocumentBatch

import curator_stages as cs
import taskgen
from scorebook import QTYPES

src, out = Path(sys.argv[1]), Path(sys.argv[2])
TRAIN_PER_TYPE = int(os.environ.get("TRAIN_PER_TYPE", 6))
TEST_PER_TYPE = int(os.environ.get("TEST_PER_TYPE", 3))
BENCH_PER_TYPE = int(os.environ.get("BENCHMARK_PER_TYPE", 60))
SEED = int(os.environ.get("SEED", 0))
MATCHES_PER_BATCH = 8
AGENT = "cricket_agent_simple_agent"
t0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(name, stages, initial=None):
    p = Pipeline(name=name, description=name, stages=stages)
    res = p.run(XennaExecutor(config={"logging_interval": 30, "execution_mode": "batch"}), initial_tasks=initial) or []
    log(f"pipeline {name}: {len(res)} output batch(es), {sum(getattr(r, 'num_items', 0) for r in res)} rows")
    return res


def add_stats(total, batches):
    for b in batches:
        for k, v in b._metadata.get("stats", {}).items():
            total[k] = total.get(k, 0) + v


files = sorted(glob.glob(str(src / "data" / "train-*.jsonl"))) + sorted(glob.glob(str(src / "data" / "test-*.jsonl")))
if os.environ.get("LIMIT_FILES"):
    files = files[-int(os.environ["LIMIT_FILES"]):]
log(f"source files: {[os.path.basename(f) for f in files]}")
stats = {}

# ---- 1. extract ----
ext = run("extract", [JsonlReader(file_paths=files, files_per_partition=1, fields=["id", "split", "source"]),
                      cs.ExtractDeliveries()])
add_stats(stats, ext)
rows = pd.concat([b.to_pandas() for b in ext], ignore_index=True)
mids = sorted(rows["match_id"].unique())
log(f"{len(rows)} delivery rows from {len(mids)} matches")
group_of = {m: i // MATCHES_PER_BATCH for i, m in enumerate(mids)}
match_batches = [DocumentBatch(dataset_name="cricket", data=g.reset_index(drop=True), _metadata={"source_files": [f"matches-{i:05d}"]})
                 for i, g in rows.groupby(rows["match_id"].map(group_of), sort=True)]
del rows

# ---- 2. clean ----
clean = run("clean", [cs.DedupDeliveries(), cs.ConsistencyFilter()], match_batches)
add_stats(stats, [b for b in clean if b.num_items == 0])   # the other batches carry their counters into pipeline 3
clean = [b for b in clean if b.num_items > 0]
# Two matches between the same teams on the same day (double-headers, all at the same venue) cannot be told apart
# from the question text. They stay in the scorebook, but no task is built on them.
mdf = pd.concat([b.to_pandas()[cs.MATCH_COLS] for b in clean], ignore_index=True).drop_duplicates("match_id")
mkey = mdf.apply(lambda r: "|".join(sorted((r["bat_first"], r["bat_second"]))) + "|" + r["date"], axis=1)
ambiguous = set(mdf["match_id"][mkey.duplicated(keep=False)].astype(int))
log(f"{len(ambiguous)} matches share teams and date with another match: excluded from task generation")
gen_in = []
for b in clean:
    df = b.to_pandas()
    df = df[~df["match_id"].isin(ambiguous)].reset_index(drop=True)
    if len(df):
        gen_in.append(DocumentBatch(dataset_name=b.dataset_name, data=df, _metadata=b._metadata, _stage_perf=b._stage_perf))
    else:
        add_stats(stats, [b])

# ---- 3. generate ----
gen = run("generate", [cs.GenerateTasks(train_per_type=TRAIN_PER_TYPE, test_per_type=TEST_PER_TYPE, seed=SEED), cs.ValidateTasks()], gen_in)
add_stats(stats, gen)
tasks = pd.concat([b.to_pandas() for b in gen], ignore_index=True).sort_values("id").reset_index(drop=True)
assert tasks["id"].is_unique, "duplicate task ids"
assert not set(tasks["match_id"]) & ambiguous, "a task was built on an ambiguous match"
train = tasks[tasks["split"] == "train"].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
test = tasks[tasks["split"] == "test"].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
assert not set(train["match_id"]) & set(test["match_id"]), "a match is in both splits"
assert tasks["question"].str.contains(r" on \d{4}-\d{2}-\d{2}\.\n", regex=True).all(), "match date is not YYYY-MM-DD in every question"
bench = pd.concat([g.head(BENCH_PER_TYPE) for _, g in test.groupby("qtype", sort=True)], ignore_index=True)
bench = bench.sample(frac=1.0, random_state=SEED).reset_index(drop=True).assign(split="benchmark")
log(f"tasks: train {len(train)}, test {len(test)}, benchmark {len(bench)}")

# ---- 4. write ----
hf = out / "hf"
for d in (hf, out / "gym"):
    if d.exists():
        shutil.rmtree(d)
(hf / "scorebook").mkdir(parents=True)
(out / "gym").mkdir(parents=True)


def write(name, df, writer_cls, folder, ext_, chunk):
    if len(df) == 0:          # nothing to write (only happens in a smoke run on part of the source)
        return 0
    tmp = out / f".tmp-{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    batches = [DocumentBatch(dataset_name=name, data=df.iloc[i:i + chunk].reset_index(drop=True),
                             _metadata={"source_files": [f"{name}-{i // chunk:05d}"]}) for i in range(0, len(df), chunk)]
    written = run(f"write-{name}", [writer_cls(path=str(tmp), mode="overwrite")], batches)
    paths = sorted(p for w in written for p in w.data)
    folder.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, p in enumerate(paths):      # the writer names files by hash; give them stable names
        dst = folder / (f"{name}-{i:05d}.{ext_}" if len(paths) > 1 or ext_ == "parquet" else f"{name}.{ext_}")
        shutil.move(p, dst)
        n += 1
    shutil.rmtree(tmp, ignore_errors=True)
    return n


for name, df in (("train", train), ("test", test), ("benchmark", bench)):
    write(name, df, ParquetWriter, hf / "data", "parquet", 25000)
book = pd.concat([b.to_pandas() for b in clean], ignore_index=True).sort_values(["match_id", "innings", "balls_bowled"])
matches = book[cs.MATCH_COLS].drop_duplicates("match_id").reset_index(drop=True)
deliveries = book[cs.DELIVERY_COLS].reset_index(drop=True)
deliveries["target"] = deliveries["target"].astype("Int64")
write("matches", matches, JsonlWriter, hf / "scorebook", "jsonl", 10**9)
write("deliveries", deliveries, JsonlWriter, hf / "scorebook", "jsonl", 10**9)
shutil.copy(Path(__file__).with_name("scorebook.py"), hf / "scorebook.py")

for name, df in (("train", train), ("validation", bench)):
    with open(out / "gym" / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in df.to_dict("records"):
            f.write(json.dumps(taskgen.gym_row(r, AGENT), ensure_ascii=False) + "\n")

split_of_match = tasks.groupby("match_id")["split"].first()
stats.update({
    "source_dataset": "Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full",
    "curator": "nemo-curator " + __import__("importlib.metadata").metadata.version("nemo-curator"),
    "matches_same_teams_same_day_excluded": len(ambiguous),
    "matches_in_scorebook": int(len(matches)), "deliveries_in_scorebook": int(len(deliveries)),
    "matches_train": int((split_of_match == "train").sum()), "matches_test": int((split_of_match == "test").sum()),
    "tasks_train": int(len(train)), "tasks_test": int(len(test)), "tasks_benchmark": int(len(bench)),
    "tasks_by_split_and_type": {s: {q: int((d["qtype"] == q).sum()) for q in QTYPES} for s, d in (("train", train), ("test", test), ("benchmark", bench))},
    "reference_tool_calls_mean": round(float(tasks["num_reference_tool_calls"].mean()), 3),
    "settings": {"train_per_type": TRAIN_PER_TYPE, "test_per_type": TEST_PER_TYPE, "benchmark_per_type": BENCH_PER_TYPE, "seed": SEED},
    "seconds": round(time.time() - t0, 1),
})
(hf / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
log("stats: " + json.dumps(stats))
ex = train.iloc[0]
log("example task: " + ex["question"].replace("\n", " | ") + f"  -> gold {ex['gold']} ({ex['qtype']})")
log("example trace: " + ex["messages"][:1500])
log(f"done in {time.time() - t0:.0f} s; output {out}")
