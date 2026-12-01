"""NeMo Curator stages that turn the cricket reasoning dataset into an agentic tool-use dataset.

  ExtractDeliveries   question rows -> one scorebook entry per source delivery (drops unusable rows, exact
                      de-duplication on the source row number inside the batch)
  DedupDeliveries     exact de-duplication per (match, innings, balls bowled); a batch holds whole matches
  ConsistencyFilter   drops innings whose score ever decreases and rows with impossible values
  GenerateTasks       per match: tasks of every type with a reference tool trace (checked against the gold answer)
  ValidateTasks       structural quality gate on every task row (trace well formed, no tool error, answer correct)

Stages keep counters in the batch metadata; curate.py sums them into stats.json.
"""
import json
from dataclasses import dataclass

import pandas as pd

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import DocumentBatch

import taskgen
from scorebook import TOOL_NAMES, is_correct, parse_answer

MATCH_COLS = ["match_id", "date", "venue", "bat_first", "bat_second"]
DELIVERY_COLS = ["match_id", "innings", "balls_bowled", "runs", "wickets", "target", "striker", "striker_runs",
                 "striker_balls", "bowler", "row_index"]
ROW_COLS = DELIVERY_COLS + MATCH_COLS[1:] + ["split"]
TASK_COLS = ["id", "split", "qtype", "answer_kind", "gold", "question", "match_id", "num_reference_tool_calls",
             "tools", "messages", "source_row_indices"]


def _batch(old: DocumentBatch, df: pd.DataFrame, **counters) -> DocumentBatch:
    meta = dict(old._metadata)
    stats = dict(meta.get("stats", {}))
    for k, v in counters.items():
        stats[k] = stats.get(k, 0) + int(v)
    meta["stats"] = stats
    return DocumentBatch(dataset_name=old.dataset_name, data=df, _metadata=meta, _stage_perf=old._stage_perf)


def deliveries_of(df: pd.DataFrame):
    """DataFrame rows -> delivery dicts (target NaN -> None, numpy ints -> int)."""
    out = []
    for r in df[DELIVERY_COLS].to_dict("records"):
        d = {k: (r[k] if k in ("striker", "bowler") else (None if pd.isna(r[k]) else int(r[k]))) for k in DELIVERY_COLS}
        d["striker"], d["bowler"] = str(d["striker"]), str(d["bowler"])
        out.append(d)
    return out


@dataclass
class ExtractDeliveries(ProcessingStage[DocumentBatch, DocumentBatch]):
    name: str = "extract_deliveries"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["source", "split"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ROW_COLS

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        df = batch.to_pandas()
        rows, invalid, dup = {}, 0, 0
        for src, split in zip(df["source"], df["split"]):
            src = dict(src) if src is not None else {}
            d = taskgen.delivery_from_source(src)
            if d is None:
                invalid += 1
                continue
            if d["row_index"] in rows:
                dup += 1
                continue
            m = taskgen.match_from_source(src)
            rows[d["row_index"]] = {**d, **{k: m[k] for k in MATCH_COLS[1:]}, "split": str(split)}
        out = pd.DataFrame(list(rows.values()), columns=ROW_COLS)
        return _batch(batch, out, question_rows=len(df), rows_unusable=invalid, rows_same_delivery=dup, deliveries=len(out))


@dataclass
class DedupDeliveries(ProcessingStage[DocumentBatch, DocumentBatch]):
    name: str = "dedup_deliveries"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ROW_COLS

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ROW_COLS

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        df = batch.to_pandas()
        out = df.sort_values("row_index").drop_duplicates(["match_id", "innings", "balls_bowled"], keep="first")
        return _batch(batch, out.reset_index(drop=True), dedup_in=len(df), dedup_removed=len(df) - len(out))


@dataclass
class ConsistencyFilter(ProcessingStage[DocumentBatch, DocumentBatch]):
    name: str = "consistency_filter"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ROW_COLS

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ROW_COLS

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        df = batch.to_pandas()
        sane = ((df["runs"] >= 0) & df["wickets"].between(0, 10) & (df["striker_runs"] >= 0) & (df["striker_balls"] >= 0)
                & (df["striker_balls"] <= df["balls_bowled"]) & (df["striker_runs"] <= df["runs"])
                & df["innings"].isin([1, 2]) & df["balls_bowled"].between(1, 120))
        kept = df[sane]
        good = []
        innings_dropped = 0
        for (_, _), g in kept.groupby(["match_id", "innings"], sort=False):
            g = g.sort_values("balls_bowled")
            if g["runs"].is_monotonic_increasing and g["wickets"].is_monotonic_increasing:
                good.append(g)
            else:
                innings_dropped += 1
        out = pd.concat(good, ignore_index=True) if good else kept.iloc[0:0]
        return _batch(batch, out, rows_impossible=len(df) - len(kept), innings_inconsistent=innings_dropped,
                      deliveries_clean=len(out))


@dataclass
class GenerateTasks(ProcessingStage[DocumentBatch, DocumentBatch]):
    train_per_type: int = 6
    test_per_type: int = 3
    seed: int = 0
    name: str = "generate_tasks"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ROW_COLS

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], TASK_COLS

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        df = batch.to_pandas()
        tasks, cand, mismatch, matches = [], 0, 0, 0
        for mid, g in df.groupby("match_id", sort=True):
            first = g.iloc[0]
            match = {"match_id": int(mid), **{k: str(first[k]) for k in MATCH_COLS[1:]}}
            split = "test" if (g["split"] == "test").any() else "train"   # a match never trains if any row is test
            per_type = self.test_per_type if split == "test" else self.train_per_type
            t, st = taskgen.tasks_for_match(match, deliveries_of(g), split, per_type, self.seed)
            tasks += t
            cand += st["candidates"]
            mismatch += st["trace_mismatch"]
            matches += 1
        out = pd.DataFrame(tasks, columns=TASK_COLS)
        return _batch(batch, out, matches=matches, task_candidates=cand, trace_mismatch=mismatch, tasks_generated=len(out))


@dataclass
class ValidateTasks(ProcessingStage[DocumentBatch, DocumentBatch]):
    name: str = "validate_tasks"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], TASK_COLS

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], TASK_COLS

    @staticmethod
    def ok(row) -> bool:
        try:
            msgs = json.loads(row["messages"])
            tools = json.loads(row["tools"])
            if [t["name"] for t in tools] != TOOL_NAMES or len(msgs) < 5:
                return False
            if msgs[0]["role"] != "system" or msgs[1]["role"] != "user" or msgs[1]["content"] != row["question"]:
                return False
            calls = 0
            body = msgs[2:-1]
            for a, t in zip(body[0::2], body[1::2]):
                call = a["tool_calls"][0]
                if a["role"] != "assistant" or t["role"] != "tool" or t["tool_call_id"] != call["id"]:
                    return False
                if call["function"]["name"] not in TOOL_NAMES or not isinstance(json.loads(call["function"]["arguments"]), dict):
                    return False
                if "error" in json.loads(t["content"]):
                    return False
                calls += 1
            if len(body) != 2 * calls or calls != int(row["num_reference_tool_calls"]):
                return False
            first, last = json.loads(body[0]["tool_calls"][0]["function"]["arguments"]), body[-2]["tool_calls"][0]["function"]["name"]
            if body[0]["tool_calls"][0]["function"]["name"] != "find_match" or last != "calculate" or "team_a" not in first:
                return False
            final = msgs[-1]
            return final["role"] == "assistant" and is_correct(parse_answer(final["content"]), float(row["gold"]), row["answer_kind"])
        except (KeyError, TypeError, ValueError, IndexError):
            return False

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        df = batch.to_pandas()
        keep = [self.ok(r) for r in df.to_dict("records")] if len(df) else []
        out = df[keep].reset_index(drop=True) if len(df) else df
        return _batch(batch, out, tasks_invalid=len(df) - len(out), tasks_valid=len(out))
