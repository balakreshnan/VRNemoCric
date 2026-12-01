"""NeMo Gym resources server: multi-step tool use over a T20 cricket scorebook.

The agent gets a question that names a match and a point in an innings but none of the numbers. It has to call
  find_match -> get_score / get_batter (one or two lookups) -> calculate
and finish with a line 'Final answer: <number>'. Tools, task types and the checker live in scorebook.py, the same
module that built the dataset, so a tool result here is identical to the one in the dataset's reference traces.

Reward (verifiable, no judge model):
    0                                                     if the run did not finish or the final answer is wrong
    1 - len_coef * output_tokens / max_output_tokens
      - call_cost * min(extra_calls, 4) / 4               otherwise
  extra_calls = tool calls beyond the reference solution's count for that task (retries, repeated lookups).
len_coef = 0 and call_cost = 0 give the plain 0/1 score used for evaluation.

answer_log: append one JSON line per verified episode (answer, tool calls, reward) to this file.
"""
import json
import sys
import time
from pathlib import Path
from typing import Any, ClassVar, Optional

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorebook as S  # noqa: E402

_BOOK: dict = {}


class CricketAgentConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    scorebook_dir: str = ""           # folder with matches.jsonl and deliveries.jsonl (output of the Curator pipeline)
    len_coef: float = 0.0
    call_cost: float = 0.0
    max_output_tokens: int = 4096
    answer_log: str = ""


class ToolArgs(BaseModel):
    """Tool arguments are accepted as they come (models sometimes send numbers as strings); scorebook.py validates."""
    model_config = ConfigDict(extra="allow")


class CricketAgentVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    qid: str
    qtype: str
    answer_kind: str
    gold: float
    ref_calls: int = 0


class CricketAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    correct: bool
    finished: bool
    pred: Optional[Any] = None
    tool_calls: int = 0
    tool_errors: int = 0
    extra_calls: int = 0
    used_calculator: bool = False
    output_tokens: Optional[int] = None
    evaluation_completed: bool = True


def _book(cfg: CricketAgentConfig) -> S.Scorebook:
    if "book" not in _BOOK:
        d = Path(cfg.scorebook_dir)
        matches = [json.loads(line) for line in open(d / "matches.jsonl", encoding="utf-8")]
        deliveries = [json.loads(line) for line in open(d / "deliveries.jsonl", encoding="utf-8")]
        _BOOK["book"] = S.Scorebook(matches, deliveries)
    return _BOOK["book"]


class CricketAgentResourcesServer(SimpleResourcesServer):
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: CricketAgentConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        _book(self.config)                       # load once at start-up, not on the first request
        for name in S.TOOL_NAMES:
            app.post(f"/{name}")(self._tool(name))
        return app

    def _tool(self, name):
        async def endpoint(body: ToolArgs) -> dict:
            return _book(self.config).call(name, body.model_dump())
        endpoint.__name__ = name
        return endpoint

    async def verify(self, body: CricketAgentVerifyRequest) -> CricketAgentVerifyResponse:
        resp = body.response
        text = resp.output_text or ""
        finished = getattr(resp, "status", "completed") in (None, "completed") and getattr(resp, "incomplete_details", None) is None
        calls, errors, used_calc = 0, 0, False
        final_types, final_reasoning_chars = [], 0      # items of the last model turn (after the last tool result)
        for item in getattr(resp, "output", None) or []:
            kind = getattr(item, "type", None)
            if kind == "function_call_output":
                final_types, final_reasoning_chars = [], 0
            else:
                final_types.append(str(kind))
                if kind == "reasoning":
                    for seg in (getattr(item, "summary", None) or []) + (getattr(item, "content", None) or []):
                        final_reasoning_chars += len(getattr(seg, "text", "") or "")
            if kind == "function_call":
                calls += 1
                used_calc = used_calc or getattr(item, "name", "") == "calculate"
            elif kind == "function_call_output" and '"error"' in str(getattr(item, "output", "")):
                errors += 1
        pred = S.parse_answer(text)
        correct = bool(finished and S.is_correct(pred, body.gold, body.answer_kind))
        usage = getattr(resp, "usage", None)
        out_tokens = getattr(usage, "output_tokens", None)
        extra = max(0, calls - body.ref_calls) if body.ref_calls else 0
        reward = 0.0
        if correct:
            c = self.config
            frac = min(out_tokens or 0, c.max_output_tokens) / c.max_output_tokens
            reward = max(0.0, 1.0 - c.len_coef * frac - c.call_cost * min(extra, 4) / 4)
        if self.config.answer_log:
            try:
                with open(self.config.answer_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": round(time.time(), 2), "qid": body.qid, "qtype": body.qtype, "gold": body.gold,
                                        "pred": pred, "correct": correct, "finished": finished, "reward": reward,
                                        "tool_calls": calls, "tool_errors": errors, "out_tokens": out_tokens,
                                        "final_types": final_types, "final_reasoning_chars": final_reasoning_chars,
                                        "answer_chars": len(text), "has_close_tag": "</think>" in text, "has_open_tag": "<think>" in text,
                                        "answer": text[-400:]}, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return CricketAgentVerifyResponse(**body.model_dump(), reward=reward, correct=correct, finished=finished, pred=pred,
                                          tool_calls=calls, tool_errors=errors, extra_calls=extra,
                                          used_calculator=used_calc, output_tokens=out_tokens)


if __name__ == "__main__":
    CricketAgentResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = CricketAgentResourcesServer.run_webserver()  # noqa: F401
