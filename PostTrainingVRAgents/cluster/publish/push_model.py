#!/usr/bin/env python
"""Upload the LoRA adapter (the new weights only) of a NeMo RL run to a PUBLIC Hugging Face model repo.

usage: push_model.py <run_dir> <eval_dir> <repo_id> [--dry-run]
  <run_dir>/adapter/                 adapter_model.safetensors, adapter_config.json (from publish/finish.sbatch export)
  <eval_dir>/results.json            benchmark results of "base" and "tuned" (from eval/eval.sbatch); required
The base model weights and the merged copy on Lustre are NOT uploaded.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

BASE = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DATASET = os.environ.get("HF_DATASET_REPO", "Balab2021/CricketData-T20-Agentic-ToolUse")
run, ev, repo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dry = "--dry-run" in sys.argv
src = run / "adapter"
for f in ("adapter_model.safetensors", "adapter_config.json"):
    assert (src / f).is_file(), f"missing {src / f}"
res = json.loads((ev / "results.json").read_text())
b, t = res["base"], res["tuned"]
meta = json.loads((run / "run_info.json").read_text()) if (run / "run_info.json").exists() else {}


def pct(x):
    return f"{100 * x:.2f}%"


def opt(d, k, fmt="{}"):
    return fmt.format(d[k]) if d.get(k) is not None else "n/a"


types = "\n".join(f"| `{q}` | {pct(b['by_type'][q]['accuracy'])} | {pct(t['by_type'][q]['accuracy'])} | {pct(t['by_type'][q]['accuracy_incl_reasoning'])} | {b['by_type'][q]['mean_tool_calls']:.2f} | {t['by_type'][q]['mean_tool_calls']:.2f} |"
                  for q in sorted(b["by_type"]))
info = "".join(f"| {k} | {v} |\n" for k, v in meta.items())
card = f"""---
base_model: {BASE}
library_name: peft
datasets: [{DATASET}]
tags: [lora, reinforcement-learning, grpo, nemo-rl, nemo-gym, nemotron, agents, tool-use, function-calling, cricket]
---

# Nemotron 3.5 Lightning 30B: cricket scorebook agent LoRA adapter (NeMo RL, GRPO)

**This repository contains LoRA adapter weights only. It is not a standalone model.** Load the base model
[`{BASE}`](https://huggingface.co/{BASE}) and apply or merge this adapter. The base weights were not modified and are
not included.

## What it is

A rank-{json.loads((src / 'adapter_config.json').read_text())['r']} LoRA adapter trained with reinforcement learning (GRPO in
[NeMo RL](https://github.com/NVIDIA-NeMo/RL)) on a multi-step tool-use task: answering T20 cricket questions whose
numbers have to be looked up through four tools (`find_match`, `get_score`, `get_batter`, `calculate`). Tasks, tools and
the answer checker are in the dataset [`{DATASET}`](https://huggingface.co/datasets/{DATASET}).

Reward: 0 unless the episode finishes with the correct number; otherwise 1 minus small costs for output tokens and for
tool calls beyond the reference solution. No judge model is involved.

| | |
|---|---|
| Base model | `{BASE}` |
| Method | GRPO with LoRA (NeMo RL, Automodel backend); rollouts by vLLM inside NeMo RL; rewards from a NeMo Gym environment |
| LoRA targets | attention q/k/v/o projections, Mamba `in_proj`, shared-expert up/down projections |
| Hardware | NVIDIA Vera Rubin (4 GPUs per node) |
{info}
## Results

Benchmark split of the dataset ({b['episodes'] // 4} tasks, 4 sampled episodes each, temperature 1.0, top-p 0.95, up to 8 model
turns). Both models served by SGLang on one Vera Rubin GPU; the adapter was merged into the base weights for serving.

| | Base model | Base + this adapter |
|---|---|---|
| Accuracy, answer read from the visible reply only | {pct(b['accuracy'])} | {pct(t['accuracy'])} |
| Accuracy, answer also read from the reasoning text when the visible reply is empty | {pct(b['accuracy_incl_reasoning'])} | {pct(t['accuracy_incl_reasoning'])} |
| Finished episodes with an empty visible reply | {pct(b['empty_final_rate'])} | {pct(t['empty_final_rate'])} |
| Tasks solved in at least 1 of 4 episodes | {pct(b['pass_at_k'])} | {pct(t['pass_at_k'])} |
| Episodes that finished | {pct(b['finished_rate'])} | {pct(t['finished_rate'])} |
| Tool calls per episode | {b['mean_tool_calls']:.2f} | {t['mean_tool_calls']:.2f} |
| Tool calls beyond the reference solution | {b['mean_extra_calls']:.2f} | {t['mean_extra_calls']:.2f} |
| Tool calls that returned an error | {pct(b['tool_error_rate'])} | {pct(t['tool_error_rate'])} |
| Output tokens per episode | {b['mean_completion_tokens']:.0f} | {t['mean_completion_tokens']:.0f} |
| Output tokens per second (64 concurrent episodes) | {b['completion_tokens_per_second']:.0f} | {t['completion_tokens_per_second']:.0f} |
| GPU energy per correct answer | {opt(b, 'mwh_per_correct_answer', '{} mWh')} | {opt(t, 'mwh_per_correct_answer', '{} mWh')} |

| Task type | Base accuracy | Adapter accuracy | Adapter accuracy incl. reasoning text | Base tool calls | Adapter tool calls |
|---|---|---|---|---|---|
{types}

**Send the reasoning of earlier turns back with the conversation.** The numbers above are from a client that returns
each assistant turn with its `reasoning_content`, as the training environment did. A client that drops earlier
reasoning from the history gets worse results from the adapter: on the same benchmark, 96.33% accuracy, with 2.29% of
episodes ending in an empty visible reply (the adapter then writes `Final answer: N` without closing its reasoning
block, and the reasoning parser returns the whole reply as reasoning). The base model is not affected in that way
(94.33% without replay, {pct(b['accuracy'])} with it). An earlier version of this card attributed the empty replies to
the training reward; that was wrong.

The adapter was trained on the first upload of the dataset, in which 1.9% of training tasks were ambiguous (same-day
double-headers). Those tasks have since been removed; the benchmark above is the corrected one.

These numbers are for one training run and one benchmark from the same distribution as the training tasks (other
matches). They do not show how the adapter behaves on other tools or domains.

## How to use it

**Apply with PEFT**

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "{BASE}"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "{repo}")
```

The adapter also holds LoRA tensors for the checkpoint's `mtp` (multi-token prediction) layers; the transformers model
class has no such layers, so PEFT skips those tensors.

**Serve with SGLang (merged weights)**

Merge the adapter into a copy of the base checkpoint (`W + lora_alpha / r * B @ A` for every adapter pair), then:

```bash
python -m sglang.launch_server --model-path <merged folder> --tool-call-parser qwen3_coder --reasoning-parser nemotron_3
```

Send the tool definitions from the dataset (`tools` column, converted to the chat-completions format) with each request.
"""
stage = Path(tempfile.mkdtemp(prefix="adapter-")) / "adapter"
shutil.copytree(src, stage, ignore=shutil.ignore_patterns("SOURCE.txt"))
cfg = json.loads((stage / "adapter_config.json").read_text())
cfg["base_model_name_or_path"] = BASE
(stage / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
(stage / "README.md").write_text(card, encoding="utf-8")
shutil.copy(ev / "results.json", stage / "benchmark_results.json")
files = sorted(p.name for p in stage.iterdir())
big = [f for f in files if (stage / f).stat().st_size > 2e9]
assert not big, f"refusing to upload large files (full weights?): {big}"
print(f"staged {files}, {sum((stage / f).stat().st_size for f in files) / 1e6:.0f} MB")
if dry:
    print(card)
    sys.exit(0)
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, private=False, exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id=repo, commit_message="LoRA adapter trained with NeMo RL (GRPO) on the cricket scorebook agent task")
m = api.model_info(repo)
print(f"uploaded {sorted(f.rfilename for f in m.siblings)} to https://huggingface.co/{repo} (private={m.private})")
