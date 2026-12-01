# Agentic post-training of Nemotron 3.5 Lightning on Rhea (Vera Rubin)

Post-train `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with NeMo RL on a multi-step tool-use task built from
`Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full`. Everything runs on Rhea; this folder only holds the code and the
helpers that reach the cluster.

## How the pieces fit

| Step | Tool | Code | Where it runs |
|---|---|---|---|
| Build the agentic dataset | NeMo Curator 1.4.0 (Xenna executor) | `cluster/agentic/` | 1 node, CPU |
| Publish the dataset (public) | `huggingface_hub` | `cluster/publish/push_dataset.*` | 1 node |
| Train (GRPO + LoRA) | NeMo RL, Automodel backend, NeMo Gym rewards; rollouts by NeMo RL's vLLM | `cluster/train/`, `cluster/gym/` | 4 nodes, 16 GPUs |
| Evaluate, serve | SGLang 0.5.20 (Rubin image), own agent loop | `cluster/eval/` | 1 node, 1 GPU |
| Export, merge, publish adapter | safetensors merge, `huggingface_hub` | `cluster/publish/` | 1 node |
| Telemetry | `cluster/telemetry/collect.py` on every node of every job | `cluster/telemetry/` | all jobs |

NeMo RL only accepts vLLM (or TensorRT-LLM) as the rollout engine when rewards come from NeMo Gym, so SGLang is used
for evaluation and inference and vLLM stays inside the training loop.

## The task

Questions name a T20 International and a point in an innings but contain none of the numbers. The agent has four
tools (`find_match`, `get_score`, `get_batter`, `calculate`) and must end with `Final answer: <number>`. Ten task
types, 3 or 4 tool calls in the reference solution. Tools, task builders and the checker are one module,
`cluster/agentic/scorebook.py`, used by the dataset pipeline, the training environment and the evaluation client.

## Access

```powershell
& 'C:\Program Files\Git\bin\bash.exe' bin/rhea-bridge
```

Complete the device login in that window and leave it open. Then, from Git Bash:

| Command | What it does |
|---|---|
| `bin/rx '<command>'` | run a command on the Rhea login node (one shared shell: a waiting command blocks the next) |
| `bin/sync` | copy `cluster/` to `/home/bbalakreshna/agentic-vr` |
| `bin/sync pull <path>` | copy `<path>` under the Lustre project folder into `pulled/` |

## Cluster layout

| What | Where |
|---|---|
| Code | `/home/bbalakreshna/agentic-vr` |
| Project data | `/lustre/fsw/general_sa/bbalakreshna/agentic-rhea/` (`data/`, `runs/`, `eval/`, `probe/`) |
| Job logs | `/lustre/fsw/general_sa/bbalakreshna/logs/agentic-rhea/` |
| Model | `/lustre/fsw/general_sa/bbalakreshna/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` |
| Containers | `containers/pytorch-main-py3-devel-arm64.sqsh`, `containers/sglang-rubin-py3-devel-arm64.sqsh` |
| Keys | `secrets.env` on Lustre (HF_TOKEN, WANDB_API_KEY), written by `bin/set-secrets` |

## Jobs

All submitted from the login node with `sbatch -p batch,backfill -o $AG_LOGS/%x-%j.out --export=ALL <script>` after
`source ~/agentic-vr/env.sh`.

| Script | Variables | Output |
|---|---|---|
| `agentic/curate.sbatch` | `OUT_NAME=data` | `data/hf/` (dataset repo content), `data/gym/` (NeMo Gym rows) |
| `publish/push_dataset.sbatch` | `DRY=1` for a dry run | public dataset repo |
| `train/train.sbatch` (`-N 4`) | `RUN_NAME`, `NRL_STEPS`, `NRL_SEED`, `NRL_LEN_COEF`, `NRL_CALL_COST` | `runs/<run>/` (checkpoints, telemetry, answers) |
| `publish/finish.sbatch` | `RUN_NAME`, `STEPS="export merge"` | `runs/<run>/adapter`, `runs/<run>/merged` |
| `eval/eval.sbatch` | `OUT_NAME`, `TAGS="base tuned"`, `MODEL_tuned=<merged folder>` | `eval/<name>/results.json` |
| `publish/finish.sbatch` | `RUN_NAME`, `STEPS="analyze wandb push"` | telemetry summary, W&B run, public adapter repo |

A training job submitted again with the same `RUN_NAME` resumes from the latest checkpoint.

## Telemetry

`telemetry/collect.py` writes one JSON line per sample and node: per-GPU utilisation, memory, power and temperature;
NVLink counters per GPU; CPU utilisation and load; host memory; byte counters of every Ethernet interface and RoCE
port. `telemetry/analyze.py` turns a folder of those files into a summary (per window, node and GPU, with energy and
network volumes) and a time series CSV.

## Results (run `agentic-nemorl-1n-1201`, 2026-12-01)

NeMo RL GRPO + LoRA, 60 steps x 32 tasks x 8 episodes on one node (4 GPUs), three chained 40-minute jobs.
Benchmark: 600 held-out tasks x 4 episodes, both models served by SGLang on one GPU, client replays the reasoning of
earlier turns as the training environment does (`eval/agentic-nemorl-1n-1201-v3`).

| | Base | Tuned |
|---|---|---|
| Accuracy | 93.17% | 99.46% |
| Tasks solved in at least 1 of 4 episodes | 98.67% | 100% |
| Finished episodes with an empty visible reply | 0% | 0% |
| Tool calls per episode | 3.34 | 2.81 |
| Output tokens per episode | 865 | 307 |
| Serving-GPU energy per correct answer | 66.4 mWh | 29.2 mWh |

Notes:

- A client that drops earlier reasoning from the conversation history gets 96.33% from the tuned model, with 2.29% of
  episodes ending in an empty visible reply (`eval/agentic-nemorl-1n-1201-v2`; base 94.33%). The evaluation client
  replays reasoning by default; `--drop-reasoning` reproduces the old behaviour.
- `milestone` is the only task type below the base model: 97.1% against 100%.
- The adapter was trained on the first dataset upload, which contained ambiguous tasks on same-day double-headers
  (1.9% of training tasks). The published dataset no longer has them.

Published: dataset `Balab2021/CricketData-T20-Agentic-ToolUse`, adapter
`Balab2021/Nemotron-3.5-Lightning-30B-A3B-Cricket-Agentic-NeMo-RL` (adapter weights only).

## Retrain on the corrected dataset (run `agentic-nemorl-v2-1201`, 2026-12-01)

Same recipe and seed as the first run, trained on the second dataset upload (94,002 training tasks, no same-day
double-headers). Three chained 40-minute jobs, 4.11 kWh of GPU energy. This adapter replaced the first one on Hugging
Face. Benchmark `eval/agentic-nemorl-v2-1201` (same 600 tasks x 4 episodes, reasoning replayed):

| | Base | Tuned (retrain) | Tuned (first run) |
|---|---|---|---|
| Accuracy | 93.04% | 99.71% | 99.46% |
| Tasks solved in at least 1 of 4 episodes | 98.17% | 100% | 100% |
| Tool calls per episode | 3.31 | 2.61 | 2.81 |
| Output tokens per episode | 851 | 269 | 307 |
| Serving-GPU energy per correct answer | 67.6 mWh | 26.2 mWh | 29.2 mWh |

The first-run column is from a separate benchmark run (`-v3`); the base model scored 93.17% there. `milestone` is
98.75% for the retrain against 99.58% for the base model in the same run.

An interactive report on the first run is in `report/run1_report.html` (built by `report/build.py`).

## Detailed evaluation (`cluster/eval_detail/`)

A separate job that scores one model on three suites with ground truth: the cricket benchmark (with reference tool
calls), a synthetic warehouse tool domain the model never trained on, and 40 safety and cyber prompts. Tool and agent
metrics are computed by code; fluency, coherence, groundedness, intent resolution, satisfaction and refusal are scored
by a judge model (Qwen3.8-27B served by SGLang on a second GPU).

| Step | Command (after `source ~/agentic-vr/env.sh`) |
|---|---|
| One model | `OUT_NAME=<name> TAG=<label> MODEL=<model folder> sbatch -p batch,backfill -o $AG_LOGS/%x-%j.out --export=ALL ~/agentic-vr/eval_detail/eval_detail.sbatch` |
| Side by side | `python3 ~/agentic-vr/eval_detail/compare.py $AG_DIR/eval_detail/<name> base tuned` |

Results of 1 December 2026 are in `eval_detail_results/` (`comparison.md`, and `safety_rerun.md` for the safety suite,
which replaces the safety section of the first file).
