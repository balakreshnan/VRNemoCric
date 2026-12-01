# Tools and SDKs used with Nemotron 3.5 Lightning on Rhea

Written 2026-12-01. Versions marked **(checked today)** were printed by jobs on Rhea compute nodes on 2026-12-01.
Versions marked **(recorded 24 Nov)** come from the notes of the earlier NeMo RL run on the same environments
(`clustercodes/rhea/nemorl/TOOLS.md`) and were not printed again today.

## Model

| Item | Value |
|---|---|
| Model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` |
| Architecture | Nemotron-H: 30B parameters, mixture of experts (about 3B active per token), Mamba and attention layers, BF16 |
| Checkpoint | 14 safetensors shards, 6,513 tensors, about 61 GB, on Lustre under `models/` |
| What is trained | LoRA adapter only: rank 32, alpha 64, 99 weight pairs (198 tensors, 95 MB). Base weights stay frozen |
| LoRA targets | attention `q/k/v/o_proj`, Mamba `in_proj`, shared-expert `up_proj` / `down_proj` (including the `mtp` layers) |
| Tool-call format | Qwen3-Coder style XML (`<tool_call><function=...>`), reasoning between `<think>` tags |

## 1. Dataset creation

| Function | Tool / SDK | Version | Notes |
|---|---|---|---|
| Pipeline framework | NeMo Curator (`nemo-curator`) | 1.4.0 (checked today) | `Pipeline`, `ProcessingStage`, `DocumentBatch`, `JsonlReader`, `ParquetWriter`, `JsonlWriter` |
| Executor | Cosmos Xenna (`cosmos-xenna`) via `XennaExecutor` | 0.2.0 (checked today) | batch mode, one node, 352 CPU cores |
| Distributed runtime | Ray | 2.60.1 (checked today) | started by Xenna |
| Tables | pandas, PyArrow | 3.1.2, 26.0.1 (checked today) | |
| Custom stages | project code `cluster/agentic/curator_stages.py` | | extract, exact de-duplication, consistency filter, task generation, validation |
| Task logic | project code `cluster/agentic/scorebook.py`, `taskgen.py` | | Python standard library only |
| Python environment | `uv` virtual environment, Python 3.12.16 | (checked today) | `venvs/nemo-curator` on Lustre |
| Source data | `Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full` | | 500,000 question rows, CC0 |
| Publishing | `huggingface_hub` (`HfApi.create_repo`, `upload_folder`) | not printed | public repo `Balab2021/CricketData-T20-Agentic-ToolUse` |

Curator's built-in exact-duplicate module needs cuDF, which is not installed in this environment, so de-duplication is
a custom stage.

## 2. Training (reinforcement learning with verifiable rewards)

| Function | Tool / SDK | Version | Notes |
|---|---|---|---|
| Training loop and algorithm | NeMo RL (`nemo_rl`) | main, commit `a03ffa1` (checked today) | GRPO with ratio clipping, leave-one-out baseline. Driver `examples/nemo_gym/run_grpo_nemo_gym.py` |
| Policy training backend | NeMo Automodel | 0.6.1 on PyTorch 2.13 (recorded 24 Nov) | its own Nemotron-H implementation and LoRA layers, FSDP across GPUs |
| Compiled training kernels | Transformer Engine, flash-attn, mamba-ssm, causal-conv1d, DeepEP, grouped GEMM | 2.18, 2.8.1, 2.3.2, 1.6.2 (recorded 24 Nov) | built from source for `sm_90` and `sm_100` |
| Rollout generation | vLLM inside NeMo RL | 0.33 on PyTorch 2.14, FlashInfer 0.7.2 (recorded 24 Nov) | one engine per GPU, shares the GPU with the trainer, OpenAI-compatible server |
| Tool-call and reasoning parsing in rollouts | vLLM `qwen3_coder` tool parser, NeMo RL `nano_v3` reasoning parser | | set in `cluster/train/agentic_rhea.yaml` |
| Weight sync trainer to vLLM | NeMo RL refit | | `lora_refit_mode: merged` |
| Environment and reward | NeMo Gym (version pinned by NeMo RL) | not printed | `simple_agent` runs the tool loop; resources server `cluster/gym/cricket_agent/app.py` serves the tools and scores answers |
| Process orchestration | Ray | version of the NeMo RL environment, not printed | Ray head and workers started by `train.sbatch` for more than one node |
| Config | Hydra / OmegaConf YAML | | `cluster/train/agentic_rhea.yaml` |
| Python environments | `uv`, Python 3.13.14 | (recorded 24 Nov) | driver and per-worker environments on Lustre under `nemo-rl/venvs` |
| JIT kernels | Triton 3.7 (trainer), 3.8 (vLLM) | (recorded 24 Nov) | needs `cluster/train/rubinfix/sitecustomize.py` to run on Vera Rubin |
| Metrics | Weights & Biases (`wandb`) | not printed | project `nemotron35-cricket-agentic-rhea` |

NeMo RL accepts only vLLM or TensorRT-LLM as the rollout engine when rewards come from NeMo Gym (`grpo.py` asserts
it), so SGLang is not used inside the training loop.

## 3. Serving, inference and evaluation

| Function | Tool / SDK | Version | Notes |
|---|---|---|---|
| Model server | SGLang | 0.5.20+0276df97 (checked today) | `python3 -m sglang.launch_server`, native `nemotron_h` model class |
| SGLang kernels | `sgl_kernel`, FlashInfer, Triton | 0.4.7, 0.7.1, 3.8.0 (checked today) | Rubin builds inside the image |
| Framework under SGLang | PyTorch (NVIDIA Rubin build), transformers | 2.15.0a0, 5.12.1, Python 3.12.3 (checked today) | CUDA 13.5 |
| Parsers | `--tool-call-parser qwen3_coder --reasoning-parser nemotron_3` | | must be passed explicitly |
| API | OpenAI-compatible `/v1/chat/completions` with `tools`; `/v1/responses` also available | | |
| Evaluation client | project code `cluster/eval/agent_eval.py` | | Python standard library; runs the agent loop, executes tools with `scorebook.py`, scores answers |
| Energy and throughput per answer | project code `cluster/eval/energy.py` | | joins benchmark results with telemetry |

## 4. Adapter export, merge and publishing

| Function | Tool / SDK | Version | Notes |
|---|---|---|---|
| Adapter format | PEFT-style files written by NeMo RL | | `adapter_model.safetensors`, `adapter_config.json` |
| Merge for serving | project code `cluster/publish/merge_safetensors.py` on `safetensors` and PyTorch | not printed | `W + alpha / r * B @ A` per shard; merged copy stays on Lustre |
| Upload of new weights | `huggingface_hub` | not printed | adapter only, to `Balab2021/Nemotron-3.5-Lightning-30B-A3B-Cricket-Agentic-NeMo-RL`; not run yet |
| Analytics logging | `wandb` | not printed | `cluster/publish/log_wandb.py`; not run yet |

The merge and upload scripts run in the `venvs/qwen38-lora` environment (transformers 5.22, peft 0.21 per the
November notes) on top of the PyTorch container.

## 5. Telemetry

| Signal | Source | Tool |
|---|---|---|
| GPU utilisation, memory, power, temperature | `nvidia-smi --query-gpu` | `cluster/telemetry/collect.py` |
| NVLink traffic per GPU (36 links each) | `nvidia-smi nvlink -gt d` | same |
| CPU utilisation, load | `/proc/stat`, load average | same |
| Host memory | `/proc/meminfo` | same |
| Ethernet traffic per interface | `/sys/class/net/*/statistics` | same |
| RoCE (RDMA) traffic per port | `/sys/class/infiniband/*/ports/*/counters` | same |
| Summaries, energy, time series | | `cluster/telemetry/analyze.py` |
| GPU metrics during training | NeMo RL `monitor_gpus` | logged to W&B by NeMo RL |

`dcgmi` and `ipmitool` are installed on the nodes but are not used. NCCL has no counters of its own here; its
traffic shows up in the NVLink counters (within a node) and the RoCE counters (between nodes).

## 6. Infrastructure

| Function | Tool | Version / detail |
|---|---|---|
| Cluster | Rhea | nodes with 4x NVIDIA VR NVL72 (286,524 MiB each), 352 CPU cores, about 1.43 TB RAM, aarch64 (checked today) |
| GPU driver | NVIDIA | 620.70.10 (checked today) |
| Scheduler | Slurm | account `general_sa`, partitions `batch` and `backfill`, whole-node jobs |
| Containers | enroot / pyxis (`srun --container-image`) | squashfs images on Lustre |
| Training and tooling image | `gitlab-master.nvidia.com/dl/dgx/pytorch:main-py3-devel` (arm64) | PyTorch 2.15 NVIDIA build, Python 3.14 (recorded Nov) |
| Serving image | `gitlab-master.nvidia.com/dl/dgx/sglang:rubin-py3-devel` (arm64) | 11 GB, imported today |
| Storage | Lustre `/lustre/fsw/general_sa/bbalakreshna` | models, datasets, containers, environments, runs, logs |
| Host Python | 3.14.4 (checked today) | runs the telemetry sampler and the evaluation client |
| Access from the laptop | `bin/rhea-bridge`, `bin/rx`, `bin/sync` | one MFA SSH session; project scripts |

## 7. What needed special handling on Vera Rubin

| Item | Handling |
|---|---|
| SGLang | the public NGC Dynamo/SGLang image has no Rubin kernels; the internal `rubin-py3-devel` build works |
| Triton in NeMo RL's environments | cannot target `sm_107a`; patched at start-up by `rubinfix/sitecustomize.py` to compile for `sm_100` |
| Kernels built from source | `TORCH_CUDA_ARCH_LIST="9.0 10.0"` |
| Transformer Engine | pip cuDNN of the worker environment must come first on `LD_LIBRARY_PATH` |
| Containers | `/home` is not visible unless mounted; the job scripts mount the code folder |
