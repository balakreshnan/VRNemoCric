# Agentic post-training of Nemotron 3.5 Lightning on Rhea (Vera Rubin). Sourced by every job script.
# Rule: only code lives in $CODE_DIR (home); models, datasets, containers, environments, checkpoints, logs: Lustre.
export LUSTRE_DIR=${LUSTRE_DIR:-/lustre/fsw/general_sa/bbalakreshna}
export CODE_DIR=${CODE_DIR:-/home/bbalakreshna/agentic-vr}

ACCOUNT=general_sa
PARTITION=${PARTITION:-batch,backfill}     # batch 5 h; backfill 8 h, preemptible. Whole-node allocation, 4 GPUs per node

# Project folders on Lustre
export AG_DIR=$LUSTRE_DIR/agentic-rhea     # data/, runs/, gym/, probe/
export AG_LOGS=$LUSTRE_DIR/logs/agentic-rhea
export AG_DATA=$AG_DIR/data                # curated agentic dataset (output of the NeMo Curator pipeline)
export AG_RUNS=$AG_DIR/runs

# Model and source dataset (already on Lustre)
MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
export MODEL_DIR=$LUSTRE_DIR/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
SRC_DATASET_ID=Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full
export SRC_DATA=$LUSTRE_DIR/datasets/CricketData-T20-Reasoning-Qwen3.8-Full

# Containers (squashfs on Lustre), all aarch64 builds for Vera Rubin
CONTAINER_DIR=$LUSTRE_DIR/containers
IMAGE_SQSH=$CONTAINER_DIR/pytorch-main-py3-devel-arm64.sqsh           # compilers + CUDA toolkit; hosts the uv environments
SGLANG_IMAGE_REMOTE=gitlab-master.nvidia.com/dl/dgx/sglang:rubin-py3-devel
SGLANG_SQSH=$CONTAINER_DIR/sglang-rubin-py3-devel-arm64.sqsh          # serving for evaluation and inference
VLLM_SQSH=$CONTAINER_DIR/vllm-rubin-py3-devel-arm64.sqsh              # kept as a fallback only

# NeMo RL checkout and environments (shared with the earlier cricket runs), NeMo Curator environment
export NRL_ROOT=$LUSTRE_DIR/nemo-rl
export NRL_REPO=$NRL_ROOT/RL
export NRL_VENVS=$NRL_ROOT/venvs
export NEMO_RL_VENV_DIR=$NRL_VENVS/workers
VENV_DIR=$LUSTRE_DIR/venvs
GYM_VENV=$VENV_DIR/nemo-gym                # also provides the uv binary
CURATOR_VENV=$VENV_DIR/nemo-curator
UV=$GYM_VENV/bin/uv

# Caches on Lustre
export HF_HOME=$LUSTRE_DIR/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export UV_PYTHON_INSTALL_DIR=$LUSTRE_DIR/cache/uv-python UV_CACHE_DIR=$LUSTRE_DIR/cache/uv
export PIP_CACHE_DIR=$LUSTRE_DIR/cache/pip XDG_CACHE_HOME=$LUSTRE_DIR/cache/xdg
export WANDB_CACHE_DIR=$LUSTRE_DIR/cache/wandb WANDB_DATA_DIR=$LUSTRE_DIR/cache/wandb-data

# Keys (HF_TOKEN, WANDB_API_KEY): file on Lustre, chmod 600, written by bin/set-secrets. Never printed.
SECRETS_FILE=$LUSTRE_DIR/secrets.env
export WANDB_PROJECT=${WANDB_PROJECT:-nemotron35-cricket-agentic-rhea}
HF_DATASET_REPO=${HF_DATASET_REPO:-Balab2021/CricketData-T20-Agentic-ToolUse}                       # public dataset
HF_MODEL_REPO=${HF_MODEL_REPO:-Balab2021/Nemotron-3.5-Lightning-30B-A3B-Cricket-Agentic-NeMo-RL}    # new weights only

CONT_MOUNTS="$LUSTRE_DIR:$LUSTRE_DIR,$CODE_DIR:$CODE_DIR"   # Lustre and the code folder are visible in every container
TELEMETRY="python3 $CODE_DIR/telemetry/collect.py"
