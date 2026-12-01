#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:45:00
#SBATCH -J general_sa-agentic-rhea.train
# NeMo RL GRPO + LoRA on Nemotron 3.5 Lightning 30B with the cricket_agent NeMo Gym environment (multi-step tool use),
# on 1 or more nodes (4 Vera Rubin GPUs each; pass -N to sbatch).
#   1 node : NeMo RL starts its own local Ray cluster.
#   N nodes: this script starts a Ray head on the first node and a Ray worker on every other node; NeMo RL attaches.
# Telemetry (GPU, NVLink, CPU, memory, network, RoCE) is sampled every 5 s on every node to <run>/telemetry.
# A job submitted again with the same RUN_NAME resumes from the latest checkpoint.
# Export: RUN_NAME (required), NRL_STEPS (3), NRL_PROMPTS (16 per node), NRL_SAVE_PERIOD (5), NRL_WANDB (true),
#         NRL_SEED (42), NRL_LEN_COEF (0.1), NRL_CALL_COST (0.1), NRL_SEQ_LEN (8192), EXTRA_ARGS
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/agentic-vr}/env.sh"
N=$SLURM_JOB_NUM_NODES
export RUN_NAME NRL_STEPS=${NRL_STEPS:-3} NRL_PROMPTS=${NRL_PROMPTS:-$((16 * N))} NRL_SAVE_PERIOD=${NRL_SAVE_PERIOD:-5}
export NRL_WANDB=${NRL_WANDB:-true} EXTRA_ARGS="${EXTRA_ARGS:-}" NRL_NODES=$N NRL_SEED=${NRL_SEED:-42} NRL_SEQ_LEN=${NRL_SEQ_LEN:-8192}
export NRL_LEN_COEF=${NRL_LEN_COEF:-0.1} NRL_CALL_COST=${NRL_CALL_COST:-0.1}
export NRL_RUN_DIR=$AG_RUNS/$RUN_NAME NRL_GYM_CFG=cricket_agent_$RUN_NAME.yaml
export NRL_ANSWER_LOG=$NRL_RUN_DIR/answers.jsonl
HEAD=$(hostname -s); export HEAD_IP=$(hostname -i | awk '{print $1}') RAY_PORT=1200
mkdir -p "$NRL_RUN_DIR/telemetry" "$NRL_RUN_DIR/ray"
# NRL_INIT_CKPT: a checkpoint folder (.../checkpoints/step_N) of another run to start from, copied in when this run has none.
if [[ -n ${NRL_INIT_CKPT:-} && ! -d $NRL_RUN_DIR/checkpoints ]]; then
  mkdir -p "$NRL_RUN_DIR/checkpoints" && cp -r "$NRL_INIT_CKPT" "$NRL_RUN_DIR/checkpoints/"
  src=$(dirname "$NRL_INIT_CKPT")
  [[ -f $src/latest_checkpoint_status.json ]] && sed "s|$src|$NRL_RUN_DIR/checkpoints|g" "$src/latest_checkpoint_status.json" > "$NRL_RUN_DIR/checkpoints/latest_checkpoint_status.json"
  echo "[$(date +%T)] starting from a copy of $NRL_INIT_CKPT"
fi
echo "[$(date +%T)] job $SLURM_JOB_ID, $N node(s) $SLURM_JOB_NODELIST, head $HEAD ($HEAD_IP): run $RUN_NAME, $NRL_STEPS steps x $NRL_PROMPTS tasks x 8 episodes, seed $NRL_SEED, len_coef $NRL_LEN_COEF, call_cost $NRL_CALL_COST; out $NRL_RUN_DIR"
echo "$SLURM_JOB_ID $(date +%s) start $N $SLURM_JOB_NODELIST" >> "$NRL_RUN_DIR/jobs.tsv"
srun --overlap -N "$N" --ntasks-per-node=1 $TELEMETRY "$NRL_RUN_DIR/telemetry" 5 "$SLURM_JOB_ID" >/dev/null 2>&1 &
TEL_PID=$!
CONT=(--container-image="$IMAGE_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --container-mount-home --no-container-remap-root)
WORKERS_PID=""
if (( N > 1 )); then
  srun --overlap -N $((N - 1)) -n $((N - 1)) --ntasks-per-node=1 -x "$HEAD" "${CONT[@]}" bash -c '
    source '"$CODE_DIR"'/train/node_env.sh
    rank=$((10#$(hostname -s | tr -dc 0-9)))
    for try in $(seq 1 60); do
      ray stop >/dev/null 2>&1; rm -rf /tmp/ray/session_* 2>/dev/null
      ray start --address "$HEAD_IP:$RAY_PORT" --disable-usage-stats --min-worker-port=2000 --max-worker-port=2999 \
          --resources="{\"slurm_managed_ray_cluster\": 1, \"worker_units\": 4, \"topo_rank\": $rank}" --block
      echo "[$(date +%T)] $(hostname -s): ray worker exited, retry $try"; sleep 10
    done
  ' > "$NRL_RUN_DIR/ray/workers-$SLURM_JOB_ID.log" 2>&1 &
  WORKERS_PID=$!
fi
srun --overlap -N 1 -n 1 -w "$HEAD" "${CONT[@]}" bash -c '
  set -uo pipefail
  source '"$CODE_DIR"'/train/node_env.sh
  export NRL_RUN_DIR RUN_NAME NRL_STEPS NRL_PROMPTS NRL_SAVE_PERIOD NRL_WANDB NRL_NODES NRL_SEED NRL_SEQ_LEN NRL_LEN_COEF NRL_CALL_COST NRL_GYM_CFG NRL_ANSWER_LOG AG_DATA MODEL_DIR NRL_REPO WANDB_PROJECT
  export WANDB_DIR=$NRL_RUN_DIR
  if (( NRL_NODES > 1 )); then
    rank=$((10#$(hostname -s | tr -dc 0-9)))
    ray stop >/dev/null 2>&1; rm -rf /tmp/ray/session_* 2>/dev/null
    ray start --head --node-ip-address="$HEAD_IP" --port=$RAY_PORT --disable-usage-stats --include-dashboard=False \
        --min-worker-port=2000 --max-worker-port=2999 \
        --resources="{\"slurm_managed_ray_cluster\": 1, \"worker_units\": 4, \"topo_rank\": $rank}" > "$NRL_RUN_DIR/ray/head-$SLURM_JOB_ID.log" 2>&1
    echo "[$(date +%T)] ray head exit code $?"
    export RAY_ADDRESS=$HEAD_IP:$RAY_PORT
    for i in $(seq 1 60); do
      n=$(python -c "import ray; ray.init(address=\"$RAY_ADDRESS\", logging_level=\"ERROR\"); print(sum(1 for x in ray.nodes() if x[\"Alive\"]), int(ray.cluster_resources().get(\"GPU\", 0)))" 2>/dev/null | tail -1)
      [[ "${n%% *}" == "$NRL_NODES" ]] && break; sleep 5
    done
    echo "[$(date +%T)] ray cluster: nodes and GPUs = $n (expected $NRL_NODES nodes)"
    [[ "${n%% *}" == "$NRL_NODES" ]] || { echo "ray cluster incomplete"; tail -20 "$NRL_RUN_DIR"/ray/*-$SLURM_JOB_ID.log; exit 1; }
  else
    export RAY_TMPDIR=/tmp/ray-$SLURM_JOB_ID; mkdir -p "$RAY_TMPDIR"
  fi
  python3 '"$CODE_DIR"'/gym/install.py '"$CODE_DIR"' "$AG_DATA" "$NRL_REPO" || exit 1
  cp '"$CODE_DIR"'/train/agentic_rhea.yaml "$NRL_REPO/examples/nemo_gym/agentic_rhea.yaml"
  cd "$NRL_REPO"
  echo "[$(date +%T)] starting NeMo RL"
  $UV run --locked --no-dev python examples/nemo_gym/run_grpo_nemo_gym.py --config examples/nemo_gym/agentic_rhea.yaml $EXTRA_ARGS \
      > "$NRL_RUN_DIR/train-$SLURM_JOB_ID.log" 2>&1
  rc=$?
  echo "[$(date +%T)] NeMo RL exit code $rc"
  grep -a -n -E "^Traceback|^[A-Za-z.]*Error:|=== Step|Avg Reward|Mean Generation|Total step time|Saving checkpoint for" "$NRL_RUN_DIR/train-$SLURM_JOB_ID.log" | tail -60 | cut -c1-300
  echo "--- last lines"; grep -a -v "^\s*$" "$NRL_RUN_DIR/train-$SLURM_JOB_ID.log" | tail -15 | cut -c1-300
  ls "$NRL_RUN_DIR/checkpoints" 2>/dev/null | head -30
  (( NRL_NODES > 1 )) && ray stop >/dev/null 2>&1
  exit $rc
'
rc=$?
[[ -n $WORKERS_PID ]] && kill $WORKERS_PID 2>/dev/null
kill $TEL_PID 2>/dev/null
echo "$SLURM_JOB_ID $(date +%s) end $rc" >> "$NRL_RUN_DIR/jobs.tsv"
echo "[$(date +%T)] train job done (exit code $rc)"
