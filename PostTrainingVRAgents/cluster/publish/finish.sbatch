#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:40:00
#SBATCH -J general_sa-agentic-rhea.finish
# After training. STEPS chooses what runs (default "export merge"):
#   export   copy the adapter of the latest (or $CKPT_STEP) checkpoint to <run>/adapter
#   merge    merge it into the base checkpoint -> <run>/merged (for SGLang serving on Lustre; never uploaded)
#   analyze  telemetry summary of the training jobs -> <run>/telemetry.summary.json, telemetry.timeseries.csv
#   wandb    log telemetry time series and benchmark results to Weights & Biases
#   push     upload the ADAPTER ONLY (new weights) with a model card to the public HF repo $HF_MODEL_REPO
# Export: RUN_NAME (required), STEPS, CKPT_STEP, EVAL_NAME (folder under $AG_DIR/eval with results.json; default RUN_NAME)
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/agentic-vr}/env.sh"
if [[ -f "$SECRETS_FILE" ]]; then set -a; source "$SECRETS_FILE"; set +a; fi
RUN=$AG_RUNS/${RUN_NAME:?set RUN_NAME}; STEPS=${STEPS:-"export merge"}; EVAL=$AG_DIR/eval/${EVAL_NAME:-$RUN_NAME}
export RUN EVAL RUN_NAME HF_MODEL_REPO WANDB_PROJECT HF_DATASET_REPO
echo "[$(date +%T)] job $SLURM_JOB_ID on $(hostname -s): finish $RUN_NAME, steps: $STEPS"
PY=$VENV_DIR/qwen38-lora/bin/python      # torch, safetensors, huggingface_hub, wandb (venv on top of the PyTorch image)
incont() { srun --overlap --container-image="$IMAGE_SQSH" --container-mounts="$CONT_MOUNTS" --no-container-remap-root \
  --container-env=HF_TOKEN,WANDB_API_KEY,WANDB_ENTITY,WANDB_PROJECT,RUN,EVAL,RUN_NAME,HF_MODEL_REPO,HF_DATASET_REPO,ANALYTICS_NAME,ANALYTICS_NOTES "$@"; }

if [[ " $STEPS " == *" export "* ]]; then
  if [[ -n ${CKPT_STEP:-} ]]; then src=$(find "$RUN/checkpoints/step_$CKPT_STEP" -name adapter_model.safetensors | head -1)
  else src=$(find "$RUN/checkpoints" -name adapter_model.safetensors | sort -V | tail -1); fi
  [[ -n $src ]] || { echo "no adapter_model.safetensors under $RUN/checkpoints"; exit 1; }
  rm -rf "$RUN/adapter"; mkdir -p "$RUN/adapter"
  cp "$(dirname "$src")"/*.json "$src" "$RUN/adapter/"
  echo "$src" > "$RUN/adapter/SOURCE.txt"
  echo "adapter from $src"; ls -la "$RUN/adapter"
fi
if [[ " $STEPS " == *" merge "* ]]; then
  incont env CUDA_VISIBLE_DEVICES=0 "$PY" "$CODE_DIR/publish/merge_safetensors.py" "$MODEL_DIR" "$RUN/adapter" "$RUN/merged" || exit 1
  du -shL "$RUN/merged" | tail -1
fi
if [[ " $STEPS " == *" analyze "* ]]; then
  win=""
  while read -r job ts what rest; do
    [[ $what == start ]] && s[$job]=$ts
    [[ $what == end && -n ${s[$job]:-} ]] && win="$win --window job$job:${s[$job]}:$ts"
  done < "$RUN/jobs.tsv"
  first=$(awk '$3=="start"{print $2; exit}' "$RUN/jobs.tsv"); last=$(awk '$3=="end"{v=$2} END{print v}' "$RUN/jobs.tsv")
  python3 "$CODE_DIR/telemetry/analyze.py" "$RUN/telemetry" "$RUN/telemetry" --window "training:$first:$last" $win --bucket 30
fi
if [[ " $STEPS " == *" wandb "* ]]; then
  incont "$PY" "$CODE_DIR/publish/log_wandb.py" "$RUN" "$EVAL" || echo "W&B logging failed"
fi
if [[ " $STEPS " == *" push "* ]]; then
  incont "$PY" "$CODE_DIR/publish/push_model.py" "$RUN" "$EVAL" "$HF_MODEL_REPO" || exit 1
fi
echo "[$(date +%T)] finish done"
