#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -J general_sa-agentic-rhea.eval
# Evaluate models on the cricket scorebook agent benchmark, served by SGLang (Rubin image) on GPU 0.
#   For every tag: start SGLang with the model -> run eval/agent_eval.py (agent loop with tool calls) -> stop SGLang.
# Telemetry is sampled every 2 s to $OUT/telemetry; the window of every tag goes to $OUT/timing.tsv.
# Export: OUT_NAME (required; results in $AG_DIR/eval/$OUT_NAME), TAGS ("base"), MODEL_<tag> (model folder; default for
#         "base" is the Nemotron checkpoint), LIMIT (0 = all 600), REPEATS (4), CONC (64), MAXTOK (4096), NO_TOOLS_TAGS
#         (tags to run without offering tools), SGLANG_EXTRA (extra server flags), QTYPES (comma-separated task types)
#         A tag ending in -raw (for example tuned-raw) serves MODEL_<tag before the dash> without the reasoning parser.
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/agentic-vr}/env.sh"
OUT=$AG_DIR/eval/${OUT_NAME:?set OUT_NAME}
TAGS=${TAGS:-base}; LIMIT=${LIMIT:-0}; REPEATS=${REPEATS:-4}; CONC=${CONC:-64}; MAXTOK=${MAXTOK:-4096}; PORT=30000
MODEL_base=${MODEL_base:-$MODEL_DIR}
mkdir -p "$OUT/telemetry"
echo "[$(date +%T)] job $SLURM_JOB_ID on $(hostname -s): agent benchmark, tags '$TAGS', out $OUT"
$TELEMETRY "$OUT/telemetry" 2 "$SLURM_JOB_ID" &
TEL_PID=$!
for tag in $TAGS; do
  var=MODEL_${tag%%-*}; model=${!var:-}
  [[ -d $model ]] || { echo "no model folder for tag $tag ($var=$model)"; continue; }
  if [[ -s $OUT/$tag.jsonl.summary.json ]]; then echo "$tag already evaluated"; continue; fi
  rp="--reasoning-parser nemotron_3"; [[ $tag == *-raw ]] && rp=""    # tags ending in -raw: reasoning is left in the text (diagnostics)
  srun --overlap --container-image="$SGLANG_SQSH" --container-mounts="$CONT_MOUNTS" --no-container-remap-root bash -c '
    export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/tmp/triton-$SLURM_JOB_ID
    exec python3 -m sglang.launch_server --model-path '"$model"' --served-model-name '"$tag"' --host 127.0.0.1 --port '"$PORT"' \
      --context-length 16384 --mem-fraction-static 0.85 --tool-call-parser qwen3_coder '"$rp"' '"${SGLANG_EXTRA:-}"'
  ' > "$OUT/sglang-$tag-$SLURM_JOB_ID.log" 2>&1 &
  SRV_PID=$!
  ok=0
  for i in $(seq 1 90); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 $SRV_PID 2>/dev/null || break
    sleep 10
  done
  if [[ $ok != 1 ]]; then
    echo "[$(date +%T)] SGLang did not come up for $tag; last lines of its log:"; grep -a -v -i warn "$OUT/sglang-$tag-$SLURM_JOB_ID.log" | tail -30 | cut -c1-400
    kill $SRV_PID 2>/dev/null; continue
  fi
  echo "[$(date +%T)] SGLang serving $tag ($model)"
  extra=""; [[ " ${NO_TOOLS_TAGS:-} " == *" $tag "* ]] && extra="--no-tools"
  lim=""; [[ $LIMIT != 0 ]] && lim="--limit $LIMIT"
  echo "$tag start $(date +%s)" >> "$OUT/timing.tsv"
  python3 "$CODE_DIR/eval/agent_eval.py" --url "http://127.0.0.1:$PORT/v1" --model "$tag" --tasks "$AG_DATA/gym/validation.jsonl" \
    --scorebook "$AG_DATA/hf/scorebook" --out "$OUT/$tag.jsonl" --repeats "$REPEATS" --concurrency "$CONC" --max-tokens "$MAXTOK" $lim $extra ${QTYPES:+--qtypes "$QTYPES"}
  echo "$tag end $(date +%s)" >> "$OUT/timing.tsv"
  kill $SRV_PID 2>/dev/null; wait $SRV_PID 2>/dev/null
  for i in $(seq 1 30); do [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) -lt 2000 ]] && break; sleep 2; done
done
kill $TEL_PID 2>/dev/null; sleep 1
win=""
for tag in $TAGS; do
  s=$(awk -v t="$tag" '$1==t && $2=="start"{v=$3} END{print v}' "$OUT/timing.tsv" 2>/dev/null); e=$(awk -v t="$tag" '$1==t && $2=="end"{v=$3} END{print v}' "$OUT/timing.tsv" 2>/dev/null)
  [[ -n $s && -n $e ]] && win="$win --window $tag:$s:$e"
done
python3 "$CODE_DIR/telemetry/analyze.py" "$OUT/telemetry" "$OUT/telemetry" $win --bucket 10
python3 "$CODE_DIR/eval/energy.py" "$OUT" $TAGS
echo "[$(date +%T)] eval done"
