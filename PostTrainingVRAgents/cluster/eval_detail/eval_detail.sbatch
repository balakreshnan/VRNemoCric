#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:40:00
#SBATCH -J general_sa-agentic-rhea.evaldetail
# Detailed evaluation of ONE model (separate from eval/eval.sbatch). One job per model keeps the job under 40 minutes.
#   GPU 0: SGLang serving the model under test.      GPU 1: SGLang serving the judge model.
#   1. build the evaluation dataset if it is not there (eval_detail/build_dataset.py)
#   2. run.py   record every episode of the three suites (cricket benchmark, warehouse, safety)
#   3. score.py ground-truth metrics, then judge-model metrics on a sample
# Results: $AG_DIR/eval_detail/$OUT_NAME/<tag>.results.json (+ episodes, telemetry).
# Export: OUT_NAME (required), TAG (required: label of the model, e.g. base or tuned), MODEL (model folder; default: base model),
#         JUDGE_MODEL (folder; default Qwen3.8-27B on Lustre; falls back to the base Nemotron if it does not start),
#         REPEATS (2), CONC (64), LIMIT (0 = all rows per suite), JUDGE_LIMIT (150 episodes per suite), SUITES
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/agentic-vr}/env.sh"
OUT=$AG_DIR/eval_detail/${OUT_NAME:?set OUT_NAME}; TAG=${TAG:?set TAG}; MODEL=${MODEL:-$MODEL_DIR}
DS=$AG_DIR/eval_detail/dataset; ED=$CODE_DIR/eval_detail
JUDGE_MODEL=${JUDGE_MODEL:-$LUSTRE_DIR/models/Qwen3.8-27B}
REPEATS=${REPEATS:-2}; CONC=${CONC:-64}; LIMIT=${LIMIT:-0}; JUDGE_LIMIT=${JUDGE_LIMIT:-150}; SUITES=${SUITES:-cricket_benchmark,warehouse,safety}
mkdir -p "$OUT/telemetry/$TAG"
echo "[$(date +%T)] job $SLURM_JOB_ID on $(hostname -s): detailed evaluation of '$TAG' ($MODEL); out $OUT"
$TELEMETRY "$OUT/telemetry/$TAG" 2 "$SLURM_JOB_ID" &
TEL_PID=$!

python3 "$ED/warehouse.py" || exit 1
[[ -s $DS/stats.json ]] || python3 "$ED/build_dataset.py" "$AG_DATA" "$DS" || exit 1
cat "$DS/stats.json" | tr -d '\n ' | cut -c1-400; echo

serve() {  # serve <gpu> <port> <model dir> <served name> <log> [extra flags]
  srun --overlap --container-image="$SGLANG_SQSH" --container-mounts="$CONT_MOUNTS" --no-container-remap-root bash -c '
    export CUDA_VISIBLE_DEVICES='"$1"' HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/tmp/triton-$SLURM_JOB_ID-'"$1"'
    exec python3 -m sglang.launch_server --model-path '"$3"' --served-model-name '"$4"' --host 127.0.0.1 --port '"$2"' \
      --context-length 16384 --mem-fraction-static 0.85 '"${6:-}"'
  ' > "$5" 2>&1 &
}
wait_up() {  # wait_up <port> <pid> <tries>
  for i in $(seq 1 "$3"); do
    curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1 && return 0
    kill -0 "$2" 2>/dev/null || return 1
    sleep 10
  done
  return 1
}

# judge on GPU 1 (no reasoning parser: score.py strips any thinking text itself), model under test on GPU 0, started together
serve 1 30001 "$JUDGE_MODEL" judge "$OUT/sglang-judge-$TAG-$SLURM_JOB_ID.log"; JUDGE_PID=$!
serve 0 30000 "$MODEL" "$TAG" "$OUT/sglang-$TAG-$SLURM_JOB_ID.log" "--tool-call-parser qwen3_coder --reasoning-parser nemotron_3"; SRV_PID=$!
if ! wait_up 30000 $SRV_PID 90; then
  echo "[$(date +%T)] SGLang did not come up for $TAG"; grep -a -v -i warn "$OUT/sglang-$TAG-$SLURM_JOB_ID.log" | tail -25 | cut -c1-300
  kill $JUDGE_PID $TEL_PID 2>/dev/null; exit 1
fi
echo "[$(date +%T)] model under test is up"
lim=""; [[ $LIMIT != 0 ]] && lim="--limit $LIMIT"
python3 "$ED/run.py" --url http://127.0.0.1:30000/v1 --model "$TAG" --dataset "$DS" --agentic-data "$AG_DATA" --out "$OUT/$TAG.episodes.jsonl" \
  --suites "$SUITES" --repeats "$REPEATS" --concurrency "$CONC" $lim
kill $SRV_PID 2>/dev/null

judge_name=$(basename "$JUDGE_MODEL"); jflags=""
if ! wait_up 30001 $JUDGE_PID 45; then
  echo "[$(date +%T)] judge $judge_name did not start; last lines:"; grep -a -v -i warn "$OUT/sglang-judge-$TAG-$SLURM_JOB_ID.log" | tail -12 | cut -c1-300
  kill $JUDGE_PID 2>/dev/null; sleep 5
  judge_name="$(basename "$MODEL_DIR") (fallback: same family as the model under test)"
  serve 1 30001 "$MODEL_DIR" judge "$OUT/sglang-judge-fallback-$TAG-$SLURM_JOB_ID.log" "--reasoning-parser nemotron_3"; JUDGE_PID=$!
  wait_up 30001 $JUDGE_PID 45 || judge_name=""
fi
if [[ -n $judge_name ]]; then
  echo "[$(date +%T)] judge: $judge_name"; echo "$judge_name" > "$OUT/judge-$TAG.txt"
  jflags="--judge-url http://127.0.0.1:30001/v1 --judge-model judge --judge-limit $JUDGE_LIMIT"
else
  echo "[$(date +%T)] no judge model available: judge metrics are skipped"
fi
JUDGE_NAME="$judge_name" python3 "$ED/score.py" --dataset "$DS" --episodes "$OUT/$TAG.episodes.jsonl" --out "$OUT/$TAG.results.json" $jflags
rc=$?
kill $JUDGE_PID $TEL_PID 2>/dev/null; sleep 1
python3 "$CODE_DIR/telemetry/analyze.py" "$OUT/telemetry/$TAG" "$OUT/telemetry-$TAG" --bucket 10 | head -3
echo "[$(date +%T)] eval_detail done (score exit code $rc)"
exit $rc
