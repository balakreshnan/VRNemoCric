#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:40:00
#SBATCH -J general_sa-agentic-rhea.curate
# Build the agentic cricket tool-use dataset with NeMo Curator (see agentic/curate.py). CPU work on one node.
# Export: OUT_NAME (data), TRAIN_PER_TYPE, TEST_PER_TYPE, BENCHMARK_PER_TYPE, SEED, LIMIT_FILES (smoke test: 1)
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/agentic-vr}/env.sh"
OUT=$AG_DIR/${OUT_NAME:-data}
mkdir -p "$OUT/telemetry"
echo "[$(date +%T)] job $SLURM_JOB_ID on $(hostname -s): NeMo Curator pipeline, source $SRC_DATA, out $OUT"
$TELEMETRY "$OUT/telemetry" 5 &
TEL_PID=$!
srun --overlap --container-image="$IMAGE_SQSH" --container-mounts="$CONT_MOUNTS" --no-container-remap-root \
  --container-env=TRAIN_PER_TYPE,TEST_PER_TYPE,BENCHMARK_PER_TYPE,SEED,LIMIT_FILES bash -c '
  source '"$CODE_DIR"'/env.sh
  cd '"$CODE_DIR"'/agentic
  export PYTHONPATH='"$CODE_DIR"'/agentic RAY_TMPDIR=/tmp/ray-$SLURM_JOB_ID PYTHONUNBUFFERED=1 RAY_USAGE_STATS_ENABLED=0
  mkdir -p "$RAY_TMPDIR"
  "$CURATOR_VENV/bin/python" selftest.py || exit 1
  "$CURATOR_VENV/bin/python" curate.py "$SRC_DATA" '"$OUT"' 2>&1 | grep -v -E "^\s*$|DeprecationWarning|FutureWarning" | cut -c1-2400
  exit ${PIPESTATUS[0]}
'
rc=$?
kill $TEL_PID 2>/dev/null
echo "[$(date +%T)] curate exit code $rc"
ls -la "$OUT/hf" "$OUT/hf/data" "$OUT/hf/scorebook" "$OUT/gym" 2>&1 | head -40
exit $rc
