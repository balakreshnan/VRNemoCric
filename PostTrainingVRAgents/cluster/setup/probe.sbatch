#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -J general_sa-agentic-rhea.probe
# One job that answers the open set-up questions on a Vera Rubin node. Nothing is fatal; each part prints RESULT.
#   1. telemetry sampler: which sources exist on the node (GPU, NVLink, CPU, memory, network, InfiniBand)
#   2. SGLang Rubin image: import to Lustre if missing; versions; Nemotron support; tool-call and reasoning parsers
#   3. SGLang serving Nemotron 3.5 Lightning on GPU 0: plain chat and a tool call
#   4. NeMo Curator: install into a uv environment on Lustre, print version and API layout
# Export PARTS="1 2 3 4" to run a subset.
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/agentic-vr}/env.sh"
PARTS=${PARTS:-"1 2 3 4"}
OUT=$AG_DIR/probe/$SLURM_JOB_ID
mkdir -p "$OUT" "$CONTAINER_DIR" "$AG_LOGS"
echo "[$(date +%T)] job $SLURM_JOB_ID on $(hostname -s) $(uname -m); out $OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c

if [[ " $PARTS " == *" 1 "* ]]; then
  echo "=== 1. telemetry sources"
  $TELEMETRY "$OUT/telemetry" 2 &
  TEL_PID=$!
  echo "--- nvidia-smi nvlink -gt d (first 14 lines)"; nvidia-smi nvlink -gt d 2>&1 | head -14
  echo "--- nvidia-smi nvlink -s (first 8 lines)"; nvidia-smi nvlink -s 2>&1 | head -8
  echo "--- infiniband ports"; for p in /sys/class/infiniband/*/ports/*; do [[ -d $p ]] && echo "$p $(cat $p/state 2>/dev/null) $(cat $p/rate 2>/dev/null) link_layer=$(cat $p/link_layer 2>/dev/null)"; done
  echo "--- net interfaces"; for p in /sys/class/net/*; do echo "$(basename $p) $(cat $p/operstate 2>/dev/null) speed=$(cat $p/speed 2>/dev/null)"; done | tr '\n' ';'; echo
  echo "--- other tools: dcgmi=$(command -v dcgmi || echo none) ipmitool=$(command -v ipmitool || echo none) python3=$(python3 --version 2>&1)"
  ls /sys/class/hwmon 2>/dev/null | head -3; ls /sys/class/powercap 2>/dev/null | head -3
fi

if [[ " $PARTS " == *" 2 "* ]]; then
  echo "=== 2. SGLang Rubin image"
  if [[ ! -f "$SGLANG_SQSH" ]]; then
    echo "[$(date +%T)] importing $SGLANG_IMAGE_REMOTE"
    export ENROOT_CACHE_PATH=$LUSTRE_DIR/cache/enroot ENROOT_DATA_PATH=/tmp/enroot-data-$SLURM_JOB_ID
    mkdir -p "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH"
    enroot import -o "$SGLANG_SQSH.part" "docker://${SGLANG_IMAGE_REMOTE/\//#}" 2>&1 | grep -v "failed to set capabilities" | tail -6
    [[ -f "$SGLANG_SQSH.part" ]] && mv "$SGLANG_SQSH.part" "$SGLANG_SQSH"
  fi
  if [[ -f "$SGLANG_SQSH" ]]; then
    ls -lh "$SGLANG_SQSH"
    srun --overlap --container-image="$SGLANG_SQSH" --container-mounts="$CONT_MOUNTS" --no-container-remap-root \
      env TRITON_CACHE_DIR=/tmp/triton-$SLURM_JOB_ID python3 "$CODE_DIR/setup/sglang_info.py" 2>&1 | grep -v -E "Warning|warn\(" | tail -60
    echo "RESULT sglang image: imported"
  else
    echo "RESULT sglang image: FAIL (no file after import)"
  fi
fi

if [[ " $PARTS " == *" 3 "* && -f "$SGLANG_SQSH" ]]; then
  echo "=== 3. SGLang serving Nemotron"
  PORT=30000
  srun --overlap --container-image="$SGLANG_SQSH" --container-mounts="$CONT_MOUNTS" --no-container-remap-root bash -c '
    export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/tmp/triton-$SLURM_JOB_ID
    flags=$(python3 '"$CODE_DIR"'/setup/sglang_info.py --flags 2>/dev/null | tail -1)
    echo "parser flags: $flags"
    exec python3 -m sglang.launch_server --model-path '"$MODEL_DIR"' --served-model-name base --host 127.0.0.1 --port '"$PORT"' \
      --context-length 16384 --mem-fraction-static 0.85 $flags '"${SGLANG_EXTRA:-}"'
  ' > "$OUT/sglang-server.log" 2>&1 &
  SRV_PID=$!
  ok=0
  for i in $(seq 1 90); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json" 2>/dev/null && { ok=1; break; }
    kill -0 $SRV_PID 2>/dev/null || break
    sleep 10
  done
  if [[ $ok == 1 ]]; then
    echo "[$(date +%T)] server up after about $((i * 10)) s"
    python3 "$CODE_DIR/setup/serve_check.py" "http://127.0.0.1:$PORT/v1" base 2>&1 | cut -c1-1500
    echo "RESULT sglang serving: UP (see checks above)"
  else
    echo "RESULT sglang serving: FAIL; last lines of the server log:"
    grep -a -v -i -E "warn" "$OUT/sglang-server.log" | tail -45 | cut -c1-400
  fi
  grep -a -m3 -i -E "parser flags|tool.call.parser|reasoning.parser" "$OUT/sglang-server.log" | cut -c1-300
  kill $SRV_PID 2>/dev/null; sleep 3
fi

if [[ " $PARTS " == *" 4 "* ]]; then
  echo "=== 4. NeMo Curator"
  srun --overlap --container-image="$IMAGE_SQSH" --container-mounts="$CONT_MOUNTS" --container-mount-home --no-container-remap-root bash -c '
    source '"$CODE_DIR"'/env.sh
    unset PIP_CONSTRAINT VIRTUAL_ENV
    export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
    for py in 3.12 3.11; do
      [[ -x $CURATOR_VENV/bin/python ]] && break
      $UV venv --python $py "$CURATOR_VENV" 2>&1 | tail -2
      if $UV pip install --python "$CURATOR_VENV/bin/python" nemo-curator huggingface_hub pyarrow pandas 2>&1 | tail -12; then
        "$CURATOR_VENV/bin/python" -c "import nemo_curator" 2>/dev/null && break
      fi
      echo "install with python $py did not give an importable nemo_curator"; rm -rf "$CURATOR_VENV"
    done
    "$CURATOR_VENV/bin/python" '"$CODE_DIR"'/setup/curator_info.py 2>&1 | grep -v -E "Warning|warn\(" | tail -70
  ' && echo "RESULT curator: see lines above" || echo "RESULT curator: FAIL"
fi

if [[ -n ${TEL_PID:-} ]]; then
  kill $TEL_PID 2>/dev/null; sleep 1
  echo "=== telemetry file"; f=$(ls "$OUT"/telemetry/*.jsonl | head -1); wc -l "$f"; grep -a note "$f" | cut -c1-300
  sed -n 3p "$f" | cut -c1-1800
fi
echo "[$(date +%T)] probe done"
