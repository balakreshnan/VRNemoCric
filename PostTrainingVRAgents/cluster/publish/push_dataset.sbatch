#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:20:00
#SBATCH -J general_sa-agentic-rhea.pushdata
# Write the dataset card and upload $AG_DATA/hf to the PUBLIC Hugging Face dataset repo $HF_DATASET_REPO.
# Export: DRY=1 to write the card and list the files without uploading.
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/agentic-vr}/env.sh"
if [[ -f "$SECRETS_FILE" ]]; then set -a; source "$SECRETS_FILE"; set +a; fi
flag=""; [[ ${DRY:-0} == 1 ]] && flag="--dry-run"
srun --container-image="$IMAGE_SQSH" --container-mounts="$CONT_MOUNTS" --no-container-remap-root --container-env=HF_TOKEN \
  "$CURATOR_VENV/bin/python" "$CODE_DIR/publish/push_dataset.py" "$AG_DATA/hf" "$HF_DATASET_REPO" $flag
echo "[$(date +%T)] push dataset exit code $?"
