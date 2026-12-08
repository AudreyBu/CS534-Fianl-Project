#!/usr/bin/env bash
#SBATCH --job-name=busbra-one-model-seed
#SBATCH --array=0-23%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=16:00:00
#SBATCH --output=server/logs/%A_%a.out
#SBATCH --error=server/logs/%A_%a.err

set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"
: "${MODEL:?Set MODEL to one configured model name}"
: "${SEED:?Set SEED to one integer seed}"

python scripts/run_matrix.py \
  --models "${MODEL}" \
  --seeds "${SEED}" \
  --array-index "${SLURM_ARRAY_TASK_ID}" \
  --device cuda
