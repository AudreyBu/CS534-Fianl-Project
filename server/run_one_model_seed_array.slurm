#!/usr/bin/env bash
#SBATCH --job-name=busbra-one-model-seed
#SBATCH --partition=zubweek
#SBATCH --output=server/logs/%A_%a.out
#SBATCH --array=0-23%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00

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
