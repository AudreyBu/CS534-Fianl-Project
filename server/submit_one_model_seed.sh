#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"
MODEL=${1:?Usage: bash server/submit_one_model_seed.sh MODEL SEED}
SEED=${2:?Usage: bash server/submit_one_model_seed.sh MODEL SEED}
sbatch --export=ALL,MODEL="${MODEL}",SEED="${SEED}" server/run_one_model_seed_array.slurm
