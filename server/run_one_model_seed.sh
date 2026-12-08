#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"

MODEL=${1:?Usage: bash server/run_one_model_seed.sh MODEL SEED [DEVICE]}
SEED=${2:?Usage: bash server/run_one_model_seed.sh MODEL SEED [DEVICE]}
DEVICE=${3:-auto}

python - <<'PY'
import sys
from importlib.metadata import version

import torch

print(f"Python: {sys.executable}")
print(f"PyTorch: {torch.__version__}")
print(f"segmentation-models-pytorch: {version('segmentation-models-pytorch')}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU is visible to PyTorch; device=auto will use the CPU.")
PY

python scripts/run_matrix.py --models "${MODEL}" --seeds "${SEED}" --device "${DEVICE}"
