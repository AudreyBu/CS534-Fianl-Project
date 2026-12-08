#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"
PYTHON_COMMAND=${PYTHON_COMMAND:-python3}
"${PYTHON_COMMAND}" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10 or newer is required"'
"${PYTHON_COMMAND}" -m venv .venv

python -m pip install --upgrade pip

if ! python -c "import torch, torchvision" >/dev/null 2>&1; then
    if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
        python -m pip install torch torchvision --index-url "${TORCH_INDEX_URL}"
    else
        python -m pip install torch torchvision
    fi
fi
python -m pip install -r requirements.txt
python scripts/verify_setup.py --models

echo "Setup complete. Activate with: source .venv/bin/activate"
