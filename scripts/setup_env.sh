#!/usr/bin/env bash
# Create the project environment on a Linux machine or cluster login node.
#   bash scripts/setup_env.sh            # CUDA 12.6 build of torch
#   CUDA=cpu bash scripts/setup_env.sh   # CPU-only build
# Load your cluster's Python module first if it has one (e.g. `module load python/3.11`).
set -euo pipefail

CUDA="${CUDA:-cu126}"
ENV_DIR="${ENV_DIR:-.venv}"

python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch --index-url "https://download.pytorch.org/whl/${CUDA}"
python -m pip install -e ".[dev]"

python - <<'EOF'
import torch, torch_geometric
print("torch", torch.__version__, "| PyG", torch_geometric.__version__, "| CUDA available:", torch.cuda.is_available())
EOF
