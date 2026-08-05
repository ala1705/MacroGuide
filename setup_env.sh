#!/usr/bin/env bash
# Create the MacroGuide conda environment.
#
#   ./setup_env.sh                     # MacroGuideEnv, current libraries
#   ./setup_env.sh --repro             # MacroGuideRepro, pins from requirements-lock.txt
#   ./setup_env.sh [--repro] MY_NAME   # a different env name
#
# Use --repro when reproducing the paper's numbers: persistence output shifts
# with the torch/torch-topological pairing.
#
# Requires Linux x86_64 and an NVIDIA driver matching the CUDA build below.
set -euo pipefail

MODE="generic"
ENV_NAME=""
for arg in "$@"; do
    case "$arg" in
        --repro|--reproduce) MODE="repro" ;;
        --generic)           MODE="generic" ;;
        -*) echo "unknown flag: $arg" >&2; exit 2 ;;
        *)  ENV_NAME="$arg" ;;
    esac
done

if [ -z "$ENV_NAME" ]; then
    if [ "$MODE" = "repro" ]; then ENV_NAME="MacroGuideRepro"; else ENV_NAME="MacroGuideEnv"; fi
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_TAG="${MACROGUIDE_CUDA:-cu121}"   # override for a different CUDA build

echo "=== MacroGuide setup: mode=$MODE env=$ENV_NAME cuda=$CUDA_TAG ==="

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if [ "$MODE" = "repro" ]; then
    conda create -n "$ENV_NAME" python=3.10 -y
else
    conda create -n "$ENV_NAME" python=3.11 -y
fi
conda activate "$ENV_NAME"

if [ "$MODE" = "repro" ]; then
    # --- exact pins ---
    pip install torch==2.1.2 torchvision==0.16.2 \
        --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
    pip install torch_scatter torch_sparse torch_cluster \
        -f "https://data.pyg.org/whl/torch-2.1.2+${CUDA_TAG}.html"
    # Everything else, exactly as frozen
    pip install -r "$REPO_DIR/requirements-lock.txt"
else
    # --- widest ranges that work ---
    # torch first: the PyG extensions compile against whatever lands here
    pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

    # torch_scatter and torch_cluster are not installed: macroguide.compat
    # routes the scatter ops through torch_geometric.utils, and nothing on the
    # sampling path calls knn_graph or radius_graph.

    pip install -r "$REPO_DIR/requirements.txt"
fi

# MacroGuide itself, editable, so src/ imports from anywhere
pip install -e "$REPO_DIR" --no-deps

python - <<'PY'
import torch, torch_geometric
from torch_topological.nn import VietorisRipsComplex
from macroguide.compat import scatter_sum, scatter_softmax
import rdkit, numpy, macroguide
print("torch          ", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
print("torch_geometric", torch_geometric.__version__)
print("rdkit          ", rdkit.__version__)
print("numpy          ", numpy.__version__)
print("macroguide     ", macroguide.__version__)

# Call the scatter ops rather than importing them: the import succeeds even
# where the backing implementation raises.
idx = torch.tensor([0, 0, 1])
assert scatter_sum(torch.ones(3), idx, dim=0).tolist() == [2.0, 1.0]
assert scatter_softmax(torch.zeros(3), idx, dim=0).tolist() == [0.5, 0.5, 1.0]
print("scatter ops     ok")

# Smoke-test the persistence layer on a ring
import math
ring = torch.tensor([[math.cos(t), math.sin(t), 0.0]
                     for t in [i * 2 * math.pi / 12 for i in range(12)]])
out = VietorisRipsComplex(dim=1, p=2, keep_infinite_features=False)([ring])
print("H1 features on a 12-gon:", len(out[0][1].diagram))
print("OK")
PY

echo
echo "Environment '$ENV_NAME' ready.  conda activate $ENV_NAME"
