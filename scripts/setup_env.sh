#!/usr/bin/env bash
# Create the conda env from the pinned lock file (Python 3.13).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-nlp12}"
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" python=3.13 pip
fi
conda activate "$ENV_NAME"
python -m pip install --disable-pip-version-check -r "$ROOT/requirements-lock.txt" -r "$ROOT/requirements-analysis.txt"
python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python ($ENV_NAME)"
python -c "import torch,sklearn,transformers;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'| sklearn',sklearn.__version__,'| transformers',transformers.__version__)"
