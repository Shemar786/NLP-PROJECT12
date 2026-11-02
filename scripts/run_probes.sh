#!/usr/bin/env bash
# Residual/SAE representation probes on collected activations (results/gemma/).
# Env override: LAYERS="5 12 19" (must match the layers collected by run_gemma_pilot.sh)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
LAYERS="${LAYERS:-5 12 19}"
[[ -f results/gemma/manifest.json ]] || { echo "results/gemma/manifest.json missing; run scripts/run_gemma_pilot.sh first" >&2; exit 1; }
log "run_representation_probes.py --layers $LAYERS"
python run_representation_probes.py --layers $LAYERS 2>&1 | tee logs/run_probes.log
