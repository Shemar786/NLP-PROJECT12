#!/usr/bin/env bash
# Stage 1c: category- and intensity-related SAE features at the selected layer
# -> results/stage1/<dataset>/features_layer<L>/ (CSVs, feature_sets.json for steering, top contexts). CPU only.
# Env: DATASETS="esconv emotwics"  LAYER (default: selected)  POOLING (default: selected)  K=8  PERMUTATIONS=1000
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS="${DATASETS:-esconv emotwics}"; K="${K:-8}"; PERMUTATIONS="${PERMUTATIONS:-1000}"
extra=(); [[ -n "${LAYER:-}" ]] && extra+=(--layer "$LAYER"); [[ -n "${POOLING:-}" ]] && extra+=(--pooling "$POOLING")
for ds in $DATASETS; do
  log "features $ds ${extra[*]}"
  python stage1_features.py --dataset "$ds" --k "$K" --permutations "$PERMUTATIONS" "${extra[@]}" 2>&1 | tee "$LOG_DIR/stage1_features_${ds}.log"
done
