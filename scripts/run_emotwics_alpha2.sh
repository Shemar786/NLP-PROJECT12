#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export GPU ENV_NAME
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export ALPHAS='-2 -1 0 1 2'
export SEED=42

for pooling in max frequency; do
  original=results/stage2_corrected
  if [[ "$pooling" == frequency ]]; then original=results/stage2_frequency_k10; fi
  export CORRECTED_ROOT="results/stage2_emotwics_alpha2_$pooling"
  export FEATURE_POOLING="sae_$pooling"
  python stage2_fixed_alpha.py "$original/emotwics" "$CORRECTED_ROOT/emotwics"
  for phase in generate judge aggregate; do
    SPLIT=test bash scripts/run_stage2_remaining.sh "$phase" emotwics
  done
done
