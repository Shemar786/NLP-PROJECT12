#!/usr/bin/env bash
# ESConv pipeline: lexical baselines -> Gemma/SAE activations -> representation probes.
# Usage: scripts/run_esconv.sh [STAGE ...]   STAGE = baselines | gemma | probes | all  (default: baselines)
#   scripts/run_esconv.sh                     # 5-seed lexical baselines -> results/
#   LIMIT=5 scripts/run_esconv.sh gemma probes
# Gemma/probe settings (LAYERS, LIMIT, DEVICE, MODEL_DIR, SAE_DIR, ...) are read by run_gemma_pilot.sh / run_probes.sh.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DIR="$ROOT/scripts"
stages=("${@:-baselines}")
[[ " ${stages[*]} " == *" all "* ]] && stages=(baselines gemma probes)
[[ -f data/ESConv.json ]] || "$DIR/prepare_esconv.sh"
for stage in "${stages[@]}"; do
  case "$stage" in
    baselines) log "ESConv baselines"; python run_baselines.py 2>&1 | tee logs/esconv_baselines.log ;;
    gemma)     "$DIR/run_gemma_pilot.sh" ;;
    probes)    "$DIR/run_probes.sh" ;;
    *) echo "Unknown stage: $stage (use baselines | gemma | probes | all)" >&2; exit 1 ;;
  esac
done
