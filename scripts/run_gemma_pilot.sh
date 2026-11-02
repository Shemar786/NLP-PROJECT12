#!/usr/bin/env bash
# Gemma-2-2B + Gemma Scope SAE activation collector -> results/gemma/
# Needs results/splits.json + data/processed.json (scripts/run_esconv.sh) and licensed Gemma access
# (huggingface-cli login with HF_HOME=cache/huggingface) or a local MODEL_DIR.
# Env overrides: LAYERS="5 12 19"  LIMIT=5 (per category per split, 0 = all)  DEVICE=auto|cpu  MAX_TOKENS=128  SEED=42
#                MODEL_DIR=weights/google--gemma-2-2b  SAE_DIR=weights/google--gemma-scope-2b-pt-res
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
LAYERS="${LAYERS:-5 12 19}"; LIMIT="${LIMIT:-5}"; DEVICE="${DEVICE:-auto}"; MAX_TOKENS="${MAX_TOKENS:-128}"; SEED="${SEED:-42}"
MODEL_DIR="${MODEL_DIR:-}"; SAE_DIR="${SAE_DIR:-}"
[[ -z "$SAE_DIR" && -f weights/google--gemma-scope-2b-pt-res/download_manifest.json ]] && SAE_DIR=weights/google--gemma-scope-2b-pt-res
[[ -z "$MODEL_DIR" && -f weights/google--gemma-2-2b/download_manifest.json ]] && MODEL_DIR=weights/google--gemma-2-2b
for f in data/processed.json results/splits.json; do
  [[ -f $f ]] || { echo "$f missing; run scripts/run_esconv.sh first" >&2; exit 1; }
done
log "Synthetic JumpReLU self-test"
python run_gemma_pilot.py --self-test
args=(--device "$DEVICE" --layers $LAYERS --limit "$LIMIT" --max-tokens "$MAX_TOKENS" --seed "$SEED")
[[ -n "$MODEL_DIR" ]] && args+=(--model-dir "$MODEL_DIR")
[[ -n "$SAE_DIR" ]] && args+=(--sae-dir "$SAE_DIR")
log "run_gemma_pilot.py ${args[*]}"
python run_gemma_pilot.py "${args[@]}" 2>&1 | tee "logs/gemma_pilot_L${LAYERS// /-}_limit${LIMIT}.log"
