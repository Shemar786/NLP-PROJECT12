#!/usr/bin/env bash
# Fresh, category-first ESConv protocol. Existing Stage 1 data are read in place.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export EMOTION_STAGE2_ROOT="${EMOTION_STAGE2_ROOT:-results/final_stage2}"
export CONDITIONS="none prompt_gt category_predicted shuffled_label random"
export STEER_UNIT="${STEER_UNIT:-sd}" ALPHAS="${ALPHAS:--2 -1 0 1 2}" RANDOM_SETS=5 SELECTION_METRIC=recognition
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
case "${1:-help}" in
  validation)
    SPLIT=validation N="${N_VAL:-100}" bash scripts/stage2_generate.sh
    SPLIT=validation bash scripts/stage2_judge.sh
    SPLIT=validation bash scripts/stage2_recognition.sh
    SPLIT=validation bash scripts/stage2_analyze.sh
    ;;
  validation-repair)
    python stage2_judge.py --split validation --reparse-only
    SPLIT=validation bash scripts/stage2_analyze.sh
    ;;
  test-repair)
    python stage2_judge.py --split test --reparse-only
    SPLIT=test bash scripts/stage2_analyze.sh
    python stage2_link_analysis.py --bootstrap "${BOOTSTRAP:-5000}"
    ;;
  test)
    SPLIT=test N="${N_TEST:-193}" bash scripts/stage2_generate.sh
    SPLIT=test bash scripts/stage2_judge.sh
    SPLIT=test bash scripts/stage2_recognition.sh
    SPLIT=test bash scripts/stage2_analyze.sh
    python stage2_link_analysis.py --bootstrap "${BOOTSTRAP:-5000}"
    ;;
  pilot|human)
    split=test; folder=human_eval; n="${HUMAN_N:-100}"
    if [[ "$1" == pilot ]]; then split=validation; folder=human_pilot; n="${PILOT_N:-20}"; fi
    python stage2_human_eval.py build --split "$split" --folder "$folder" --n "$n" --raters "${RATERS:-3}" \
      --comparisons category_predicted:none category_predicted:random_0 category_predicted:prompt_gt
    ;;
  pilot-score|score)
    folder=human_eval; [[ "$1" == pilot-score ]] && folder=human_pilot
    python stage2_human_eval.py score --folder "$folder" --bootstrap "${BOOTSTRAP:-5000}" \
      --minimum-effect "${MINIMUM_EFFECT:-0.3}" --alpha "${POWER_ALPHA:-0.016666666666666666}"
    if [[ "$1" == score ]]; then python stage2_link_analysis.py --human-folder human_eval --bootstrap "${BOOTSTRAP:-5000}"; fi
    ;;
  *)
    echo 'Usage: bash scripts/stage2_final.sh {validation|validation-repair|test-repair|pilot|pilot-score|test|human|score}'
    echo "Outputs: $EMOTION_STAGE2_ROOT (Stage 1 remains in results/stage1)"
    ;;
esac
