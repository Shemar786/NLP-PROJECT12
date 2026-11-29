#!/usr/bin/env bash
# Document-aligned study. Separate roots preserve all legacy results and Stage 1 artifacts.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
command="${1:-help}"
dataset="${2:-emotwics}"
study_root="${STUDY_ROOT:-results/document_stage2}"
common=(--dataset "$dataset" --root "$study_root" --layer 17 --k "${K:-10}" --seed "${SEED:-42}" \
  --random-sets "${RANDOM_SETS:-5}" --max-new-tokens "${MAX_NEW_TOKENS:-80}" --bootstrap "${BOOTSTRAP:-2000}")
alphas=( ${ALPHAS:--2 -1 0 1 2} )
gemma_args
case "$command" in
  prepare)
    python stage2_study.py prepare "${common[@]}"
    ;;
  validation|test)
    split="$command"; count="${N_VAL:-100}"
    [[ "$split" == test ]] && count="${N_TEST:-193}"
    use_gpu
    python stage2_study.py generate "${common[@]}" --split "$split" --n "$count" --alphas "${alphas[@]}" "${GEMMA_ARGS[@]}"
    python stage2_study.py judge "${common[@]}" --split "$split" --device "$DEVICE" \
      --judge-model "${JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}" --judge-revision "${JUDGE_REVISION:-main}"
    python stage2_study.py analyze "${common[@]}" --split "$split"
    if [[ "$split" == validation ]]; then python stage2_study.py freeze "${common[@]}" --split validation; fi
    ;;
  capability)
    use_gpu
    python stage2_capability.py --dataset "$dataset" --root "$study_root" \
      --batch-size "${CAPABILITY_BATCH_SIZE:-4}" --scoring "${CAPABILITY_SCORING:-batched}" \
      --output "${CAPABILITY_OUTPUT:-capability}" --profiles-per-condition "${CAPABILITY_PROFILES:-1}" \
      --limit "${CAPABILITY_LIMIT:-0}" --wiki-tokens "${WIKI_TOKENS:-0}" \
      --context "${CAPABILITY_CONTEXT:-1024}" --stride "${CAPABILITY_STRIDE:-512}" \
      --bootstrap "${BOOTSTRAP:-2000}" --seed "${SEED:-42}" "${GEMMA_ARGS[@]}"
    ;;
  judge|analyze|freeze|recognize|generate)
    split="${SPLIT:-validation}"
    extra=(--split "$split")
    case "$command" in
      judge) use_gpu; extra+=(--device "$DEVICE" --judge-model "${JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}" --judge-revision "${JUDGE_REVISION:-main}");;
      generate) use_gpu; extra+=(--n "${N:-100}" --alphas "${alphas[@]}" "${GEMMA_ARGS[@]}");;
      recognize) use_gpu; extra+=("${GEMMA_ARGS[@]}");;
    esac
    python stage2_study.py "$command" "${common[@]}" "${extra[@]}"
    ;;
  *) echo 'Usage: bash scripts/stage2_study.sh {prepare|validation|test|generate|judge|analyze|freeze|recognize|capability} {emotwics|esconv}';;
esac
