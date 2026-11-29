#!/usr/bin/env bash
# EmoTwiCS max-pooling factor-budget comparison and Stage 2 evaluation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export GPU="${GPU:-4}" ENV_NAME="${ENV_NAME:-nlp12}"
export LEGACY_ROOT="${LEGACY_ROOT:-results/document_stage2}"
export CORRECTED_ROOT="${CORRECTED_ROOT:-results/stage2_frequency_k10}"
export FEATURE_POOLING=sae_frequency CATEGORY_TOP_K=10 INTENSITY_TOP_K=10
export STUDY_ROOT="$CORRECTED_ROOT"
dry=()
mode=emotwics-max
split=validation
recognition_only=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry=(--dry-run) ;;
    --test) split=test ;;
    --recognition-only) recognition_only=1 ;;
    emotwics-max|emotwics-k5|emotwics-k20|frequency) mode="$arg" ;;
    *) echo "Usage: bash run.sh [emotwics-max|emotwics-k5|emotwics-k20|frequency] [--test|--recognition-only] [--dry-run]" >&2; exit 2 ;;
  esac
done

if [[ "$split" == test && "$mode" != emotwics-k5 && "$mode" != emotwics-k20 ]]; then
  echo 'Held-out testing requires an explicit cap: emotwics-k5 or emotwics-k20.' >&2
  exit 2
fi

if (( recognition_only )) && [[ "$mode" == frequency || "$split" == test ]]; then
  echo '--recognition-only is for EmoTwiCS max-pooling validation.' >&2
  exit 2
fi

run_max_budget() (
  k="$1"
  export FEATURE_POOLING=sae_max CATEGORY_TOP_K="$k" INTENSITY_TOP_K="$k"
  if [[ "$k" == 5 ]]; then
    export CORRECTED_ROOT="${EMOTWICS_K5_ROOT:-results/stage2_max_k5}"
  else
    export CORRECTED_ROOT="${EMOTWICS_K20_ROOT:-results/stage2_max_k20}"
  fi
  if (( recognition_only )); then
    if (( ${#dry[@]} )); then
      printf 'STUDY_ROOT=%q SPLIT=validation bash scripts/stage2_study.sh recognize emotwics\n' "$CORRECTED_ROOT"
    else
      STUDY_ROOT="$CORRECTED_ROOT" SPLIT=validation bash scripts/stage2_study.sh recognize emotwics
    fi
  elif [[ "$split" == validation ]]; then
    for phase in prepare generate judge aggregate freeze; do
      SPLIT=validation bash scripts/run_stage2_remaining.sh "$phase" emotwics "${dry[@]}"
    done
  else
    if (( ! ${#dry[@]} )) && [[ ! -s "$CORRECTED_ROOT/emotwics/frozen.json" ]]; then
      echo "Complete validation first: GPU=$GPU bash run.sh emotwics-k$k" >&2
      exit 1
    fi
    for phase in generate judge metrics capability aggregate; do
      SPLIT=test bash scripts/run_stage2_remaining.sh "$phase" emotwics "${dry[@]}"
    done
    if [[ "${RUN_RECOGNITION:-1}" == 1 ]]; then
      if (( ${#dry[@]} )); then
        printf 'STUDY_ROOT=%q SPLIT=test bash scripts/stage2_study.sh recognize emotwics\n' "$CORRECTED_ROOT"
      else
        STUDY_ROOT="$CORRECTED_ROOT" SPLIT=test bash scripts/stage2_study.sh recognize emotwics
      fi
    fi
  fi
)

case "$mode" in
  emotwics-max) run_max_budget 5; run_max_budget 20; exit 0 ;;
  emotwics-k5|emotwics-k20) run_max_budget "${mode#emotwics-k}"; exit 0 ;;
esac

if (( ! ${#dry[@]} )); then
  source scripts/common.sh
  mkdir -p "$CORRECTED_ROOT/logs"
fi

for dataset in esconv emotwics; do
  discovery="${EMOTION_RESULTS:-results}/stage1/$dataset/features_layer17_frequency"
  command=(python stage1_features.py --dataset "$dataset" --layer 17
           --pooling sae_frequency --k 10 --output "$discovery")
  if (( ${#dry[@]} )); then
    printf '%q ' "${command[@]}"
    printf '\n'
  elif [[ -s "$discovery/summary.json" && -s "$discovery/category_features.csv" &&
          -s "$discovery/intensity_features.csv" ]]; then
    echo "Reusing frequency discovery for $dataset at $discovery"
  else
    "${command[@]}" 2>&1 | tee "$CORRECTED_ROOT/logs/${dataset}_frequency_discovery.log"
  fi
done

bash scripts/run_stage2_remaining.sh all both "${dry[@]}"

# Independent prompts assess recognition under the selected interventions.
if [[ "${RUN_RECOGNITION:-1}" == 1 ]]; then
  for dataset in esconv emotwics; do
    for split in validation test; do
      if (( ${#dry[@]} )); then
        printf 'SPLIT=%q bash scripts/stage2_study.sh recognize %q\n' "$split" "$dataset"
      else
        SPLIT="$split" bash scripts/stage2_study.sh recognize "$dataset" 2>&1 |
          tee -a "$CORRECTED_ROOT/logs/${dataset}_${split}_recognition.log"
      fi
    done
  done
fi
