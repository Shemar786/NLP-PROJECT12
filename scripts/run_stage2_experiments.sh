#!/usr/bin/env bash
# Complete the document-aligned Stage 2 study sequentially on one GPU.
# Re-run with identical settings to resume; child scripts validate saved protocols.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

usage() {
  cat <<'HELP'
Usage: bash scripts/run_stage2_experiments.sh [remaining|all|smoke|capability] [--dry-run]

remaining (default): corrected reuse-first protocol, including true oracle steering.
all (legacy): prepare -> validation/freeze -> test -> recognition -> capability.
capability:    only capability benchmarks for existing frozen tests, both datasets.
smoke:         the same workflow with two conversations, one random set, and
               alpha 0/1, in a separate <STUDY_ROOT>_smoke directory.
--dry-run:     print commands without activating conda or running experiments.

Settings (environment variables):
  GPU=1                         Physical GPU index; DEVICE=cpu for CPU execution
  STUDY_ROOT=results/document_stage2
  K=10 SEED=42 RANDOM_SETS=5 ALPHAS='-2 -1 0 1 2'
  N_VAL=100 N_TEST_ESCONV=193 N_TEST_EMOTWICS=200
  MAX_NEW_TOKENS=80 BOOTSTRAP=2000
  RUN_CAPABILITY=1              Set 0 to skip capability benchmarks
  CAPABILITY_PROFILES=1         Frozen profiles per condition; 0=all unique
  CAPABILITY_LIMIT=0 WIKI_TOKENS=0  0=full benchmark; positive=subset diagnostic
  RUN_ABLATIONS=0                Set 1 for additional k=5,20,50 full studies
  ABLATION_KS='5 20 50'          Counts are capped by strict feature availability
  ENV_NAME=nlp12 MODEL_DIR=... SAE_DIR=... JUDGE_MODEL=...

Example:
  GPU=0 bash scripts/run_stage2_experiments.sh
  GPU=0 bash scripts/run_stage2_experiments.sh smoke
  bash scripts/run_stage2_experiments.sh --dry-run

Human ratings require people to complete sheets and are not run automatically.
Logs and outputs are saved inside STUDY_ROOT. Keep settings fixed when resuming.
HELP
}

mode=remaining
dry_run=0
for argument in "$@"; do
  case "$argument" in
    remaining|all|smoke|capability) mode="$argument" ;;
    --dry-run) dry_run=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $argument" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ "$mode" == remaining ]]; then
  forwarded=()
  (( dry_run )) && forwarded+=(--dry-run)
  exec bash scripts/run_stage2_remaining.sh all both "${forwarded[@]}"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export GPU="${GPU:-1}" DEVICE="${DEVICE:-cuda}"
export STUDY_ROOT="${STUDY_ROOT:-results/document_stage2}"
export K="${K:-10}" SEED="${SEED:-42}"
export RANDOM_SETS="${RANDOM_SETS:-5}" ALPHAS="${ALPHAS:--2 -1 0 1 2}"
export N_VAL="${N_VAL:-100}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-80}" BOOTSTRAP="${BOOTSTRAP:-2000}"
test_esconv="${N_TEST_ESCONV:-193}"
test_emotwics="${N_TEST_EMOTWICS:-200}"
run_ablations="${RUN_ABLATIONS:-0}"

if [[ "$mode" == smoke ]]; then
  export STUDY_ROOT="${STUDY_ROOT}_smoke"
  export N_VAL=2 RANDOM_SETS=1 ALPHAS='0 1' BOOTSTRAP=100
  test_esconv=2
  test_emotwics=2
  run_ablations=0
  export CAPABILITY_LIMIT=2 WIKI_TOKENS=128 CAPABILITY_PROFILES=1
fi

run_step() {
  local phase="$1" dataset="$2"
  local -a invocation=(bash scripts/stage2_study.sh "$phase" "$dataset")
  if [[ "$phase" == test ]]; then
    local count="$test_emotwics"
    [[ "$dataset" == esconv ]] && count="$test_esconv"
    invocation=(env "N_TEST=$count" "${invocation[@]}")
  elif [[ "$phase" == recognize ]]; then
    invocation=(env SPLIT=test "${invocation[@]}")
  fi
  printf '\n[%s] %s / %s (root=%s, k=%s)\n' "$(date '+%F %T')" "$dataset" "$phase" "$STUDY_ROOT" "$K"
  if (( dry_run )); then
    printf '%q ' "${invocation[@]}"
    printf '\n'
  else
    mkdir -p "$STUDY_ROOT/logs"
    "${invocation[@]}" 2>&1 | tee -a "$STUDY_ROOT/logs/${dataset}_${phase}.log"
  fi
}

run_study() {
  # Finish validation for both datasets before running either held-out test.
  local phase dataset
  # Capability preservation belongs to the standard experiment sequence.
  local -a phases=(prepare validation test recognize capability)
  if [[ "${RUN_CAPABILITY:-1}" == 0 ]]; then phases=(prepare validation test recognize); fi
  if [[ "$mode" == capability ]]; then phases=(capability); fi
  for phase in "${phases[@]}"; do
    for dataset in esconv emotwics; do
      run_step "$phase" "$dataset"
    done
  done
}

printf 'Mode=%s GPU=%s DEVICE=%s ROOT=%s K=%s SEED=%s\n' "$mode" "$GPU" "$DEVICE" "$STUDY_ROOT" "$K" "$SEED"
printf 'Validation N=%s; test N: ESConv=%s, EmoTwiCS=%s; alphas=%s; random sets=%s\n' \
  "$N_VAL" "$test_esconv" "$test_emotwics" "$ALPHAS" "$RANDOM_SETS"
run_study

if [[ "$run_ablations" == 1 ]]; then
  main_root="$STUDY_ROOT"
  main_k="$K"
  read -r -a ablation_counts <<< "${ABLATION_KS:-5 20 50}"
  for count in "${ablation_counts[@]}"; do
    [[ "$count" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid ablation k: $count" >&2; exit 2; }
    [[ "$count" == "$main_k" ]] && continue
    export K="$count" STUDY_ROOT="${main_root}_k${count}"
    run_study
  done
  export K="$main_k" STUDY_ROOT="$main_root"
fi

if (( dry_run )); then
  echo 'Dry run complete; no experiments were executed.'
else
  printf '\nAutomated experiments completed. Results: %s/{esconv,emotwics}/test/\n' "$STUDY_ROOT"
  echo 'Inspect quality_table.csv, analysis.json, recognition_summary.json, and failure_cases.jsonl.'
  echo 'Capability metrics: <dataset>/capability/summary.json (fixed-intervention replay).'
  echo 'Optional human evaluation commands: STAGE2_EXPERIMENTS.md.'
fi
