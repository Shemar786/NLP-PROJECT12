#!/usr/bin/env bash
# Corrected protocol: read legacy artifacts first, execute only missing keyed work.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
command="${1:-audit}"
dataset="${2:-both}"
dry_run=0
for arg in "$@"; do [[ "$arg" == --dry-run ]] && dry_run=1; done
if [[ "$dataset" == --dry-run ]]; then dataset=both; fi
case "$dataset" in both) datasets=(esconv emotwics);; esconv|emotwics) datasets=("$dataset");; *) echo 'Dataset must be both, esconv or emotwics' >&2;exit 2;; esac
case "$command" in audit|prepare|generate|judge|freeze|metrics|aggregate|capability|all) ;; *) echo 'Usage: bash scripts/run_stage2_remaining.sh {audit|prepare|generate|judge|freeze|metrics|aggregate|capability|all} [both|esconv|emotwics] [--dry-run]' >&2;exit 2;; esac
legacy_root="${LEGACY_ROOT:-results/document_stage2}"
corrected_root="${CORRECTED_ROOT:-results/stage2_corrected}"
if (( ! dry_run )); then
  source scripts/common.sh
  gemma_args
  if [[ "$command" == all || "$command" == metrics ]]; then
    python -c 'import importlib.util; modules=["datasets","bert_score","rouge_score","tqdm"]; missing=[m for m in modules if importlib.util.find_spec(m) is None]; missing and (_ for _ in ()).throw(SystemExit("Missing dependencies: "+", ".join(missing)+". Run: python -m pip install -r requirements-stage2-evaluation.txt"))'
  fi
else
  GEMMA_ARGS=()
fi
shared=(--feature-pooling "${FEATURE_POOLING:-sae_max}" --source "$legacy_root" --root "$corrected_root" --seed "${SEED:-42}" --limit "${TASK_LIMIT:-0}" \
  --batch-size "${BATCH_SIZE:-8}" --judge-batch-size "${JUDGE_BATCH_SIZE:-8}" \
  --metric-batch-size "${METRIC_BATCH_SIZE:-16}" --bootstrap "${BOOTSTRAP:-1000}")
if [[ -n "${CATEGORY_TOP_K:-}" ]]; then
  shared+=(--category-top-k "$CATEGORY_TOP_K")
fi
if [[ -n "${INTENSITY_TOP_K:-}" ]]; then
  shared+=(--intensity-top-k "$INTENSITY_TOP_K")
fi
alphas=( ${ALPHAS:--2 -1 0 1 2} )
run() {
  local phase="$1" ds="$2" split="${3:-validation}"
  local -a invocation=(python stage2_remaining.py "$phase" "${shared[@]}" --dataset "$ds" --split "$split" --alphas "${alphas[@]}" "${GEMMA_ARGS[@]}")
  if [[ "$phase" == capability ]]; then
    invocation=(python stage2_capability.py --dataset "$ds" --root "$corrected_root" \
      --batch-size "${CAPABILITY_BATCH_SIZE:-4}" --profiles-per-condition "${CAPABILITY_PROFILES:-1}" \
      --limit "${CAPABILITY_LIMIT:-0}" --wiki-tokens "${WIKI_TOKENS:-0}" --bootstrap "${BOOTSTRAP:-1000}" \
      --reuse-from "$legacy_root/esconv/capability" --reuse-from "$legacy_root/emotwics/capability" "${GEMMA_ARGS[@]}")
  fi
  if (( dry_run )); then printf '%q ' "${invocation[@]}";printf '\n';return;fi
  case "$phase" in generate|judge|metrics|capability) use_gpu;; esac
  mkdir -p "$corrected_root/logs"
  "${invocation[@]}" 2>&1 | tee -a "$corrected_root/logs/${ds}_${split}_${phase}.log"
}
if [[ "$command" == all ]]; then
  run audit esconv
  for ds in "${datasets[@]}"; do run prepare "$ds";done
  for ds in "${datasets[@]}"; do
    run generate "$ds" validation
    run judge "$ds" validation
    run freeze "$ds" validation
  done
  for ds in "${datasets[@]}"; do
    run generate "$ds" test
    run judge "$ds" test
    run metrics "$ds" test
    run aggregate "$ds" test
    run capability "$ds" test
    run aggregate "$ds" test
  done
  run audit esconv
elif [[ "$command" == audit ]]; then run audit esconv
else
  for ds in "${datasets[@]}";do run "$command" "$ds" "${SPLIT:-test}";done
fi
