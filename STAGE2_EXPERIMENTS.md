# Stage 2 experiments from the supplied task document


## One-command automated runner

```bash
cd /data/hyojin/NLP-PROJECT12
GPU=1 bash scripts/run_stage2_experiments.sh
```

This runs preparation, validation/judging/freezing, test/judging/analysis, and test recognition for both datasets sequentially. Logs are appended under `results/document_stage2/logs`. It stops on the first failure; rerun with identical settings to resume. Human annotations remain a separate manual step.

```bash
# Preview commands without starting jobs:
bash scripts/run_stage2_experiments.sh --dry-run

# Small execution check, isolated in results/document_stage2_smoke:
GPU=1 bash scripts/run_stage2_experiments.sh smoke

# Include additional prespecified k=5,20,50 studies in separate roots:
GPU=1 RUN_ABLATIONS=1 bash scripts/run_stage2_experiments.sh
```

The optional ablations run complete frozen studies for every requested k. If choosing a single primary k instead, follow the validation-only ablation commands below before testing. Use `--help` to see environment overrides and sample counts. Smoke settings use two conversations, one random set, and alpha 0/1; they are not final research results.

## Audit and implementation

The saved layer-17/max-pooling feature summaries match the document exactly: ESConv category-only 138, intensity-only 0, shared 0; EmoTwiCS category-only 359, intensity-only 268, shared 49. Existing `stage2_final.sh` is an ESConv category/recognition study. Its results cannot fill the document's EmoTwiCS, joint-steering, or overall-quality cells: the old judge scores coherence instead of overall quality, and its feature sets may include explicitly relaxed fallbacks.

`stage2_study.py` and `scripts/stage2_study.sh` implement the document study in **results/document_stage2**, preserving the old scripts, results and Stage 1 files. Reused: dataset loaders and splits, sparse activations, training token statistics, Gemma/Gemma Scope loading, residual-post steering hook, category probes, likelihood scoring, and paired bootstrap helpers.

| Document experiment | Implementation / output |
|---|---|
| 1. Feature validation | `prepare`: strict membership, top train/validation examples, per-category/arousal distributions, saved train/validation AUROC and within-category correlation statistics |
| 2. Steering | `generate`: vanilla, predicted-category, random controls, two oracle prompts; intensity/joint where strict features exist |
| 3. Response quality | `judge`, `analyze`: four pointwise dimensions and blinded randomized pairwise judgments, paired intervals |
| 4. Intensity dependence | `analyze`: low 1–2, medium 3, high 4–5 tables, retaining each dataset's intensity construct |
| 5. Ablations | validation alpha grid includes amplification, zero and suppression; separate roots for feature-count/seed experiments |
| 6. Recognition | `recognize`: native multilabel or single-label category metrics, intensity CCC/Pearson/MAE, paired metric-difference intervals and exploratory empathy associations |
| 7. Failure analysis | `failure_cases.jsonl`: inputs, vanilla/steered responses, four score differences, review flags; human interpretation still required |

## Important protocol choices

- Layer **17 is zero-indexed decoder block output**, using the Stage 1 SAE `layer_17/width_16k/average_l0_77`. Max pooling is for feature discovery, not a modification to the residual hook. Steering is `z' = max(z + coefficient × training SD, 0)` and adds `(z'−z)W_dec`, preserving reconstruction error.
- `prepare` reads the saved feature CSVs and thresholds; it never overwrites Stage 1 or fills missing strict sets with exploratory features. CSVs contain at most the saved top 300 statistics: k is capped by strict availability in those files, not assumed to cover all 16k features.
- Main study default **k=10**: ESConv has ten per supported category and none for disgust/shame; EmoTwiCS has ten per category except Neutral (six), plus ten intensity features. Top k refers to each category set and the total intensity set. A multilabel union or joint set can contain more than k features. Shared features combine signed contributions.
- Category routing uses a training-fitted probe over 128 training-ranked SAE columns; C is selected by validation Macro-F1. EmoTwiCS uses all predicted positive labels with threshold 0.5; overlapping features are deduplicated. An empty prediction or unavailable strict category produces no category intervention, recorded through the feature list. Gold held-out annotations are only used in oracle prompts and evaluation.
- Intensity steering is a fixed signed feature direction, not gold-arousal-conditioned routing. Positive alpha increases positive-association features and decreases negative-association features; negative alpha reverses this. Gold arousal is used only for evaluation grouping and the oracle joint prompt.
- Random controls match the joint set on EmoTwiCS and the category set on ESConv: same feature count, training activation-frequency bins, coefficient-weighted diagonal perturbation norm. This is approximate magnitude matching; inspect recorded realized `steer_delta_norm` too. Five random sets are retained, and the analyzer also compares the main treatment with their per-conversation average.
- Each split samples **one task per conversation**, uniformly sampling conversations, then one annotated customer turn. This keeps bootstrap units independent at the available conversation level and avoids treating several turns as independent samples. The sample is not guaranteed to balance categories/arousal. Input is the same situation/opening text (ESConv) or current customer turn (EmoTwiCS) used in Stage 1. This is a current-input response-completion study, not full-history interactive evaluation. No future operator/customer turns are supplied.
- Validation selects each treatment alpha by the equal-weight mean of the four judge scores; ties favor smaller absolute alpha. Zero is a valid selected setting. Random controls inherit joint alpha on EmoTwiCS, category alpha on ESConv. This quality-based selector differs from the older recognition-selected ESConv protocol; report them separately.
- ESConv intensity and joint steering are **unavailable** under the document's strict criteria. Oracle category+initial-intensity prompting is still available as an information reference. Do not label absent conditions as measured null effects.
- Judge scores: empathy, appropriateness, helpfulness, overall quality, all 1–5. The model sees neither condition names nor gold labels. Pairwise order is deterministic randomized A/B, ties allowed. The actual judge revision is pinned in the run config and reused on resume. Test includes category/intensity/joint vs vanilla where available, joint vs category, joint vs both oracle prompts, joint vs each random set.
- Recognition is an independent prompt task using exactly the generated item's feature indices and coefficients. EmoTwiCS uses per-label yes/no likelihood choices, avoiding a single-label conversion. UAR is macro positive-label recall. Intensity is the argmax over 1–5 likelihoods; no gold routing. Recognition prompts are zero-shot and differ from supportive-response prompts. Null recognition changes, unequal token lengths and model prompt sensitivity remain limitations.
- Intervals are descriptive paired conversation bootstrap intervals, unadjusted for multiple endpoints. Constant/single-example cells cannot support reliable inference. Associations between exact recognition changes and empathy changes are exploratory and do not establish mediation. The analysis supplies review candidates, not automatic diagnoses of hallucination or exaggerated empathy.

## 1. Prepare and inspect feature validation

Run from the project directory. Wrappers activate `nlp12` automatically. Choose a free physical GPU; the examples use GPU 1. The main root and settings must remain consistent across steps.

```bash
cd /data/hyojin/NLP-PROJECT12
export GPU=1
export STUDY_ROOT=results/document_stage2
export K=10
export SEED=42
export ALPHAS='-2 -1 0 1 2'
export RANDOM_SETS=5
export MAX_NEW_TOKENS=80

bash scripts/stage2_study.sh prepare esconv
bash scripts/stage2_study.sh prepare emotwics

cat "$STUDY_ROOT/esconv/availability.json"
cat "$STUDY_ROOT/emotwics/availability.json"
```

Inspect `feature_examples.json`, `feature_validation.csv`, `intensity_validation.csv` (EmoTwiCS), and `activation_distributions.csv` under each dataset directory before interpretation. Category train/validation AUROC and within-category intensity correlation columns report stability. Multi-label category distribution rows overlap. Do not assign mechanistic feature names from statistics alone.

Preparation has already been executed locally for the main root. It is safe to repeat with identical settings. No GPU runs have been performed for this new protocol during implementation.

## 2. Validation sweep, quality evaluation, and freezing

```bash
N_VAL=100 bash scripts/stage2_study.sh validation esconv
N_VAL=100 bash scripts/stage2_study.sh validation emotwics
```

Each command runs generation → four-dimensional judge → pairwise analysis/figures → freeze. Validation can be expensive: EmoTwiCS has three treatment sweeps plus five random sweeps over five alpha values. Runs are sequential and resumable, not parallel GPU jobs. Start a small smoke study under a **different** root if needed:

```bash
STUDY_ROOT=results/document_stage2_smoke N_VAL=2 bash scripts/stage2_study.sh prepare emotwics
STUDY_ROOT=results/document_stage2_smoke N_VAL=2 bash scripts/stage2_study.sh validation emotwics
```

The smoke run verifies execution, not scientific performance. Do not freeze its settings for the main study.

Inspect these main-study outputs:

```bash
cat "$STUDY_ROOT/esconv/frozen.json"
cat "$STUDY_ROOT/emotwics/frozen.json"
```

Also inspect `validation/quality_table.csv`, `analysis.json`, `quality_by_strength.pdf`, and sampled responses. Make any prompt/rubric changes before final testing, in a new root with fresh validation. Do not reuse older `results/final_stage2/frozen_config.json` here.

## 3. Frozen held-out test

Only after fixing the validation configuration:

```bash
N_TEST=193 bash scripts/stage2_study.sh test esconv
N_TEST=200 bash scripts/stage2_study.sh test emotwics
```

`N_TEST` counts conversations and is capped at available manifest/split coverage. Judge and analysis are included. Settings, validation hashes, model revision and SAE provenance are checked. Report sample counts actually stored in `test/protocol.json`.

Main outputs under `$STUDY_ROOT/{esconv,emotwics}/test/`:

- `generations.jsonl`: responses, conditions/alphas, source IDs, gold labels/intensity, predicted labels, feature indices, coefficients and realized norms.
- `judgments.jsonl`, `preferences.jsonl`: four pointwise scores, pairwise outcomes and raw judge output.
- `quality_table.csv`, `analysis.json`: overall and intensity-group means/CIs, paired effects, win/tie/loss rates and half-tie preference intervals.
- `quality_by_strength.pdf` / `.png`: score versus alpha plots (validation is the strength sweep; test displays frozen settings).
- `failure_cases.jsonl`: complete paired examples and provisional flags. Review examples across category/arousal strata and record qualitative findings manually.

## 4. Recognition and association with empathy

```bash
SPLIT=test bash scripts/stage2_study.sh recognize esconv
SPLIT=test bash scripts/stage2_study.sh recognize emotwics
```

These are independent model runs and can take substantial time because they score multiple candidate continuations. Outputs: `recognition.jsonl`, `recognition_summary.json`, `recognition_empathy_links.csv`, `recognition_empathy_association.json`. All non-oracle generation conditions are included. Recognition summaries have Macro-F1/UAR, intensity CCC/Pearson/Spearman/MAE and paired metric-change intervals. Optional validation recognition:

```bash
SPLIT=validation bash scripts/stage2_study.sh recognize emotwics
```

## 5. Feature-count and seed ablations

Separate roots prevent changing a locked study. The same positive/negative/zero alpha grid tests steering strength and direction. Run k=5/20/50 studies as resources permit; k=10 is the main study. Counts are capped at strict availability, which must be reported for each condition.

```bash
for k in 5 20 50; do
  STUDY_ROOT="results/document_stage2_k${k}" K="$k" bash scripts/stage2_study.sh prepare emotwics
  STUDY_ROOT="results/document_stage2_k${k}" K="$k" N_VAL=100 bash scripts/stage2_study.sh validation emotwics
 done
```

Choose the primary k from validation **before** inspecting its test. If all preregistered k conditions are reported as ablations, evaluate each frozen configuration and account for multiple comparisons:

```bash
for k in 5 20 50; do
  STUDY_ROOT="results/document_stage2_k${k}" K="$k" N_TEST=200 bash scripts/stage2_study.sh test emotwics
 done
```

For additional sampling/random-control seeds, repeat prepare → validation → test under a distinct root with, for example, `SEED=43 STUDY_ROOT=results/document_stage2_seed43`. Existing Stage 1 splits and training statistics remain fixed. This varies sample/control randomization, not independent model training or dataset split seeds.

## 6. Optional human subset using matching four dimensions

The standalone sheet generator supports `--rubric stage2` for the same four judge dimensions. For example, select 50 test conversations for joint versus vanilla on EmoTwiCS:

```bash
source /data/hyojin/anaconda3/etc/profile.d/conda.sh
conda activate nlp12
python evaluate_responses.py build --dataset emotwics --rubric stage2 \
  --input "$STUDY_ROOT/emotwics/test/generations.jsonl" \
  --condition joint --reference none --n 50 \
  --output "$STUDY_ROOT/emotwics/human_joint_vs_none"
```

For ESConv use `--dataset esconv --condition category` and its generation path. Build separate studies for other prespecified comparisons. Use independent proficient Dutch/English raters, distribute only sheets and instructions, retain private keys, and put completed sheets in `ratings/` before:

```bash
python evaluate_responses.py score --study "$STUDY_ROOT/emotwics/human_joint_vs_none"
```

Scoring produces paired human summaries. This standalone tool does not automatically compute human–judge correlation or inter-rater agreement; those are additional analyses if the human validation is included in the final report. Do not claim agreement from unfilled sheets or automated ratings.

## Resume individual steps

Use exactly the same settings/root to resume; never run two writers on the same dataset/split.

```bash
SPLIT=validation bash scripts/stage2_study.sh generate emotwics
SPLIT=validation bash scripts/stage2_study.sh judge emotwics
SPLIT=validation bash scripts/stage2_study.sh analyze emotwics
bash scripts/stage2_study.sh freeze emotwics

SPLIT=test bash scripts/stage2_study.sh judge emotwics
SPLIT=test bash scripts/stage2_study.sh analyze emotwics
```

For a standalone generation resume supply `N=100` (validation) or the original test count, e.g. `N=200 SPLIT=test ... generate emotwics`. Invalid judge results are retained and retried; absent ratings are not invented. Changed settings require a new root. `prepare` can read/analyze the saved Stage 1 data without a GPU; generation/recognition require licensed local Gemma and the exact SAE, and judging needs the configured judge model. Download/authentication failures must be resolved in your environment before continuing.

## General capability preservation benchmarks

The automated runner now also evaluates ARC-Easy, HellaSwag and WikiText-2 after test recognition. For already completed studies, run only this addition:

```bash
GPU=1 bash scripts/run_stage2_experiments.sh capability
```

See [evaluation/CAPABILITY.md](evaluation/CAPABILITY.md) for dependency installation, full/subset runs, frozen-profile coverage, accuracy/PPL definitions, output paths, and limits of preservation claims. These are separate model evaluations, not scores calculated from existing supportive responses. Set `RUN_CAPABILITY=0` to omit this phase.
