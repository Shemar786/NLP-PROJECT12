# Corrected Stage 2: audit, reuse, and remaining commands

## What was found and what will be reused

The audit is saved as `results/stage2_corrected/completion_status.{csv,json}`. Existing `results/document_stage2`, `results/final_stage2`, Stage 1 outputs, and original model/SAE files remain in place.

| Existing experiment | Saved coverage | Treatment |
|---|---|---|
| ESConv original validation | 3,300 generations and pointwise scores; 3,200 valid pairs | Reuse compatible prompts, interventions, and ratings |
| EmoTwiCS original validation | 4,300 generations and pointwise scores; 4,200 valid pairs | Reuse compatible first-turn tasks and effective interventions |
| ESConv original test | 1,737 generations/scores, 1,544 pairs, 1,351 recognition records | Preserve; reuse exact matches in corrected study |
| EmoTwiCS original test | 2,200 generations/scores, 3,600 pairs, 1,800 recognition records | Preserve; reuse exact matches in corrected study |
| ESConv capability | All seven original profiles completed | Reuse benchmark predictions, not repeat inference |
| EmoTwiCS capability at audit | Vanilla/category/intensity complete; joint HellaSwag 7,725/10,042; later profiles absent | Reuse compatible item/window records; infer only missing records required by the new protocol |

The audit reflects files at inspection, not a live process monitor. Refresh it with the audit command below.

### Verified incompatibilities

1. Existing `oracle_category` and `oracle_joint` are **prompting**, not oracle SAE steering. They cannot be relabeled as oracle steering. The corrected conditions are `category_oracle`, `intensity_oracle`, and `joint_oracle`, with no gold labels inserted into the prompt.
2. Original intensity/joint steering uses a fixed direction, not predicted-arousal routing. The corrected predicted versions use a training-fitted, validation-selected arousal probe; oracle versions use annotated arousal. Their nonzero interventions are different experiments. Zero-effect and exact effective-vector matches can still be reused.
3. ESConv's original situation plus **all opening seeker turns** is already the complete available history before the first supporter reply. Its prompt is preserved exactly, allowing reuse of all baseline tasks, category treatments and compatible controls. The new reference is the immediately following contiguous supporter response.
4. EmoTwiCS originally supplied only the current customer turn. For first turns, prompts are unchanged: **85/100 validation and 165/200 test tasks** can reuse the existing baseline and compatible treatments. Later-turn items must add preceding history before the immediate next operator response; these changed prompts need new inference. No target or subsequent turn enters a generation prompt.
5. Five original random seeds are retained as historical results; the corrected main study uses **only random_0**, chosen in advance, not selected by benchmark/test performance.

Existing results are not invalidated wholesale. The corrected protocol writes to `results/stage2_corrected`. Exact prompt, model revision/dtype/SAE, effective feature coefficients, decoding length, split and task ID are checked before importing text. Oracle prompts cannot match ordinary-prompt steering. An alpha-zero condition shares an identical-prompt baseline response, including across conditions, without inference. Original reference-free quality tables are preserved as `reused_legacy_quality.json`, labeled with their old protocol.

## Implemented conditions and formulations

| Condition | ESConv | EmoTwiCS |
|---|---|---|
| none | yes | yes |
| random_0 | yes | yes |
| category / category_oracle | yes | yes |
| intensity / intensity_oracle | unavailable | yes |
| joint / joint_oracle | unavailable | yes |

Strict sets come directly from the previously prepared layer-17/max-pooling sets; Stage 1 is not recomputed. Predicted categories reuse already saved category-probe predictions. Multilabel categories use the deduplicated union of all predicted or gold category feature sets.

For EmoTwiCS, a Ridge arousal probe is fit on training activations using training-ranked, category-adjusted features. Ridge penalty is selected by validation MAE; predictions are clipped to [1,5] and cached. It never sees held-out gold arousal during inference. For predicted/oracle intensity `q`, let `u = clip((q−3)/2, −1, 1)`. A signed intensity feature receives coefficient `alpha × u × sign(within-category correlation)`. Category coefficients are `alpha`. Joint contributions on shared features are summed. This is **centered arousal steering**, not a claim that larger alpha is always better. Neutral arousal 3 yields no intensity shift. Negative alpha reverses amplification/suppression.

Random_0 matches predicted category (ESConv) or predicted joint (EmoTwiCS) feature count/frequency bins and coefficient-weighted diagonal perturbation magnitude, using the same deterministic seed construction as the original study. Realized perturbations are only approximately matched. Gold annotations do not route the random control.

Each non-random treatment, including oracle steering, is selected over the validation alpha grid using the equal-weight mean of empathy, appropriateness, helpfulness and overall quality. Ties favor smaller absolute alpha. Random_0 inherits the selected predicted-joint alpha on EmoTwiCS or predicted-category alpha on ESConv, keeping its magnitude comparable to the primary intervention. Test uses only frozen settings; no benchmark is used to tune alpha. ESConv intensity/oracle intensity/joint are not silently substituted with relaxed features.

## Environment setup

```bash
cd /data/hyojin/NLP-PROJECT12
source /data/hyojin/anaconda3/etc/profile.d/conda.sh
conda activate nlp12
python -m pip install -r requirements-stage2-evaluation.txt
```

New dependencies are `bert-score` and `rouge-score`; `datasets`/`huggingface-hub` are already used by capability evaluation. Metric models may download on first use. GPU models use the existing Gemma/SAE provenance and local cache.

## Recommended one-command continuation

```bash
GPU=4 ENV_NAME=nlp12 bash scripts/run_stage2_experiments.sh
```

**The main runner now defaults to `remaining`**, delegating to the corrected reuse-first sequence:

audit → prepare/cached routing → validation generation of missing interventions → missing blinded judgments → freeze → test generation of missing interventions → missing judgments → reference metrics on saved responses → aggregate → capability reuse/missing inference → refresh audit.

It does not automatically execute while editing or auditing. The old protocol is still available explicitly as `bash scripts/run_stage2_experiments.sh all`; old capability-only continuation remains `... capability`. Do not mistake the old prompting results for the new true-oracle steering conditions.

Preview without activating conda or starting jobs:

```bash
bash scripts/run_stage2_experiments.sh --dry-run
```

Keep these variables consistent across resume commands:

```bash
export LEGACY_ROOT=results/document_stage2
export CORRECTED_ROOT=results/stage2_corrected
export GPU=4
export BATCH_SIZE=8
export JUDGE_BATCH_SIZE=8
export METRIC_BATCH_SIZE=16
export CAPABILITY_BATCH_SIZE=4
export BOOTSTRAP=1000
```

`STUDY_ROOT` belongs to the older runner; `CORRECTED_ROOT` keeps the new study separate even if an old STUDY_ROOT variable is still exported. Changed sample limits/alpha grids require a new corrected root. Original outputs are never erased.

## Independent commands: only remaining ESConv work

Preparation has already run locally; repeating it reuses cached predictions.

```bash
bash scripts/run_stage2_remaining.sh prepare esconv
SPLIT=validation bash scripts/run_stage2_remaining.sh generate esconv
SPLIT=validation bash scripts/run_stage2_remaining.sh judge esconv
bash scripts/run_stage2_remaining.sh freeze esconv
SPLIT=test bash scripts/run_stage2_remaining.sh generate esconv
SPLIT=test bash scripts/run_stage2_remaining.sh judge esconv
SPLIT=test bash scripts/run_stage2_remaining.sh metrics esconv
SPLIT=test bash scripts/run_stage2_remaining.sh aggregate esconv
```

Existing compatible ESConv baseline/category/random responses are reused by the generation stage; the missing gold-category steering cases are the main new generation work. Already completed pointwise scores and pairwise outcomes are imported when the input, response text(s), and judge rubric match; original source keys and A/B orientation are retained. Invalid judge attempts are separately retained; only incomplete/invalid keys are retried.

## Independent commands: only remaining EmoTwiCS work

```bash
bash scripts/run_stage2_remaining.sh prepare emotwics
SPLIT=validation bash scripts/run_stage2_remaining.sh generate emotwics
SPLIT=validation bash scripts/run_stage2_remaining.sh judge emotwics
bash scripts/run_stage2_remaining.sh freeze emotwics
SPLIT=test bash scripts/run_stage2_remaining.sh generate emotwics
SPLIT=test bash scripts/run_stage2_remaining.sh judge emotwics
SPLIT=test bash scripts/run_stage2_remaining.sh metrics emotwics
SPLIT=test bash scripts/run_stage2_remaining.sh aggregate emotwics
```

Later-turn histories, true oracle steering, and genuinely different predicted-arousal interventions require new generations. First-turn, matching-intervention and zero-effect responses are reused. The arousal probe was prepared on CPU using existing activations, not fresh Gemma extraction.

## Remaining capability benchmarks

After the corrected test generations/freeze exist:

```bash
bash scripts/run_stage2_remaining.sh capability both
```

This imports compatible records from both old capability directories before considering inference. Vanilla can be reused across corpora; a nonzero profile can only reuse records from the same corpus because training activation SD units differ. Profiles must match effective feature coefficients, model/SAE, pinned benchmark revisions/fingerprints, prompts, normalization, windows and sample limits. Oracle conditions are excluded by both prefix and suffix checks.

ARC-Easy reports accuracy; HellaSwag reports normalized accuracy; WikiText uses **`Salesforce/wikitext`, `wikitext-2-raw-v1`, test only**. No WikiText-103 path exists. One random condition and non-oracle category/intensity/joint are evaluated where applicable. Default is one fixed sampled intervention profile per condition; more profiles are configurable, and profiles are not independent test examples. This remains a fixed-intervention diagnostic, not emotion routing on generic benchmarks. Any broad capability-preservation claim must state this coverage limit.

To finish just the existing incomplete **legacy** capability evaluation with the faster scorer (not necessary for corrected main conditions):

```bash
GPU=4 BOOTSTRAP=2000 CAPABILITY_BATCH_SIZE=4 bash scripts/run_stage2_experiments.sh capability
```

The already completed ESConv summary returns without model loading. Existing EmoTwiCS item/window outputs are retained; only missing records are scored.

## Efficiency and correctness

- New response generation and judging use configurable batches, inference mode, and the saved mixed-precision model dtype (judge bfloat16).
- Capability MC answer choices and WikiText windows use one teacher-forced forward per batch. A position mask applies the intervention to the last prefix token and every continuation input token, excluding earlier prompt tokens and padding. The original single-position generation hook is unchanged when no mask is set.
- A tiny random CPU Gemma model smoke test checks full batched versus cached sequential per-token likelihoods with amplification, suppression, multiple prefix lengths and padding; differences were below `1e-5`. At runtime, a short check on the loaded model must pass the configured per-token tolerance (default 0.03 nats in mixed precision) before missing results are added. This tolerance is a numerical check, not a guarantee that close answer ties cannot change. Execution method and observed discrepancy are saved. Sequential fallback remains `--scoring sequential` on `stage2_capability.py` or `CAPABILITY_SCORING=sequential` for the legacy wrapper.
- PPL windows, overlap, scored target positions and token-weighted denominator are unchanged. Overlap is context only; each target is counted once. Existing sequential losses remain valid cached results, not rerun for batching.
- New outputs use append-only keyed journals, avoiding repeated rewriting of ever-growing JSONL files. A truncated final append is backed up and removed; interior corruption or duplicate keys causes a failure. Do not run simultaneous writers on a directory.
- Capability tokenized items are cached once across profiles, completed summaries are reused before model loading, and progress bars show profile/task/window progress with elapsed time. All bootstrap calculations operate on cached predictions/losses, never model forwards.

## Reference-based metrics and their limits

`metrics` reads existing generation text; it never regenerates responses. BERTScore F1 uses a pinned multilingual BERT snapshot (`bert-base-multilingual-cased`, layer 9, no IDF/baseline rescaling). A single scorer instance is reused with configurable batches. ROUGE-L F1 uses Unicode word tokenization and no English stemming, suitable for consistent English/Dutch token handling. See [BERTScore implementation](https://github.com/Tiiiger/bert_score) and [ROUGE implementation](https://github.com/google-research/google-research/tree/master/rouge).

Strategy alignment is **classifier-based Macro-F1**, not a claim that generated strategies are human-annotated. A character TF-IDF + one-vs-rest logistic classifier learns only original training supporter/operator responses and their released strategy annotations. C is selected by validation strategy Macro-F1; classifier validation quality is saved. Test generation strategy predictions are compared with the immediate reference's gold strategy labels, supporting multilabel targets and a fixed training label set. This proxy can inherit classifier errors; do not conflate it with strategy correctness or empathy. No test response text trains the classifier.

Single-reference overlap is incomplete evidence for open-ended emotional support. A good alternative reply can differ from the reference or appropriately choose another strategy. Interpret these metrics alongside blinded quality and human assessment.

## Outputs and aggregation

```bash
SPLIT=test bash scripts/run_stage2_remaining.sh aggregate both
bash scripts/run_stage2_remaining.sh audit
```

Under `results/stage2_corrected/{dataset}/`:

- `preparation.json`, `tasks.json`, `excluded_tasks.json`: locked conditions, source hashes, histories, references and explicit exclusions.
- `predictions.json`: reused category predictions and new cached arousal predictions; EmoTwiCS `intensity_probe_config.json` records training IDs/validation selection.
- `{validation,test}/generations.jsonl`: immutable completed responses, steering indices/coefficients, gold/predicted annotations and reuse/new origin.
- `{validation,test}/judgments.jsonl`, `preferences.jsonl`, `invalid_judge_attempts.jsonl`: blinded four-score ratings, pairs vs vanilla, retained invalid raw attempts.
- `frozen.json`: validation-only per-condition alpha choices, immutable validation fingerprints.
- `test/reference_metrics.jsonl`: BERTScore F1, ROUGE-L, predicted and reference strategies, model/config provenance.
- `test/response_evaluation.csv`, `evaluation_summary.json`: quality and reference metrics with paired conversation-bootstrap CIs.
- `test/pairwise_evaluation.csv`: per-criterion win/tie/loss and half-tie preference intervals.
- EmoTwiCS `test/intensity_beyond_category.{json,csv}`: intensity/joint vs category, predicted and oracle separately, by arousal band.
- `test/failure_cases.json`: paired vanilla/treatment examples and score changes for manual review.
- `capability/summary.{json,csv}`: benchmark accuracy/PPL and paired changes, with reused/new per-item provenance.

Arousal bands are reported for EmoTwiCS only. One sampled task per conversation is preserved from the old splits, so bootstrap units are conversations. Confidence intervals are descriptive and unadjusted for multiple metrics. A partial table is labeled Partial; it is not fabricated as zero. Existing recognition analyses remain available and are not recomputed by this corrected response-evaluation protocol.

## Lightweight debug commands

CPU audit and tests (no model download/GPU run):

```bash
bash scripts/run_stage2_remaining.sh audit
python -m unittest discover -s tests -p test_stage2_remaining.py
```

Optional small actual model smoke run (explicitly requested by executing this command):

```bash
GPU=4 CORRECTED_ROOT=results/stage2_corrected_smoke TASK_LIMIT=2 ALPHAS='0 1' \
  CAPABILITY_LIMIT=2 WIKI_TOKENS=128 \
  bash scripts/run_stage2_remaining.sh all both
```

A smoke run has a separate root and no scientific evidential value. No full generation, judging, metric-model download, or capability run was launched during implementation.

## Recovering missing test files after a judge failure

`run.sh` now invokes only the ordered reuse-first pipeline and stops on its first failure. A missing `emotwics/frozen.json` or test generation file is a prerequisite failure, not a reason to create empty results or restart generation. The observed root failure was 14 malformed validation preferences (e.g. `"A|B"`). Retry decoding now restricts outputs to a finite JSON grammar with exactly A/B/TIE or integer 1–5 values. Ambiguous saved text is never interpreted as a preference; valid existing records are untouched and invalid attempts remain saved. Retry grammar provenance is in `judge_repair_config.json`.

Resume with `GPU=4 ENV_NAME=nlp12 bash run.sh` from the project root. ESConv completed stages are reused, EmoTwiCS retries missing preferences before freezing and testing. Metrics/aggregation/capability now reject absent prerequisites before loading models or creating misleading empty summaries. The previously emitted empty EmoTwiCS summary was retained as an `.incomplete.*.bak` file.
