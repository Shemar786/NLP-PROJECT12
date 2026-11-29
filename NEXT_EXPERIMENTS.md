# Final experiments: run guide

Run from `/data/hyojin/NLP-PROJECT12`. Shell wrappers activate the existing `nlp12` conda environment.
Set `GPU=0` (or your available physical GPU index) on each GPU command. The existing default is GPU 1.
The commands below intentionally use `results/final_stage2`, preserving the old pilot in `results/stage2`.
Stage 1 features/weights/splits are reused; no retraining or new SAE extraction is required.

## 1. Validation and freezing

```bash
cd /data/hyojin/NLP-PROJECT12
GPU=1 bash scripts/stage2_final.sh validation
```

This generates responses for 100 validation conversations, judges responses, independently scores
behavioral recognition, and freezes alpha. Conditions are `none`, `prompt_gt`,
`category_predicted`, `shuffled_label`, and five random-feature sets. The validation grid is
`-2 -1 0 1 2`, in training activation SD units. Alpha zero is a genuine no-effect candidate.
The primary intervention is declared in advance: **predicted-category steering**.
Select its alpha by validation recognition Macro-F1, requiring coherence within 0.5 of baseline
and response length within 0.5–2 times baseline. Ties favor smaller absolute alpha.
Controls inherit this alpha. If no candidate passes guards, analysis stops rather than silently
freezing a failed candidate. A frozen alpha of zero or a null test result is a valid finding.

Recognition scores the seven ESConv category names and five intensity values by summed conditional
token log likelihood; multi-token candidates use incremental cached decoding with steering on each
step. Classification and intensity use separate prompts, with one available training example per
label/value. Held-out gold labels are used for scoring only. The feature selector is the Stage 1
training-fitted, validation-selected category probe, fixed across recognition and generation.
Recognition never consumes a generated supportive response. Neither oracle features nor gold-label
prompts are included in the recognition comparison. Intensity is exploratory: ESConv has no strictly
validated intensity-feature sets, and this protocol steers category features only.

Read:
- `results/final_stage2/validation/recognition_summary.json`
- `results/final_stage2/validation/condition_summary.csv`
- `results/final_stage2/frozen_config.json`

Recognition is intentionally sequential and may take longer than response generation. It needs no
additional judge model. Generation uses Gemma 2-2B; judging uses the existing Qwen2.5-7B-Instruct
default. Full model runs were not executed while implementing these scripts.

## 2. Small human pilot and sample-size planning

```bash
bash scripts/stage2_final.sh pilot
```

Creates 20 validation conversations × three comparisons × three raters = 180 pair ratings.
Give each rater ONLY their `sheet_raterN.csv` and `INSTRUCTIONS.txt` from
`results/final_stage2/human_pilot/`. Keep `key.csv` and `study_config.json` private.
Have each rater annotate independently. Save completed sheets as
`human_pilot/ratings/rater1.csv`, `rater2.csv`, and `rater3.csv`.

```bash
bash scripts/stage2_final.sh pilot-score
```

`human_pilot/summary.json` contains agreement and an approximate required conversation count
based on the observed SD of the rater-averaged paired score difference. Default minimum meaningful
empathy difference is 0.3 on the 1–5 scale, power 0.8, and planning alpha 0.05/3 for three comparisons.
Set `MINIMUM_EFFECT` before pilot-score to use a different scientifically meaningful difference.
Normal-approximation planning is uncertain with only 20 conversations; inspect the pilot variance,
annotation quality and time, and budget conservatively. The calculation does not justify preference
power, equivalence claims, or population generalization over annotators.

Pilot results are for study design, not final evidence. Keep final test responses unseen until
settings and the human sample-size target are fixed. If prompts/rubrics/selection change, use a new
output root and revalidate. No universal publication-sufficient sample count exists.

## 3. Held-out test

```bash
GPU=1 bash scripts/stage2_final.sh test
```

Uses all 193 current ESConv test conversations (capped at split size if a larger N_TEST is supplied).
Runs generation → judging → recognition → response analysis → linked analysis.
Primary behavioral endpoint: category Macro-F1. Primary human endpoint: empathy.
Report UAR/accuracy and intensity MAE/CCC as supporting endpoints; appropriateness, helpfulness,
coherence and preference separately. Recognition summary includes paired Macro-F1 bootstrap CIs and a paired label-swap
randomization test for the primary category-steering-vs-baseline test comparison;
accuracy/error and quality effects use paired sign-randomization tests and bootstrap CIs.
The response analyzer applies Holm correction to its prespecified quality comparison family.
The link analysis reports exploratory associations without claiming causal mediation.

Inspect `test/recognition_summary.json`, `test/analysis.json`, `test/link_summary.json`,
and `test/linked_items.csv`. The last file supports failure inspection, including recognition gains
with empathy losses. Random-control seeds are averaged per conversation for primary-vs-random
accuracy/probability/empathy effects in `link_summary.json`; they are not independent test examples.
The five controls match category feature count/frequency bins and approximate perturbation size,
not exact realized norm. Compare recorded realized norms too.

## 4. Final human sheets

```bash
bash scripts/stage2_final.sh human
```

Default: 100 test conversations × three comparisons × three raters = **300 pairs, 900 pair ratings**.
Each rater receives 300 rows. Choose a larger sample before this step if the pilot requires it:

```bash
HUMAN_N=150 bash scripts/stage2_final.sh human
```

The maximum available is 193 conversations. If the required count exceeds that, report the detectable
effect/limited precision or obtain additional held-out data; adding raters does not add conversations.
Sampling uses emotion × intensity strata and no response scores. Allocation is proportional with
largest remainders; very rare strata may be absent. Do not use the resulting small cells for
confirmatory per-emotion or intensity-subgroup claims.

Comparisons: predicted-category steering vs baseline; vs random_0 (preselected, not chosen for its
performance); vs gold-emotion/intensity prompting (an oracle information reference, not a deployable
baseline). The five random controls remain in automated analysis. A/B positions are randomized per
pair; each rater gets an independently shuffled row order. The same A/B mapping is retained across
raters to support agreement calculations. The 1–5 ratings have anchors and an overall tie option.

Distribute only sheets and instructions from `results/final_stage2/human_eval/`. Put completed sheets
in `human_eval/ratings/` with one CSV per rater, then:

```bash
bash scripts/stage2_final.sh score
```

Outputs: `human_eval/summary.json`, private `unblinded.csv`, and `test/human_link_summary.json`
linking recognition changes to human-rated empathy changes on the sampled conversations. Scoring checks ranges, IDs, duplicates,
partial rows and expected coverage. It averages raters within conversation before confidence
intervals/tests, reports ordinal rating agreement and nominal preference agreement, and adjusts
empathy tests across the three comparisons with Holm. Judge–human correlations aggregate repeated
appearances per rater and then average raters per response. Organizer-only interim scoring is
possible with `python stage2_human_eval.py score --allow-partial` after activating `nlp12` and setting
`EMOTION_STAGE2_ROOT=results/final_stage2`; final evidence requires complete ratings.

## Resume and configuration safety

Repeat an interrupted command with identical settings to resume JSONL outputs. Do not launch two
writers against the same output root. Protocol checks refuse changed settings or unversioned output.
Generation provenance includes sample, alpha plan, steering unit, feature/statistic fingerprints,
model/SAE locations and revisions, seed, examples and decoding parameters. Test generation checks
that validation files have not changed after freezing and that its contract matches validation.
Judge settings and recognition settings are locked too. Human builds preserve existing studies.
Use a new `EMOTION_STAGE2_ROOT=results/final_stage2_v2` consistently on ALL commands if revising the
protocol. Do not repurpose `EMOTION_RESULTS`; that also redirects Stage 1 inputs.

For an exploratory intensity-steering study, use a separate output root and explicitly report the
relaxed ESConv features. A confirmatory intensity experiment on EmoTwiCS needs a dataset-specific
recognition/generation extension; the new final runner is deliberately ESConv-only and does not
claim to implement that study.

## Interpretation

Steering improving recognition and empathy supports both intervention effects. Their paired
association is evidence consistent with a relationship, not proof that recognition mediates empathy:
the same intervention may affect output style directly. Gold-label prompting is an oracle diagnostic.
Recognition-selective features can also have little generation effect; inspect actual outputs and
perturbations. Report null effects and deterioration alongside gains. Retain model-base status,
single-model/split limitations, pilot size, annotator recruitment/training/payment and evaluation cost
in the paper. The scripts cannot guarantee publication acceptance or statistically significant gains.

## Recovering a judge parsing failure

If validation recognition finished but analysis reports invalid judge ratings, run:

```bash
bash scripts/stage2_final.sh validation-repair
```

This reparses saved output on CPU and reruns validation analysis, without repeating generation or
recognition. The parser accepts the explicit `appropriatenity` → `appropriateness` field alias and
records `parse_repairs`; it never fills in absent numerical ratings. Identical response strings are
deterministic pairwise ties (including empty strings), recorded as
`evaluation_method: identical_responses`. Original raw text is retained and modified JSONL files
are backed up as `*.before_reparse.*.bak`. New identical pairs bypass the model judge.
If other malformed ratings remain, rerun the judge with the original protocol; failed keys are now
retried and replaced without duplicating successful records. No failed ratings are silently dropped.

For the same failure after held-out test recognition finishes, use:

```bash
bash scripts/stage2_final.sh test-repair
```

This reparses test judgments, runs test analysis, and rebuilds linked recognition/empathy results.
The shared schema normalizer also accepts the observed field aliases `appropriatenoteness` and
`appropriatenation` in pointwise and pairwise JSON, recording each repair. It refuses conflicting
fields and never supplies a missing rating. Original judge outputs are retained in backups.
