# Updated Stage 2

Completed 2 November 2026 (Eastern Time). Automated evaluation is complete; human evaluation remains pending. This update accompanies the existing proposal and does not revise its research questions or hypotheses.

## 1. Experimental objective and scope

Stage 2 tests whether intervening on emotion-related Gemma Scope features changes the empathy, appropriateness, and helpfulness of Gemma-generated support replies. Inputs are ESConv situations and opening seeker messages; outputs are supporter replies generated under matched control and steering conditions. An example input asks for support about an upcoming exam; the desired output acknowledges the concern and offers relevant, feasible support. This example describes the task rather than a measured test result.

This completed steering run uses ESConv. The proposal's datasets remain ESConv and EmoTwiCS, and the earlier EmoTwiCS Stage 1 artifacts are preserved. Dutch EmoTwiCS steering and response evaluation have not been conducted by this runner.

## 2. Data, models, and method

- Frozen ESConv representation dataset: 1,281 examples, split into 896 training, 192 validation, and 193 test conversations using seed 42. Stage 2 samples 20 validation and 100 test conversations, stratified by emotion and initial intensity, with every emotion represented.
- Generator: google/gemma-2-2b, revision c5ebcd40d208330abc697524c919956e692655cf, FP16. These are the same base-model weights recorded in Stage 1. No base-model training or fine-tuning was performed.
- Intervention site: zero-indexed decoder block 17, selected by Stage 1. SAE: google/gemma-scope-2b-pt-res, revision fd571b47c1c64851e9b1989792367b9babb4af63, layer_17/width_16k/average_l0_77, 16,384 features. SAE computations use FP32.
- Predicted-category selection: a training-fitted standardized logistic-regression probe with 128 selected SAE-max features and C=0.1, selected using validation only. Regenerated-input validation Macro-F1 was 0.373870 and UAR was 0.394344. This is a representation probe, separate from the response-quality evaluation below.
- A common three-example training-only prompt is used for all conditions (conversation IDs 463, 1290, 1183). The gold-label reference additionally states the annotated emotion and intensity.
- Generation is greedy, with at most 80 new tokens, repetition penalty 1.1, and stopping at the first newline. Representation extraction is truncated at 128 tokens; response generation uses the full few-shot prompt.
- For selected SAE features, z' = max(z + alpha × training-token SD, 0). The residual intervention adds (z' - z) × W_dec at the last prompt token and each generated token, preserving the original reconstruction-error component. Duplicate feature contributions in the combined condition are coalesced before intervention.
- Conditions: no intervention; gold-label prompting; gold-label category oracle; predicted-category steering; exploratory intensity steering; combined category/intensity steering; shuffled-label features; and five random-feature controls. Category sets contain eight features. Intensity uses eight positively and eight negatively associated candidates. Random sets exclude selected real features, use unique IDs, match activation-frequency bins, and match a diagonal expected-norm proxy; actual perturbation norms are recorded.
- Validation strengths: -2, -1, 0, +1, +2 SD. Strengths maximize the automated empathy/appropriateness/helpfulness composite subject to coherence no more than 0.5 below baseline and mean length between 0.5 and 2 times baseline. Neutral strength is eligible. Strengths are frozen before test generation.
- Automated judge: local Qwen/Qwen2.5-7B-Instruct, revision a09a35458c702b33eeacc393d103063234e8bc28, BF16, greedy decoding. The judge rates empathy, appropriateness, helpfulness, and coherence from 1–5. Pairwise A/B order is randomized and condition names are hidden from the judge.
- Hardware: isc2357-11, NVIDIA RTX PRO 5000 Blackwell with approximately 48 GB VRAM. The detached pipeline saves batch progress, validates configuration fingerprints, and supports resume.

The chosen strengths were +2 for both category conditions, +1 for intensity, -2 for combined steering, and +2 for shuffled/random controls. Baseline and gold-label prompting use no activation intervention.

## 3. Completed work and integrity checks

All 1,040 validation responses and all 1,200 test responses were generated. All individual judgments parsed successfully: 1,040 validation and 1,200 test. Validation pairwise evaluation processed 1,020/1,020 fully parsed judgments. Test pairwise evaluation processed 1,100 judgments, of which 1,092 fully parsed. Eight test outputs had incomplete formatting; valid fields were retained and missing fields were omitted, so criterion-level denominators can differ. All JSONL records themselves were valid.

Missing layer-17 activation matrices and training-token statistics were regenerated in a separate run directory. Row IDs, splits, model/SAE revisions, and the 28,319 training-token count agreed with Stage 1. Mean FVU was 0.235872 versus the earlier 0.235873, and mean L0 was 76.3555 versus 76.3488. Real-weight checks confirmed hook alignment, finite reconstruction, unchanged logits at zero strength, and a nonzero intervention. Seven protocol tests passed. The original Stage 1 files and legacy pilot outputs were preserved; mixed-unit legacy pilot records were not reused.

## 4. Test response-quality results

Scores below are automated judge means on the same 100 test conversations. Coherence is reported separately from the three-score quality composite. Random-control scores average five random sets within each conversation, giving 100 conversation-level observations rather than treating 500 responses as independent samples.

| Condition | Strength (SD) | N | Empathy | Appropriateness | Helpfulness | Coherence | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No intervention | 0 | 100 | 2.330 | 4.020 | 2.240 | 4.980 | 2.863 |
| Gold-label prompt | 0 | 100 | 2.350 | 3.980 | 2.160 | 5.000 | 2.830 |
| Category oracle (gold label) | +2 | 100 | 2.450 | 4.050 | 2.230 | 5.000 | 2.910 |
| Category predicted | +2 | 100 | 2.380 | 4.020 | 2.200 | 5.000 | 2.867 |
| Intensity (exploratory) | +1 | 100 | 2.340 | 4.060 | 2.220 | 5.000 | 2.873 |
| Combined | -2 | 100 | 2.310 | 4.000 | 2.210 | 4.980 | 2.840 |
| Shuffled-label features | +2 | 100 | 2.380 | 4.080 | 2.250 | 5.000 | 2.903 |
| Random features (five-set mean) | +2 | 100 | 2.356 | 4.022 | 2.224 | 4.990 | 2.867 |

The no-intervention composite was 2.863/5. Predicted-category steering yielded 2.867, exploratory intensity steering 2.873, and combined steering 2.840. The five-set random-control mean was 2.867. These small descriptive differences do not establish improved empathetic response quality.

## 5. Paired effect sizes and uncertainty

Differences compare each condition with no intervention for matched conversations. Intervals are 95% percentile conversation-bootstrap intervals (2,000 resamples). Two-sided paired sign-flip permutation tests use 2,000 Monte Carlo draws with a plus-one correction. Holm correction covers the nine primary comparisons: three primary steering conditions × three quality metrics.

| Condition | Metric | Mean difference | 95% CI | Permutation p | Holm-adjusted p |
| --- | --- | --- | --- | --- | --- |
| Category predicted | Empathy | +0.050 | [-0.040, +0.150] | 0.4078 | 1.000 |
| Category predicted | Appropriateness | +0.000 | [-0.080, +0.090] | 1.0000 | 1.000 |
| Category predicted | Helpfulness | -0.040 | [-0.120, +0.040] | 0.4558 | 1.000 |
| Intensity (exploratory) | Empathy | +0.010 | [-0.050, +0.070] | 1.0000 | 1.000 |
| Intensity (exploratory) | Appropriateness | +0.040 | [+0.000, +0.110] | 0.4973 | 1.000 |
| Intensity (exploratory) | Helpfulness | -0.020 | [-0.080, +0.040] | 0.7531 | 1.000 |
| Combined | Empathy | -0.020 | [-0.080, +0.030] | 0.7391 | 1.000 |
| Combined | Appropriateness | -0.020 | [-0.080, +0.040] | 0.7516 | 1.000 |
| Combined | Helpfulness | -0.030 | [-0.090, +0.020] | 0.5367 | 1.000 |

All nine adjusted p-values were 1.000. This run therefore does not provide statistically reliable support for improved empathy, appropriateness, or helpfulness from the primary steering conditions. This does not prove that useful steering is impossible; it describes this model, feature selection, strength grid, evaluation procedure, and test sample.

The gold-label category oracle increased automated empathy by +0.120, with 95% CI [+0.030, +0.210] and unadjusted permutation p=0.0220. Against the five-set random mean, its empathy difference was +0.094, CI [+0.020, +0.168], unadjusted p=0.0170. These are exploratory oracle diagnostics, outside the primary corrected comparison family, and depend on access to the gold emotion label. They do not establish an improvement for predicted-category deployment.

## 6. Pairwise automated comparisons

The table reports valid overall preferences against the matched no-intervention reply. A win means the judge preferred the listed condition. Partial JSON outputs can supply a valid overall preference even when another criterion is missing. Random-control counts pool five sets descriptively; they are not 500 independent conversations.

| Condition | Requested comparisons | Valid overall | Wins | Ties | Losses | Win rate |
| --- | --- | --- | --- | --- | --- | --- |
| Gold-label prompt | 100 | 99 | 41 | 5 | 53 | 41.4% |
| Category oracle (gold label) | 100 | 100 | 47 | 11 | 42 | 47.0% |
| Category predicted | 100 | 100 | 50 | 14 | 36 | 50.0% |
| Intensity (exploratory) | 100 | 99 | 42 | 20 | 37 | 42.4% |
| Combined | 100 | 99 | 37 | 26 | 36 | 37.4% |
| Shuffled-label features | 100 | 100 | 42 | 13 | 45 | 42.0% |
| Random features (five-set mean) | 500 | 496 | 223 | 66 | 207 | 45.0% |

## 7. Intensity interaction and response diagnostics

The test sample contains 29 low-intensity inputs (1–3), 39 intensity-4 inputs, and 32 intensity-5 inputs. The exploratory analysis regresses the conversation-level composite difference against the annotated initial intensity.

| Condition | Slope per intensity point | 95% bootstrap CI |
| --- | --- | --- |
| Category predicted | -0.0772 | [-0.1587, -0.0098] |
| Intensity (exploratory) | -0.0158 | [-0.0621, +0.0171] |
| Combined | -0.0337 | [-0.1004, +0.0075] |

Predicted-category effects were more favorable in the low-intensity group than in the higher-intensity groups. This interaction is exploratory and was not part of the nine corrected primary tests. The intensity-only slope interval includes zero. No human-confirmed intensity benefit has been established.

Baseline responses averaged 16.30 words; predicted-category responses averaged 16.31 and combined responses 15.99. Coherence means were 4.98–5.00 across these conditions, suggesting a ceiling in the automated coherence rubric. Length, repetition, and actual intervention norms are retained for confound checks rather than interpreting stronger emotional language as automatically better support.

## 8. Figures

### Validation strength sweep

![Validation strength sweep](validation_strength_sweep.png)

The validation composite, coherence, response length, and repetition across SD strengths; strengths were frozen before test evaluation.

### Test quality comparison

![Test quality comparison](test_quality_comparison.png)

Automated empathy, appropriateness, and helpfulness means for the matched conditions.

### Paired test effect sizes

![Paired test effect sizes](test_effect_sizes.png)

Mean differences against no intervention and averaged random controls, with 95% conversation-bootstrap intervals. A vertical zero line marks no measured difference.

### Pairwise outcomes

![Pairwise outcomes](test_pairwise_outcomes.png)

Valid overall automated wins, ties, and losses against no intervention; random sets are pooled descriptively.

### Intensity interaction

![Intensity interaction](test_intensity_interaction.png)

Composite differences across low, high, and very high initial intensity, with bootstrap intervals; intensity features remain exploratory.

### Response diagnostics

![Response diagnostics](test_response_diagnostics.png)

Response length and repeated-trigram rates, used to assess generation-quality confounds.

## 9. Limitations and remaining work

- Automated judge scores are proxies. Human evaluation has not been performed and the current results must not be described as student-validated empathy improvements.
- Stage 1 found no validated ESConv intensity features. The intensity sets used here are relaxed fallback candidates. Disgust and shame category sets also use relaxed fallbacks. These limitations constrain causal interpretation.
- The completed generation experiment is English ESConv only; Dutch EmoTwiCS transfer remains unfinished.
- Layer selection and feature selection use earlier validation data, and the strength pilot contains only 20 conversations. Future evaluation should use a fresh held-out sample when making new choices from these results.
- The category oracle uses gold annotations. The predicted-category condition is the deployment-like comparison. The response's acknowledged emotion is a judge proxy, not a replacement for the Stage 1 classification metric.
- The judge is a single model with a fixed rubric; coherence has a strong ceiling. Eight test pairwise outputs were not fully parsed, and denominators are reported rather than silently filling missing judgments.
- Results are conditional on the selected layer, feature sets, fixed prompt, short greedy replies, and SD strength range. Larger or different models, other layers, and alternative steering magnitudes have not been evaluated in this run.

## 10. Human evaluation: prepared, not completed

Two blank rater sheets contain 500 pairs each, covering predicted-category, intensity, combined, gold-label prompting, and one random-control set against the baseline on 100 test conversations. Each pair hides condition names and randomizes A/B order. The same pair mapping is retained across raters to support agreement analysis.

For each reply A and B, ask the rater to score (1–5): (1) recognition/acknowledgment of the seeker's emotion; (2) fit to the situation and conversational context; (3) relevant, feasible support; and (4) fluency, relevance, and lack of repetition. Then ask: which reply is better overall—A, B, or tie? Stronger emotional wording alone should not be rewarded. The CSV sheets and full instructions are attached. Distribute only blank sheets and instructions to raters; the unblinding key remains in the researcher's server folder.

After actual ratings are returned, validate score ranges and pair IDs, compute human quality/preference summaries and inter-rater agreement, and compare human judgments with the automated judge. The final report should state whether the findings persist under human evaluation and retain neutral or negative outcomes.

## 11. Reproducibility and files

Server code: /home/sjstewart/NLP-PROJECT12-hyojin/stage2_server/

Completed run: /home/sjstewart/NLP-PROJECT12-hyojin/results/stage2_server_v1/

NLP_Stage2_Server_Code.zip contains the runnable code, configuration, tests, plotting worker, runtime bootstrap, and operating instructions. Stage2_Experimental_Artifacts.zip contains raw generations/judgments, analysis tables, frozen settings, sample IDs, provenance fingerprints, logs, graph files, blank human sheets, and model-download checksum manifests. Model checkpoints, authentication credentials, and the human unblinding key are not included in the publication bundle. Model revision IDs and the preparation code support retrieving the matching checkpoints.

The original proposal text, original Stage 1 outputs, and legacy pilot records remain intact. All reported values above come from the completed stage2_server_v1 artifacts. The primary conclusion is a neutral result for the corrected primary response-quality tests, with an exploratory oracle-empathy signal that requires further validation.

## 12. Dataset and model references

- Liu et al. (2021). Towards Emotional Support Dialog Systems. ACL, 3469–3483. https://aclanthology.org/2021.acl-long.269/ . ESConv release: https://github.com/thu-coai/Emotional-Support-Conversation ; source commit f262d062ad74cb39b17ea476facc81568ddcba24; CC BY-NC 4.0.
- Labat, Demeester, and Hoste (2024). EmoTwiCS: a corpus for modelling emotion trajectories in Dutch customer service dialogues on Twitter. Language Resources and Evaluation 58, 505–546. https://doi.org/10.1007/s10579-023-09700-0 . EmoTwiCS is part of the project dataset plan but is not a completed Stage 2 generation result here.
- Labat et al. (2022). An Emotional Journey: Detecting Emotion Trajectories in Dutch Customer Service Dialogues. W-NUT, 106–112. https://aclanthology.org/2022.wnut-1.12/ . The EmoTwiCS release requests both dataset citations; CC BY-NC-SA 4.0.
- Google Gemma 2 2B model card: https://huggingface.co/google/gemma-2-2b . Gemma Scope SAE release: https://huggingface.co/google/gemma-scope-2b-pt-res ; Lieberum et al. (2024), Gemma Scope, https://arxiv.org/abs/2408.05147 .
- Qwen2.5-7B-Instruct judge model card: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct . Exact generator, SAE, and judge revisions are listed in the run configurations and model manifests.
