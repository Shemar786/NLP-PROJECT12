# General capability preservation

These are separate benchmark evaluations of the steered model, **not metrics computed on supportive response text**. They assess the ability to answer other tasks while an emotion intervention is active.

| Benchmark | Split | Metric | Better |
|---|---|---|---|
| ARC-Easy (`allenai/ai2_arc`, `ARC-Easy`) | test | Zero-shot accuracy, character-length-normalized accuracy | higher |
| HellaSwag (`Rowan/hellaswag`) | validation (public labels) | Zero-shot accuracy, character-length-normalized accuracy | higher |
| WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`) | test | Token perplexity, mean negative log likelihood | lower |

References: [ARC dataset](https://huggingface.co/datasets/allenai/ai2_arc), [HellaSwag dataset](https://huggingface.co/datasets/Rowan/hellaswag), [harness ARC task](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/arc/arc_easy.yaml), [harness HellaSwag preprocessing](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/utils.py), and [perplexity methodology](https://huggingface.co/docs/transformers/perplexity).

## Run

Install the benchmark dependencies once in the existing environment if needed:

```bash
cd /data/hyojin/NLP-PROJECT12
source /data/hyojin/anaconda3/etc/profile.d/conda.sh
conda activate nlp12
python -m pip install -r requirements-capability.txt
```

After the frozen test generations exist, run only the added benchmarks:

```bash
GPU=1 bash scripts/run_stage2_experiments.sh capability
```

Or evaluate one study dataset:

```bash
GPU=1 bash scripts/stage2_capability.sh esconv
GPU=1 bash scripts/stage2_capability.sh emotwics
```

The full `run_stage2_experiments.sh` now includes capability evaluation after recognition. Use `RUN_CAPABILITY=0` to omit it. This also applies to the optional feature-count ablations. Smoke mode uses two MC examples and 128 WikiText tokens; it is only an execution check.

A smaller diagnostic on an existing full study must use a separate capability output name:

```bash
GPU=1 CAPABILITY_OUTPUT=capability_quick CAPABILITY_LIMIT=100 WIKI_TOKENS=4096 \
  bash scripts/run_stage2_experiments.sh capability
```

Defaults use full MC splits and the full WikiText token stream. These evaluations can be expensive, particularly incremental WikiText scoring. `CAPABILITY_PROFILES=3` tests up to three distinct profiles per condition; `0` tests every unique frozen profile and can multiply runtime dramatically. Changing settings after starting requires a new `CAPABILITY_OUTPUT` directory. Identical settings resume without recomputing saved items.

## Exact intervention protocol and limits

- Emotion-conditioned routing is undefined on generic science questions, narrative continuations, and Wikipedia. This evaluator therefore performs **fixed-intervention replay**. It samples unique `(features, coefficients)` profiles from frozen test generation records, without consulting benchmark scores, and holds each profile fixed over a benchmark. Default: one profile per non-oracle condition, plus vanilla. Both category/intensity/joint and random controls are included when present. Oracle emotional-support prompts are excluded because they are not SAE interventions on generic tasks.
- The report records source item IDs, full feature indices/coefficients, frozen alpha, total available unique profiles and no-effect profiles. A no-effect profile is retained rather than selectively discarded. One sampled category profile does not establish preservation for all emotion targets, the full learned router, or all strengths. Use multiple/all profiles for wider coverage and report profile results separately.
- Model revision, dtype, SAE checkpoint, layer, training-SD units and coefficients match frozen generation. Benchmark repository revisions, dataset fingerprints, prompt/scoring settings, generation hashes and sample limits are locked. Capability scores never tune alpha; alpha remains validation-selected on response quality.
- MC prompts are zero-shot: ARC uses `Question: ...\nAnswer:` followed by answer text; HellaSwag uses activity label and cleaned context followed by an ending. Each continuation's summed conditional token log likelihood determines `correct`; dividing by the answer's character count determines `correct_norm`. Answers are tokenized with a leading space separately from the prompt. This boundary convention and the custom hooked model mean scores are not claimed to reproduce a particular harness version exactly. All conditions use identical prompts/tokenization.
- Candidate continuations are teacher-forced token by token with KV cache, keeping the existing last-prompt-token/every-continuation-token intervention active. A single full-sequence forward pass with the original hook would intervene only at the last position and would give an invalid preservation test.
- WikiText raw text is joined with two newlines and tokenized without added special tokens. Context windows have length 1024 and stride 512 by default (`CAPABILITY_CONTEXT`, `CAPABILITY_STRIDE`). Each window is processed incrementally, with steering active at every consumed position. Earlier overlapping tokens are context only; each target token after the first corpus token contributes once. Context resets at window boundaries. PPL is `exp(total NLL / scored tokens)`, not an unweighted average of window PPL values. The same windows/denominator are used for vanilla and steering. These details affect absolute PPL and must be reported.
- ARC/HellaSwag have paired item-bootstrap accuracy differences and intervals. WikiText reports PPL ratio and mean-NLL change versus vanilla; its log-PPL-ratio intervals resample target windows. Overlapping context and contiguous Wikipedia text make those intervals descriptive, not independent-document inference. These English benchmarks do not establish Dutch capability preservation.
- Report the actual accuracy/PPL changes and intervals. Absence of a significant decline is not evidence of equivalence. A preservation/equivalence claim needs a prespecified acceptable degradation margin and adequate power; none is silently assumed here.

## Outputs

Under `results/document_stage2/{esconv,emotwics}/capability/`:

- `config.json`: sources, versions, limits, sampling seed, intervention profiles and scoring details.
- `records.jsonl`: per-item predictions/log scores or per-window NLL/token counts, supporting resume and audit.
- `summary.json` / `summary.csv`: accuracy and paired changes; WikiText token-weighted PPL, PPL ratio and NLL change; results kept separate by profile.

Steering profile results reuse the same benchmark examples. They are not additional independent test samples and should not be pooled as such. Human response ratings and benchmark capability preservation measure different properties.
