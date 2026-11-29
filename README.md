# Understanding and Steering Emotion Representations for Empathetic LLMs

Project by Jin Jon and Shemar Stewart.

The study retains the proposal's two questions: how emotion category and intensity are represented internally, and whether steering those representations improves empathy and response quality.

## Progress report

`NLP_Project_Progress_Report.tex` is a standalone LaTeX document with task definition, finalized dataset details, measured initial results, methodology, the final experimental plan, and references. It compiles with standard LaTeX packages. Both task datasets have been downloaded and audited. Licensed Gemma activation collection is the next experimental milestone; the report distinguishes completed lexical baselines from planned representation and steering experiments.

## Local experiments

The completed runs used an Apple M2 Pro MacBook with 16 GB memory and CPU execution. PyTorch reported MPS unavailable in that runtime. ESConv has five split seeds; EmoTwiCS preserves the release's temporal test split and a training-only validation holdout. Emotion-category targets and intensity/arousal targets remain specific to each corpus.

- `run_baselines.py`: ESConv audit, lexical baselines, ablations, bootstrap diagnostics.
- `run_emotwics.py`: Dutch turn-level multilabel cluster and arousal baselines.
- `run_gemma_pilot.py`: official Gemma/Gemma Scope residual and SAE collector, hook checks, reconstruction, truncation, memory, throughput.
- `run_representation_probes.py`: training-only feature screening and validation-selected residual/SAE probes with a matched lexical reference.
- `prepare_data.py`: pinned ESConv restoration and validation/extraction of the official licensed EmoTwiCS archive.
- `methodology.md`: full experimental protocol.
- `Experiment_Artifacts.zip`: aggregate results, frozen split IDs, predictions, plots, data manifests, and original dataset license/readme files.

To reproduce on Apple Silicon with Python 3.13:

```bash
unzip Experiment_Artifacts.zip
unzip ESConv_Release.zip
python3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/python prepare_data.py --emotwics-archive "$PWD/EmoTwiCS_v1.zip"
.venv/bin/python run_baselines.py
.venv/bin/python run_emotwics.py
```

Obtain EmoTwiCS through [Ghent University's official access form](https://lt3.ugent.be/resources/emotwics/). The preparation utility checks release hashes. For Gemma, accept the [official model license](https://huggingface.co/google/gemma-2-2b), authenticate the local Hugging Face CLI privately, then run:

```bash
HF_HOME="$PWD/cache/huggingface" .venv/bin/hf auth login
.venv/bin/python run_gemma_pilot.py --self-test
.venv/bin/python run_gemma_pilot.py --device auto --layers 12 --limit 1
.venv/bin/python run_gemma_pilot.py --device auto --layers 5 12 19 --limit 5
.venv/bin/python run_representation_probes.py
```

The official Gemma files occupy about 10.46 GB; loading converts weights to FP16. Start small and inspect diagnostics before scaling. The collector/probe helpers have synthetic checks, but real-weight results will only be reported after actual execution. Generation steering and blind human evaluation remain subsequent stages.

The repository includes the original ESConv data archive and the official EmoTwiCS v1 archive. The acquired SAE weights are published in the `sae-weights-v1` release with a checksum manifest. Gemma 2 base model weights will be added after licensed access is enabled, using release assets and reassembly instructions. Runtime caches and credentials are not project artifacts. See `Dataset_References.md` for ESConv and both required EmoTwiCS citations. Dataset licenses apply to their respective data; no ownership claim is made over those datasets or pretrained models.

## Restore the uploaded weights

Download all five assets from the [SAE weights release](https://github.com/Shemar786/NLP-PROJECT12/releases/tag/sae-weights-v1) into a directory named `release_assets`. This release contains all three actual 302,131,416-byte pretrained checkpoints. Restore the original checkpoint layout and verify every byte count and SHA256 digest:

```bash
.venv/bin/python restore_release_weights.py --release-dir release_assets --manifest SAE_Weights_Manifest.json --output weights
```

When the licensed Gemma base files are available locally, use both restored directories without downloading the SAE weights again:

```bash
.venv/bin/python run_gemma_pilot.py --model-dir weights/google--gemma-2-2b --sae-dir weights/google--gemma-scope-2b-pt-res --device auto --layers 12 --limit 1
```

The restoration utility also supports ordered multipart assets for larger model files. It checks the combined digest before placing a complete file at its destination.

## Qualitative response evaluation

Dataset-specific response rubrics, blinded human-rating sheets, and paired summaries for ESConv and EmoTwiCS are available through `evaluate_responses.py`. See [evaluation/README.md](evaluation/README.md) for commands, input format, paper references, and the distinction between published ESConv criteria and the project-adapted EmoTwiCS rubric.

The document-aligned, two-dataset Stage 2 runner is documented in [STAGE2_EXPERIMENTS.md](STAGE2_EXPERIMENTS.md), including validation/test commands, strict feature availability, intensity analysis, recognition, ablations, and optional human evaluation. It writes to `results/document_stage2` separately from the older ESConv final protocol.

General capability diagnostics for frozen steering use ARC-Easy/HellaSwag accuracy and WikiText-2 perplexity. See [evaluation/CAPABILITY.md](evaluation/CAPABILITY.md) for running the benchmarks separately or through the full experiment runner.

The latest requirements (true oracle steering, predicted/oracle arousal routing, dialogue-history references, BERTScore/ROUGE-L/strategy alignment, and batched capability scoring) use the default **reuse-first corrected runner**. See [STAGE2_REMAINING.md](STAGE2_REMAINING.md) for the audited completion table and exact remaining-only commands. Old experiment roots and numerical results are preserved.

For the corrected Stage 2 results, open [stage2_analysis.ipynb](stage2_analysis.ipynb). It reads saved response/reference/pairwise/arousal/capability results, plots paired confidence intervals and oracle contrasts, and includes a separately labeled emotion-recognition section. Corrected recognition is preferred when available; existing legacy recognition is not relabeled as the corrected protocol. The earlier `steering_analysis.ipynb` is preserved.
