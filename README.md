# Understanding and Steering Emotion Representations for Empathetic LLMs

Project by Jin Jon and Shemar Stewart.

The study retains the proposal's two questions: how emotion category and intensity are represented internally, and whether steering those representations improves empathy and response quality.

## Project progress

Both task datasets have been downloaded and audited. The initial progress-report work covered lexical baselines. Later Gemma/SAE steering experiments and automated evaluation were completed on the NVIDIA GPU server described below; blind human evaluation remains pending.

## Initial MacBook experiments

The initial dataset audits and lexical baseline runs used an Apple M2 Pro MacBook with 16 GB memory and CPU execution. PyTorch reported MPS unavailable in that runtime. This hardware description applies to those initial runs; the later Stage 2 experiments used the NVIDIA GPU server described below. ESConv has five split seeds; EmoTwiCS preserves the release's temporal test split and a training-only validation holdout. Emotion-category targets and intensity/arousal targets remain specific to each corpus.

- `run_baselines.py`: ESConv audit, lexical baselines, ablations, bootstrap diagnostics.
- `run_emotwics.py`: Dutch turn-level multilabel cluster and arousal baselines.
- `run_gemma_pilot.py`: official Gemma/Gemma Scope residual and SAE collector, hook checks, reconstruction, truncation, memory, throughput.
- `run_representation_probes.py`: training-only feature screening and validation-selected residual/SAE probes with a matched lexical reference.
- `prepare_data.py`: pinned ESConv restoration and validation/extraction of the official licensed EmoTwiCS archive.
- `methodology.md`: full experimental protocol.
- `Experiment_Artifacts.zip`: aggregate results, frozen split IDs, predictions, plots, data manifests, and original dataset license/readme files.

To reproduce the initial baselines on Apple Silicon with Python 3.13, first obtain `EmoTwiCS_v1.zip` through [Ghent University's official access form](https://lt3.ugent.be/resources/emotwics/) and place your authorized local copy in the project directory. `prepare_data.py` downloads the pinned ESConv JSON from its official source and verifies both datasets:

```bash
unzip Experiment_Artifacts.zip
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

The official Gemma files occupy about 10.46 GB; loading converts weights to FP16. Start small and inspect diagnostics before scaling. These commands document the initial MacBook workflow. The later Stage 2 pipeline executed with real model weights on the server; its code and measured results are linked below. Blind human evaluation remains pending.

The dataset archives are not included in the current `main` branch. Obtain ESConv from its [official repository](https://github.com/thu-coai/Emotional-Support-Conversation) or through `prepare_data.py`, and request EmoTwiCS through its official access form. Dataset references and experimental results remain available. The acquired SAE weights are published in the `sae-weights-v1` release with a checksum manifest. Gemma 2 base model weights were downloaded under the official license and used for the server experiments; those base weights were not uploaded to GitHub. Runtime caches and credentials are not project artifacts. See `Dataset_References.md` for ESConv and both required EmoTwiCS citations. Dataset licenses apply to their respective data; no ownership claim is made over those datasets or pretrained models.

## Later NVIDIA GPU experiments (Stage 2)

After the initial MacBook work, Stage 2 ran on William & Mary's `isc2357-11` server using an **NVIDIA RTX PRO 5000 Blackwell GPU with approximately 48 GB VRAM**. This stage used Gemma 2 2B base weights in FP16, the layer-17 Gemma Scope SAE, and Qwen2.5-7B-Instruct in BF16 for automated evaluation. The work involved activation collection, SAE feature steering, response generation, and evaluation; it did not train or fine-tune the base language model.

The automated validation and test runs are complete. The [Stage 2 write-up, results, and graphs](https://github.com/Shemar786/NLP-PROJECT12/tree/hyojin/updated_stage2) and [server experiment code](https://github.com/Shemar786/NLP-PROJECT12/tree/hyojin/stage2_server) are on the `hyojin` branch. Human ratings have not yet been collected. After the results were backed up, the server job was stopped and its downloaded model weights and temporary runtime were deleted; the shared project code and results were preserved. Re-running model inference requires restoring the runtime and downloading the licensed weights again.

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
