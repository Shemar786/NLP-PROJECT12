# Persistent Stage 2 experiments on isc2357-11

This folder runs the proposal's ESConv steering experiment with Gemma 2 2B and the
Stage 1 selected layer 17 SAE. It does not train a new base model. The original
proposal, Stage 1 files, and legacy Stage 2 results are preserved.

## Start, inspect, stop, and resume

Run these in a terminal connected to **isc2357-11**, not on the Mac:

```bash
cd /home/sjstewart/NLP-PROJECT12-hyojin/stage2_server
./stage2.sh status
./stage2.sh start
./stage2.sh resume
./stage2.sh stop
```

`start` and `resume` start a detached Python process with a run lock. Closing the
chat, reaching a chat usage limit, closing VS Code, or disconnecting SSH does not
terminate it. A second start cannot create a duplicate runner. Server shutdowns,
reboots, administrator termination, and unrecoverable errors can stop it; use
`resume` after resolving the cause. This is a detached process, not a scheduled
job or a guarantee against server failure.

```bash
tail -f /home/sjstewart/NLP-PROJECT12-hyojin/results/stage2_server_v1/runner.log
cat /home/sjstewart/NLP-PROJECT12-hyojin/results/stage2_server_v1/status.json
```

The status includes the current step, PID, last heartbeat, completed checkpoints,
and any error. Each step also has its own log in `results/stage2_server_v1/logs/`.
An `error` entry can retain a prior attempt's failure after resuming; `status`,
`runner_alive`, and the current step indicate whether work is currently active.
`waiting_for_gpu` means less than 22,000 MiB is free on GPU 0; the runner checks
again every 60 seconds. It never terminates other users' jobs. GPU compute may
be shared with existing jobs when sufficient memory is available.

## Automated work

1. Verify the transferred Gemma checkpoint's hashes, restore the original ESConv
   archive, pin/download the layer 17 SAE and Qwen2.5-7B-Instruct judge.
2. Run real-weight CPU checks for hook alignment, finite SAE reconstruction,
   unchanged logits at zero strength, and a nonzero steering intervention.
3. Regenerate missing ESConv layer 17 activation matrices and training-token
   statistics in this run's activation folder. Check row IDs/splits, model/SAE
   revisions, training token count, and diagnostic agreement against Stage 1.
   Existing feature sets are reused, not selected again using test responses.
4. Generate responses for 20 frozen validation conversations: no steering,
   gold-label prompting, oracle/predicted category, exploratory intensity,
   combined, shuffled-label, and five random-feature controls. The SD-strength
   grid is -2, -1, 0, 1, 2. Neutral strength remains eligible.
5. Apply the local automated judge. Freeze each steering strength using validation
   composite scores with coherence/length guards and a minimum judgment parse
   rate. If these checks fail, save the error and stop before test evaluation.
6. Generate/evaluate 100 test conversations with the frozen strengths; write
   paired conversation-bootstrap intervals and paired sign-flip permutation tests.
   The nine primary condition-by-quality comparisons receive Holm correction.
7. Produce blank blind human-evaluation sheets for two raters, 500 pairs each
   (five comparison conditions × 100 conversations). Keep `key.csv` private from
   raters. The automated workflow ends at `awaiting_human_ratings`.

Responses are saved and fsynced after each batch. An interrupted final JSONL
record is backed up and repaired on resume. Completed response records are reused
only when their immutable protocol hashes agree. Changing settings/source after
launch requires a new run directory. Legacy pilot outputs are not mixed into this
run because their SD/active-mean provenance is ambiguous.

## Human evaluation and limits

Raters score empathy, appropriateness, helpfulness, and coherence from 1–5 for
each reply, then select A/B/tie overall. `human_eval/INSTRUCTIONS.txt` contains
the full prompts. Return completed sheets to `human_eval/ratings/<rater>.csv`.
Do not put blank template sheets there as completed ratings.

After real ratings are collected:

```bash
EMOTION_PROJECT_ROOT=/home/sjstewart/NLP-PROJECT12-hyojin \
EMOTION_STAGE2=/home/sjstewart/NLP-PROJECT12-hyojin/results/stage2_server_v1 \
/var/tmp/sjstewart-nlp-stage2/venv/bin/python stage2_human_eval.py score
```

Automated judge scores are secondary proxies pending human validation. Stage 1
found no validated ESConv intensity features: its relaxed intensity candidates
are explicitly exploratory. Disgust/shame category sets also use relaxed
fallbacks. This runner implements ESConv generation; EmoTwiCS Stage 1 results
remain available, but Dutch transfer generation/evaluation remains future work.
No results or human ratings are invented.

Model assets and the runtime reside in node-local `/var/tmp/sjstewart-nlp-stage2`;
results and code reside in the shared home project. Scratch data can be cleaned by
server policy. Keep the weights until automated work and required reruns finish,
and back up results before deleting them. A deleted checkpoint must be downloaded
again for generation. Hugging Face tokens are not part of this code bundle.

## Figures

A separate detached figure worker watches for completed analyses. It saves PNG
and PDF versions in `results/stage2_server_v1/figures/`, using the white-grid,
multi-panel style of the Stage 1 figures. Outputs include validation strength
sweeps, test quality comparisons, paired effect sizes with confidence intervals,
pairwise outcomes, intensity interactions, and response diagnostics. Each figure
manifest records the hashes of its real input files. Human figures wait for a
human-rating summary; no placeholder results are plotted.

`stage2.sh start/resume` also starts this worker; `stage2.sh stop` stops it.
Its heartbeat and log are `plot_status.json` and `plot_worker.log` in the run
folder. The figure worker may remain waiting for human ratings after automated
experiments finish.

## Runtime recovery

The launcher sets `TRITON_PTXAS_BLACKWELL_PATH` and `TRITON_PTXAS_PATH` to the
server's installed `/usr/local/cuda/bin/ptxas`. This addresses the conda Triton
package's missing `ptxas-blackwell` binary without changing the shared packages.
`setup/runtime_versions.json` records the verified package versions.
If the private virtual environment is removed, recreate it with:

```bash
/home/sjstewart/cnn_env/bin/python setup/bootstrap_runtime.py
```

## Validation

```bash
/var/tmp/sjstewart-nlp-stage2/venv/bin/python -m unittest -v test_protocol
```

Protocol tests exercise mixed-setting rejection, interrupted JSONL recovery,
duplicate detection, exact stratified samples, coalesced interventions, unique
random controls, and null paired inference. The pipeline also writes a separate
real-weight `technical_check.json` before the main experiment.

## Retrieve Gemma after accepting its license

Authenticate privately with the Hugging Face CLI, then run `setup/download_gemma.py` using the private runtime. It downloads the exact Stage 1 revision into the configured local model directory and verifies all shard checksums, the tensor index, configuration, and tokenizer. Credentials and model checkpoints are not committed.
