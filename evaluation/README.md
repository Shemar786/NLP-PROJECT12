# Qualitative next-response evaluation

Run from the repository root. `evaluate_responses.py` uses only the Python standard library and keeps the existing ESConv Stage 2 pipeline intact.

## Literature and adaptation

- **ESConv:** [Liu et al. (ACL 2021), §6.4](https://aclanthology.org/2021.acl-long.269/) compares fluency, identification, comforting, suggestion, and overall preference in interactive conversations. `esconv.json` preserves these dimensions, adapted to a fixed-context next-response task. Independent 1–5 ratings are a project addition; this is not a reproduction of their interactive experiment.
- **EmoTwiCS:** [Labat et al. (2024)](https://doi.org/10.1007/s10579-023-09700-0), [Labat et al. (W-NUT 2022)](https://aclanthology.org/2022.wnut-1.12/), and the [official resource](https://lt3.ugent.be/resources/emotwics/) describe Dutch customer-service dialogues, customer emotions, trajectories, and operator strategies. These sources do not supply an established response-generation human-evaluation benchmark. `emotwics.json` therefore explicitly defines a project adaptation: fluency, emotion acknowledgment, relevance, strategy appropriateness, task helpfulness, and overall quality. Cite both dataset papers.

Neither offline rubric measures actual emotion reduction, customer resolution, or downstream conversational success. Those require subsequent interaction/outcome data. Do not use a future customer message as evidence that a newly generated reply succeeded. Keep these human assessments separate from BLEU/ROUGE or automated judge proxies.

## Input

Provide JSONL with one record per task ID and condition:

```json
{"dataset":"esconv","id":"conversation17","condition":"none","context":"Seeker: I feel isolated after moving.","response":"That sounds difficult. What has the move been like for you?"}
{"dataset":"esconv","id":"conversation17","condition":"combined","context":"Seeker: I feel isolated after moving.","response":"Moving can feel lonely. Would you like to talk about what you miss most?"}
```

`seeker` is accepted instead of `context`, so selected Stage 2 `generations.jsonl` records work directly. Select one alpha per condition before building: duplicate ID/condition records fail rather than silently choosing a sweep result. EmoTwiCS needs operator-response generations in the same format; the existing emotion-classification outputs are not response generations. Preserve original Dutch text and speaker labels.

Context must contain only information available before the target response, including relevant prior turns. An opening-message-only study evaluates opening replies only. Candidate and reference must have identical ID sets and contexts. Empty responses are retained as generation failures. Use one task per conversation; repeated turns need conversation-clustered analysis beyond this script. Freeze settings using validation data, then evaluate held-out test conversations. Preserve the EmoTwiCS temporal test split.

## Build and collect ratings

```bash
python evaluate_responses.py build --dataset esconv --input selected_esconv.jsonl --condition combined --reference none --n 100 --output results/qualitative_esconv
python evaluate_responses.py build --dataset emotwics --input selected_emotwics.jsonl --condition combined --reference none --n 100 --output results/qualitative_emotwics
```

Omit `--n` to include all matched tasks. Default: three independent raters, reproducible random sampling and A/B order. Use Dutch-proficient raters for EmoTwiCS and English-proficient raters for ESConv. Calibrate on separate validation examples before collecting test ratings. The sample is uniform; record any desired stratified study separately.

Distribute only one `sheet_raterN.csv` per rater and `INSTRUCTIONS.txt`. Keep `private_key.csv`, `study.json`, source generations, and condition names private. Each criterion has independent A/B scores plus A/B/TIE preference; notes capture explanations, failure modes, and representative examples. Existing study folders cannot be overwritten.

Place each completed sheet into that study's `ratings/` directory, one CSV per rater, then run:

```bash
python evaluate_responses.py score --study results/qualitative_esconv
python evaluate_responses.py score --study results/qualitative_emotwics
```

The scorer requires complete integer ratings, valid preferences, all planned raters and pairs, and unchanged context/replies. `summary.json` reports condition/reference means, paired differences after averaging raters per task, task-bootstrap 95% intervals, and per-criterion rating win/tie/loss counts. Rater files must represent distinct people; the script cannot verify their identities. Intervals are descriptive and unadjusted for multiple criteria; do not treat individual rater votes as independent conversations. Agreement statistics and confirmatory significance testing are not supplied by this standalone scorer.

Read notes alongside aggregate results and report examples of both gains and failures. This tool creates evaluation materials; building sheets alone produces no evaluation results. Dataset licenses still apply to all distributed dialogue text.
