**Table 1.** Held-out response quality for Vanilla and predicted-category steering. Entries give the absolute mean judge score. Parentheses give the paired change from the corresponding Vanilla row. Scores are on a 1–5 scale.

ESConv frequency steering increased mean empathy, with a paired interval above zero. The corresponding helpfulness and appropriateness intervals include zero. For EmoTwiCS, the six +2 quality contrasts all have negative point estimates, with intervals spanning zero. ESConv (max): empathy +0.000 ([-0.083, +0.078]), appropriateness +0.016 ([-0.057, +0.083]), helpfulness -0.010 ([-0.093, +0.067]). ESConv (frequency): empathy +0.171 ([+0.067, +0.280]), appropriateness +0.052 ([-0.062, +0.161]), helpfulness +0.104 ([-0.005, +0.223]). EmoTwiCS (max): empathy -0.040 ([-0.135, +0.055]), appropriateness -0.090 ([-0.195, +0.025]), helpfulness -0.020 ([-0.135, +0.105]). EmoTwiCS (frequency): empathy -0.020 ([-0.110, +0.070]), appropriateness -0.045 ([-0.135, +0.060]), helpfulness -0.040 ([-0.145, +0.080]).

**Figure 1.** Paired changes in judge-rated empathy, appropriateness, and helpfulness for predicted-category steering. Lines show 95% conversation-bootstrap intervals and the dotted line denotes no change.

Each contrast addresses a different property of the same replies. Intervals crossing zero leave the direction uncertain. EmoTwiCS results describe the specified +2 intervention, while ESConv results describe its validation-selected settings.

**Figure 2.** When does a changed reply help? Outcomes partition the full test sample by literal text change and the blinded judge’s empathy preference.

ESConv · Max changed 107/193 replies, with 17 wins and 20 losses. ESConv · Frequency changed 140/193 replies, with 53 wins and 40 losses. EmoTwiCS · Max changed 172/200 replies, with 38 wins and 39 losses. EmoTwiCS · Frequency changed 175/200 replies, with 38 wins and 30 losses. On EmoTwiCS, both +2 interventions changed most replies, yet decisive wins and losses were much closer than the rate of editing would suggest. In ESConv, frequency selection produced more empathy wins than max selection, alongside more losses. The figure separates intervention activity from its direction of effect.

**Table 2.** Reference strategy alignment for predicted-category steering. A frozen train-fitted classifier assigns strategies to generated replies. Macro-F1 balances precision and recall, and UAR averages recall across labels. The final column counts conversations whose item-level strategy F1 rose among those with higher empathy ratings.

ESConv (max) macro-F1: 0.083 to 0.073, Δ -0.010 [-0.034, +0.014]. ESConv (frequency) macro-F1: 0.083 to 0.060, Δ -0.022 [-0.049, +0.004]. EmoTwiCS (max) macro-F1: 0.191 to 0.221, Δ +0.030 [-0.031, +0.090]. EmoTwiCS (frequency) macro-F1: 0.191 to 0.190, Δ -0.002 [-0.047, +0.039]. The clearest empathy gain in Table 1 occurs with ESConv frequency steering, where strategy Macro-F1 moves in the opposite direction. EmoTwiCS max shows the reverse pattern in the point estimates. Both strategy intervals include zero. The final column measures co-occurrence on the same items; an annotated continuation captures only one acceptable strategy.

**Table 2-b.** Absolute held-out strategy-alignment scores for Vanilla and predicted-category steering, by dataset and pooling method. Macro-F1 and UAR are computed over the fixed strategy label inventory.

Repeat Vanilla for each pooling comparison to show the corresponding baseline explicitly. The highest observed EmoTwiCS Macro-F1 is from max-pooled steering, while the ESConv Vanilla rows have higher Macro-F1 than either steered row. Table 2 reports the paired intervals for these comparisons.

**Table 3.** Stage 1 layer-17 validation probes. Vanilla uses mean-pooled unedited residual activations. SAE rows use max or frequency pooling. Scores average the available split seeds.

Among the SAE summaries, max pooling led on category Macro-F1 for both datasets and on intensity/arousal CCC. The Vanilla row is a residual-stream probe baseline for this representation analysis. On EmoTwiCS, frequency was higher on UAR, suggesting a different recall and precision balance. These input probes characterize feature information. Stage 2 separately measures the model’s behavior under intervention.

**Table 4.** Independent emotion recognition under predicted-category steering. UAR averages label recall. Estimates compare matched predictions within each run. The protocol column identifies differences in evaluation design.

ESConv (max, validation, Earlier ESConv protocol) showed Macro-F1 Δ +0.025 [+0.005, +0.051]. ESConv (max, test, Earlier document protocol) showed Macro-F1 Δ +0.017 [+0.001, +0.038]. ESConv (frequency, validation, Frequency protocol) showed Macro-F1 Δ +0.064 [+0.011, +0.117]. ESConv (frequency, test, Frequency protocol) showed Macro-F1 Δ +0.025 [+0.005, +0.047]. EmoTwiCS (max, validation, Wide max-pooling sweep) showed Macro-F1 Δ -0.006 [-0.012, +0.000]. EmoTwiCS (frequency, validation, Frequency protocol) showed Macro-F1 Δ -0.004 [-0.011, +0.001]. A positive change measures better label prediction under the recognition prompt. Response-quality changes in Table 1 answer a different question. Compare each intervention with its own Vanilla baseline. The earlier ESConv max runs use different protocols from the frequency run, so their differences cannot isolate pooling. Fixed +2 test recognition for EmoTwiCS is shown when saved predictions are available.

**Figure 3.** Validation response quality across strengths in [−2, +2] for each feature pooling and category budget. Lines represent predicted-category steering and bands indicate paired 95% bootstrap intervals.

At +2, EmoTwiCS empathy changes were Max k=5 -0.020, Max k=10 -0.060, Max k=20 -0.160, Frequency k=10 -0.100. The sign and size of the effect can depend on both strength and factor set. These curves characterize sensitivity on validation; Table 1 reports held-out quality at the stated strengths.

**Table 5.** EmoTwiCS validation response-quality contrasts restricted to α from −2 to +2. Each entry shows the paired change from Vanilla and its 95% interval.

Most configurations have small or uncertain effects in this range. At +2 the k=20 max configuration has the largest negative empathy estimate among the listed variants. These validation results motivate caution about larger factor budgets.

**Table A1.** Absolute response-quality means and paired 95% intervals versus Vanilla across steering conditions. EmoTwiCS steering uses α=+2. Vanilla uses zero.

The fixed-strength conditions provide diagnostic contrasts for oracle routing and arousal interventions. ESConv conditions can have different frozen strengths, so an oracle–predicted comparison there also changes strength.

**Table A2.** Blinded pairwise judge outcomes against Vanilla. Preference assigns half credit to ties.

Win, tie and loss rates distinguish the direction of preference from how often the judge made a decisive choice. The pointwise scores and the side-by-side preferences come from separate prompts.

**Figure B1.** Validation recognition sensitivity under predicted-category steering, restricted to α from −2 to +2 for EmoTwiCS. Bands show paired 95% intervals within each protocol. The dotted vertical line marks α=+2.

Within the displayed EmoTwiCS range, the response-quality setting +2 does not yield a clear Macro-F1 gain over Vanilla in either pooling run. These validation curves can explain why an intervention chosen for response quality need not maximize label accuracy. The protocol differences in Table 4 limit cross-pooling conclusions for ESConv.

**Table C1.** General capability under saved fixed replay profiles. ARC-Easy uses accuracy, HellaSwag uses normalized accuracy, and WikiText-2 uses token perplexity.

The replay evaluates selected intervention vectors on generic inputs. Estimates describe those fixed profiles. The fixed +2 EmoTwiCS rows remain pending when no benchmark summary exists, leaving capability effects at that strength unresolved.
