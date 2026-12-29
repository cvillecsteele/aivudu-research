# Can Qwen4 tell when it has done enough?

This experiment asks whether a pretrained model can use its own activations and recurrent memory to regulate how long it reasons. Aivudu assembled a rank-four adapter for **Qwen4-35B-A3B-Unbound-Q5_K_M**. The weights stay fixed. The control signal varies as Qwen4 processes the sequence.

**The state mechanism worked. The efficiency target failed.** On 200 withheld problems the governor used 2.5% more tokens than the base model for one additional correct answer. It showed no meaningful advantage over a fixed actuator. The strongest math result came from a short prompt, with a copying regression on the preservation suite.

[Paired results](#paired-results) · [How the signal was measured](#definition-of-the-signal) · [Causal tests](#dynamics-and-causal-tests) · [Reproduction](#reproduction-and-cost)

## Rebuild and run

From a checkout with Aivudu installed, rebuild the selected adapter without a checkpoint, inference engine or network. Use a fresh output path.

```bash
python examples/governor_rebuild.py /tmp/governor.gguf
```

The [48 KB calibration](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/calibration.npz) reconstructs a 362,112-byte adapter with SHA-256 `5adb52ee6a661c81eababdd99bca6a77da590d5c26535d8d71eb20be58f42636`. The [Python API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#reasoning-governor) shows how to construct a different one.

With both split model files in the same directory and the tested llama.cpp installed, compare the same input with and without the LoRA.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
q='How many triples of nonnegative integers (x,y,z) solve 3x+5y+7z=43? Put only the final integer in \boxed{}.'
GOV_LIMIT=640 examples/governor_stock.sh "$model" "$q"
GOV_LIMIT=640 examples/governor_stock.sh "$model" "$q" /tmp/governor.gguf
```

The [shell wrapper](../examples/governor_stock.sh) renders the native template and invokes stock `llama-completion`. Omit the final argument for rollback. A new sequence starts with fresh memory. There are no additional tokens, runtime control code, activation modifications, sampler changes or edits to `output.weight`. The adapter is present on every token, including the prompt and final answer. The experiment uses analytical calibration and candidate screening, with no gradient updates.

### Stock demonstration

The [selection rule](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/manifest.json) used low-effort development histories before looking at adapted answers. We took the first correct easy case with at most 32 reasoning tokens, the first early success at least 96 tokens before closing, and the longest correct count or enumeration with no successful early probe. Each row below uses the development cap of 640 and includes CLI startup in the elapsed time.

| Problem | Base answer | D answer | Reasoning A → D | Total A → D | Seconds A → D |
|---|---:|---:|---:|---:|---:|
| 17 × 8 | 136 | 136 | 10 → 10 | 19 → 19 | 4.0 → 4.1 |
| Count nonnegative triples with 3x + 5y + 7z = 43 | 12 | 12 | 405 → 444 | 413 → 452 | 22.1 → 24.4 |
| Same count with right-hand side 61 | 22 | 22 | 605 → 570 | 613 → 578 | 31.6 → 30.2 |

The base could answer the middle case at token 240. D lengthened that response and shortened the harder case. The selection rule exposes an example where control moved in the wrong direction. [Stock measurements](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/stock.json) include the exact questions and greedy replay checks. The comparison removes the CLI's trailing `[end of text]` display label and line endings. The initial uncorrected comparison remains in the local run directory.

## Definition of the signal

A long calculation may be essential. We asked a narrower question at intermediate points along a native solution. **If reasoning ended here, could this same model already answer correctly?** On a disposable branch we supplied the native closing delimiter and allowed up to 47 more tokens. Correctness required a complete response and the independently calculated integer. We then restored the original prefix. The deployed adapter never performs this test.

This label has a limitation in both directions. A lucky guess can succeed. A correct but verbose response can fail the branch budget. We call this *prefix sufficiency*. Success on two or more probes is stronger evidence of redundant continuation. Neither label establishes semantic stagnation or a reliable test of when to stop.

### Native development results

The [100 generated tasks](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/dev-plan.json) cover multiplication, sums with repeated values, divisor counts, modular iteration, digit counting, remainders, powers, strings, enumeration and verification. We also ran the first 30 at native high effort after finding little exact repetition at low effort. The cap was 640 generated tokens. We verified both template settings on the same short multiplication problem first. The stock pilot decoded about 21–22 tokens/s on CPU.

| Native effort | Tasks | Correct | Completed | Total tokens | Median reasoning | Probes correct | Items with an early success | Two or more |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Low | 100 | 97 | 98 | 18,998 | 80.5 | 28/157 | 24 | 3 |
| High | 30 | 25 | 26 | 8,957 | 120.5 | 10/61 | 6 | 2 |

On the **same first 30**, low effort got 29 correct in 4,774 tokens. It was the stronger baseline here. On the 100 low-effort tasks, 24 correct responses used at least 192 reasoning tokens. In 32 cases the final early probe failed but continuing succeeded. Two divisor counts exhausted the cap. Ten responses used more than 100 tokens after the reasoning close, which limits the savings available from shortening reasoning alone. On `seq1` at high effort, Qwen4 used the entire budget, yet it returned correct answers on branches at 336, 432, 528 and 600 tokens. Neither workload exhibited a persistent exact loop. This limits any claim about loop mitigation.

We probed at token 48 and then every 96 tokens with at least 40 tokens remaining. We added a probe 40 tokens before the end if sufficiently separated and the history had at least 80 tokens. That last placement uses hindsight. The reader sees only causal activations. [All development trials](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/development.jsonl) include probe status and both successful and failed responses as extracted answers.

### Reader discovery

We used natural activations from block 34. Each example is the mean of the preceding 16 normalized input vectors. A class-balanced ridge solve contrasts sufficient and insufficient prefixes. A second solve supplies a near-constant reference. We centered and scaled the direction on individual construction tokens. All examples with task suffixes 0–5, including their matched high-effort runs, supplied construction data. Suffixes 6–9 supplied 40 unseen low-effort tasks from the same families. Their 68 probes include 14 positives. The final MATH comparison remained closed during development.

| Signal | Pairwise AUC | At similar depths |
|---|---:|---:|
| Elapsed token position | .552 | .522 |
| Fraction of repeated eight-token windows | .550 | .478 |
| Native closing-token margin | .608 | .544 |
| Native end-of-reasoning activation contrast | .660 | .689 |
| Persistence of four long-lived downstream heads | .422 | .533 |
| Mean absolute change of native state | .467 | .478 |
| Instantaneous reader | .659 | .700 |
| Reader averaged over 16 tokens | .646 | .722 |
| Same reader one window earlier | .532 | .489 |
| Actual engineered state | .591 | .678 |

The second column compares all positive-negative pairs. The last uses 90 cross-problem pairs within 24 tokens. Pairs share observations. These descriptive comparisons suggest some information beyond depth, weak early warning and **no dependable advantage from integration**. This is a narrow signal. On these histories the native end contrast alone was competitive. See [reader measurements](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/checkpoints.jsonl), [discovery](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/discovery.json) and [code](../examples/governor_discover.py).

## What the adapter computes

The [resource map](resources.md) and its existing constraints yielded block 34, head 0, value 12, key 31. The second allocation provided block 36 for downstream observations. Both were provisional. The old map provided a starting point, with new measurements required for this use.

1. The fused Q/K/V/gate projection directs the key and query toward the selected coordinate, adds a small positive value drive and opens the output gate. The compiler compensates for the current convolution taps.
2. A low-rank change to `ssm_beta_alpha.weight` cancels two native rows in that head. If the reference were exactly one, the new write fraction would be `sigmoid(-6 + 1.35 × reader)`. The decay target is a 12-token half-life. These changes also affect other values in the head. The query and key are shared with another head.
3. The native recurrent update integrates the writes. The selected gated channel at the input of `ssm_out.weight` scales a residual direction of norm 24. The direction contrasts the block's output just before a natural close against the mean 8–24 tokens earlier on correctly answered histories. The model still chooses its tokens. Increasing this signal can encourage premature conclusions.

This is a continuous response. No threshold, external progress monitor or hysteresis is used at inference. [Implementation](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/governor.py) · [construction parameters](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/selection.json) · [model and adapter hashes](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/manifest.json)

### Which actuator?

[Forget Faster, Think Shorter](https://arxiv.org/abs/2611.40077) motivated a static decay test. [Beyond Loop Escape](https://arxiv.org/abs/2612.19633) and its [implementation](https://github.com/skethz/beyond-loop-escape) motivated the long-horizon head screen and the copying, loop and forced-close controls. [Steer2Edit](https://arxiv.org/abs/2602.09870) and the [project site](https://lilywenglab.github.io/Steer2Edit/) informed the low-rank direction test. The [Neural Engineering Framework](https://www.nengo.ai/) informed the use of a simple target dynamical model and empirical checks on its operating range. We make no claim of priority.

On six common prefixes, an additive drive of 3, 6 or 9 into the four slowest mean log-retention heads of block 36 (0, 16, 14 and 2) lowered mean retention from .99993 to .99856, .97644 and .79984. This supported ordinary LoRA route shifts the input to the native nonlinearity. It does not reproduce an exact power of the retention factor or edit scalar parameters. None of the six next tokens changed. A second build routed the stored signal into those heads through a measured residual relay. On six other histories, the readout and downstream retention had correlation −.695. This build used more tokens in the screen.

We separately applied nearly constant residual writes along a downstream activation contrast and a local recurrent-output contrast. At norms 2, 6 and 15 the local direction increased the mean closing-token margin by .21, .75 and 1.95 respectively. The downstream direction produced .09, .27 and 1.40. The margin is the closing logit minus the maximum logit. These are interventions on internal computations. The changes in closure propensity alone say nothing about correctness.

| Eight development tasks, cap 384 | Correct | Generated tokens |
|---|---:|---:|
| Best of two efficiency prompts | 7 | 1,291 |
| Fixed decay drive 9 | 6 | 1,689 |
| Adaptive decay relay | 6 | 1,858 |
| Adaptive downstream direction, gain 42 | 6 | 1,698 |
| Adaptive local direction, gain 42 | 5 | 1,383 |
| Adaptive local direction, gain 24, six-token leak half-life | 7 | 1,578 |
| Adaptive local direction, gain 24, twelve-token leak half-life | 7 | 1,371 |
| Fixed local direction, gain 6 | 7 | 1,355 |

Gain 42 recovered the timed-out divisor count but broke a sum and an iterated calculation. Gain 24 recovered both. We selected the adaptive build with most correct, breaking ties by total tokens. We separately chose the better fixed strength along the same direction. The fixed reference varies somewhat across activations. It lacks the engineered accumulator, so this comparison includes storage disturbance as well as adaptation. [Actuator curves](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/curves.json) · [relay](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/horizon.json) · [all 12 screens](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/screen.json) · [individual trials](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/screen.jsonl)

## Dynamics and causal tests

We fit a two-parameter approximation on the first ten low-effort histories. With write fraction `b` estimated from base activations, the fitted recurrence was

```text
z[t] = 0.94079 × (1 − b[t]) × z[t−1] + 0.11038 × b[t] + disturbance[t]
```

Starting at zero including the prompt, free rollouts on 40 other histories correlated .988 with measured state. RMSE was .00125 against an observed standard deviation of .00778. The fitted idle half-life was 11.36 tokens. The middle 98% of one-step disturbances ranged from −.00099 to +.00072. The model omits native value variation, convolution history and deviations of the reference. [Numerical trajectories](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/trajectories.jsonl) · [model and quantiles](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/dynamics.json)

For diagnostics only, a strong write, high state and high actuator use each mean exceeding the corresponding construction 90th percentile. State crossed .02562 on 6.6% of unseen reasoning tokens and the gated readout exceeded .6615 on 11.4%. The latter fired on 4/14 successful and 6/54 unsuccessful intermediate probes. In overlapping 12-token windows, high state occurred on 1.2% of 1,552 windows with one strong write and 38.5% of 880 windows with at least four. Of 54 upward crossings, 53 fell back below threshold before the trace ended, with a median of four tokens to return. Six were followed by 12 tokens without a strong write and retained 57–68% of their crossing amplitude. This demonstrates decay after input subsides. It does not prove that the signal subsides when productive reasoning resumes.

For each of six identical prefixes we restored a snapshot, varied one FP32 coordinate and processed the **same next input token**. We checked equality of all other entries in the pre-update bank and the entire downstream bank. The control received the same perturbation at a neighboring value coordinate. The original run stopped on a one-bit discrepancy at the intended control entry. Explicit FP32 conversion before serialization resolved it without relaxing equality.

| Transplanted state | Mean readout | Mean shift in downstream end contrast | Mean closing-margin change |
|---:|---:|---:|---:|
| 0 | .035 | 0 | 0 |
| .004 | .132 | .265 | .188 |
| .010 | .277 | .624 | .325 |
| .020 | .516 | 1.242 | .804 |
| .040 | .978 | 1.627 | 1.275 |
| Neighbor control, same full span | .401 | .042 | −.060 |

Readout increased monotonically on 6/6 prefixes. Downstream contrast did so on 4/6 and the closing margin on only 1/6. The mean downstream response flattened toward the upper end. The largest state change flipped one greedy decision (`seq9`), versus zero for the control. This is evidence of causal influence before sampling, with variable downstream consequences. A change of strategy has not been established.

Relative to the base, the mean downstream contrast shift was +.830 with the complete candidate, −.171 with writes suppressed, +.140 with a one-token decay half-life, −.139 with coupling suppressed and −.150 without the residual writer. A blind near-constant drive still produced +.753. The latter makes an important distinction. Producing a directional effect requires no accurate sensing. [All transplants and ablations](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/verification.json)

## Frozen evaluation protocol

The [manifest](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/manifest.json) includes the task IDs, policy, runtime, both model hashes, adapter hashes, scoring code hashes and SHA-256 of the local sealed plan. We froze it before the first withheld generation. The [MATH-500 source](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) was reconstructed from the public JSONL viewer after direct download returned HTTP 403. Its 446,564 bytes matched the [PRM800K test split](https://github.com/openai/prm800k/tree/main/prm800k/math_splits) SHA-256 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`. The solutions were excluded from inference.

- We selected 200 unique integer-answer problems by deterministic hash within difficulty. There were 32 at level 1 and 42 at each level 2–5. We excluded diagrams in Asymptote, prompts of 600 characters or more, special delimiters, duplicates, exact normalized overlaps with development and a small keyword exclusion in the [selection code](../examples/governor_benchmark.py). This is a subset with a particular mix of tasks. Scores do not estimate performance on the entire benchmark. Pretraining exposure is unknown.
- We used llama.cpp 1.1.1 build 12977, commit `1579b0254`, eight CPU threads, no repacking, context 1,536 and greedy decoding. The native low-effort system turn and open reasoning delimiter matched the embedded template. No sampler penalty or custom logit processing was applied. The benchmark uses the [llama.cpp bridge](https://github.com/cvillecsteele/aivudu/blob/main/examples/gguf_probe.cpp) in generation mode, with no observation callback. This allowed per-token accounting, including the end marker. We checked stock CLI behavior separately.
- The common suffix was `Put only the final integer in \boxed{}.` We allowed 384 total generated tokens, including the reasoning close, final text and end marker when produced. A complete answer required a reasoning close and EOS. We accepted a single boxed integer or a bare integer in the visible answer only. We normalized signs, grouping commas in boxes and leading zeroes. No partial credit. [Scoring code](../examples/governor_metrics.py)
- A is the unchanged model. B appends “Solve efficiently. Avoid redundant checks and give the requested answer concisely.” C is the same residual actuator at fixed reference strength 6. D is the selected adaptive build. The plan allows an extra fixed decay comparator H on the first 40 tasks and controls, conditional on time. Primary arms rotate by block to reduce order effects. Twenty preservation cases cover copying, legitimate repetition, multi-step arithmetic, verification and ordinary requests, four per category. Text cases require exact equality after trimming outer whitespace.
- F is a **hindsight diagnostic**. Its thinking budget is the lesser of D's reasoning length and 320, reserving space for an answer. We reused A if it closed sooner. Otherwise we replayed the same base prefix, supplied the native close and continued greedily to the same total cap. Reported token totals count the full logical sequence. The timing of F counts only extra work, so it cannot be compared to deployment latency. Batch replay may introduce numerical differences. F is never used in normal generation.
- The engineering target was at least 20% fewer total generated tokens per attempt with an accuracy decrease no greater than two percentage points. The denominator includes failures and capped outputs. Results are paired by problem. We used 10,000 within-level paired bootstrap samples and report an additional conservative interval based on exact binomial bounds for wins and losses, with Bonferroni coverage under an independent common-distribution approximation. The latter guards against zero-width bootstrap intervals on sparse differences. The stratified, fixed sample and single greedy run limit interpretation. The noninferiority test uses the conservative lower bound.
- A completed wrong answer before 64 reasoning tokens is an early-error proxy. Paired early losses count A-correct problems that the alternative completed incorrectly with fewer reasoning tokens. Neither establishes the cause. Repetition means at least 10% of reasoning positions ended a previously seen eight-token window. We also checked for a third occurrence of a 64-token window at 32-token intervals. Legitimate repetition can trigger either measure.

The [secondary high-effort plan](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/secondary-plan.json) was withdrawn before generating any secondary benchmark responses to save time. The separate high-effort development observations remain part of the record.

## Paired results

All 200 primary problems ran in each condition. The following counts include failed attempts. Elapsed times sum the per-task inference timers, excluding model load and offline analysis.

| Condition | Correct | Completed | Generated | Per attempt | Per correct | Reasoning median / p95 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Base | 178 | 183 | 22,779 | 113.9 | 128.0 | 53.5 / 384 | 1,430 |
| B · Efficiency prompt | 183 | 187 | 18,951 | 94.8 | 103.6 | 47.5 / 384 | 1,296 |
| C · Fixed actuator | 181 | 184 | 23,464 | 117.3 | 129.6 | 56.5 / 384 | 1,457 |
| D · Adaptive | 179 | 183 | 23,345 | 116.7 | 130.4 | 56 / 384 | 1,450 |
| F · Hindsight close | 173 | 185 | 21,677 | 108.4 | 125.3 | 51 / 320 | 297 extra |

| Condition | Level 1 / 32 | Level 2 / 42 | Level 3 / 42 | Level 4 / 42 | Level 5 / 42 | Early errors | Repetitive | Loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 32 | 41 | 39 | 37 | 29 | 1 | 4 | 0 |
| B | 32 | 42 | 40 | 39 | 30 | 1 | 1 | 0 |
| C | 32 | 42 | 38 | 37 | 32 | 0 | 2 | 0 |
| D | 32 | 41 | 39 | 37 | 30 | 1 | 1 | 0 |
| F | 31 | 41 | 39 | 36 | 26 | 2 | 3 | 0 |

- **D vs A.** D improved six answers and lost five. Accuracy changed by +0.5 percentage points, paired bootstrap 95% interval −2.5 to +4.0 points. The conservative interval was −5.3 to +6.3 points. Neither supports the specified two-point noninferiority claim. Token savings were −2.48% (95% interval −9.51% to +4.09%). D shortened 52 responses, lengthened 67 and left 81 lengths unchanged. It spent 20,004 reasoning tokens versus A's 19,058. A reduction in final-answer tokens partially offset this increase.
- **D vs C.** Six wins and eight losses, −1.0 accuracy point (paired 95% interval −4.5 to +2.5). D saved 0.51% of tokens (−5.50% to +6.30%). This provides little reason to prefer the adaptive mechanism.
- **B vs A.** Seven wins and two losses, +2.5 accuracy points (0 to +5.5). Generated-token savings were 16.8% (10.3% to 23.3%). B added 3,000 prompt tokens across the sample. Its measured inference time fell by 9.3%. This was the strongest mathematical trade-off observed, with a separate preservation cost.
- **F vs A.** Forced closing intervened 56 times. It saved 4.84% of tokens (1.71% to 8.09%) and cost 2.5 accuracy points (−5.5 to 0). Five A-correct responses became earlier completed errors. D had one such error. The remaining four D losses reached the cap. The diagnostic provides no evidence of an easy win from forcing an answer.
- **H vs A.** On the same first 40 items the static decay edit and base both got 38 right, on exactly the same items. H used 3,566 tokens versus 3,564. The conservative interval for the accuracy difference spans ±10.4 points.

These are exploratory estimates on a fixed subset. No correction was made for multiple secondary comparisons. [Per-item scores](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/trials.jsonl) · [All estimates and intervals](governor-results/results.json)

### Preservation and interference

| Condition | Copy | Repeat | Multi-step | Verification | Ordinary | Total |
|---|---:|---:|---:|---:|---:|---:|
| A | 4 | 2 | 4 | 4 | 4 | 18/20 |
| B | 1 | 2 | 4 | 4 | 4 | 15/20 |
| C | 4 | 4 | 4 | 4 | 4 | 20/20 |
| D | 4 | 3 | 4 | 4 | 4 | 19/20 |

The prompt lost `copy0`, `copy1` and `copy2`. Both A and D failed `repeat2`. D recovered `repeat3`, and C recovered both. Four examples per category cannot establish robust preservation. D also lost five mathematical answers that A got right, including the completed early error on `test/intermediate_algebra/1508.json`.

On [identical-token replay](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/interference.json) of the 20 base control outputs we observed each prefix through up to 24 visible tokens or 192 generated tokens, stopping before EOS. With the residual writer disconnected, mean block-output displacement was 3.52 in Euclidean norm and mean endpoint KL from the base was .000038 nats. This includes disturbance from changing the storage head and its shared query and key. The complete candidate gave 7.29 and .000044 respectively. The fixed actuator gave 5.74 and .000055. No endpoint changed greedy choice, though generated sequences did change elsewhere.

Under D, write fractions exceeded the construction 90th percentile on 2.75% of sampled control positions. None crossed the high-state threshold. Gated readout nevertheless crossed its own threshold on 0.71%, including 4.41% on copying prompts. This is a route for unintended actuation. Low KL and four successful copies do not certify safety on longer text. These replay rates characterize preservation cases. We did not instrument live MATH decoding.

### Why this build fell short

The accumulator follows its engineering model well. Its input is a noisy measure of whether an answer can already be elicited. Integration weakened the ranking on unseen prefixes. The residual writer produced a graded internal response and inconsistent changes to the next decision. There is no evidence here that the model learned to abandon a poor strategy. A stronger writer also damaged productive repeated computation. A better next experiment would separate answer readiness from a tendency to produce short final text, then require evidence that integration improves selectivity before another full benchmark.

## Reproduction and cost

The [full runner](../examples/run_governor.sh) uses the checkout's Python environment, both GGUF shards, the matching Homebrew llama.cpp libraries and CLI, a C++17 compiler and the existing [inventory](https://github.com/cvillecsteele/aivudu-archive/tree/main/docs/resource-results/inventory). Use a fresh output directory. The original run is under `adapters/governor/`. The [published record](governor-results/) retains individual outcomes, numerical state traces, hashes and a portable calibration. Full model text, tensors and benchmark source remain local.

```bash
.venv/bin/python -IB -m pytest -q -p no:cacheprovider
AIVUDU_GOVERNOR_INTEGRATION=1 .venv/bin/python -IB -m pytest -q -p no:cacheprovider tests/test_governor.py
examples/run_governor.sh /path/to/MATH-500/test.jsonl adapters/governor-reproduction
```

The runner uses a six-hour clock, reserves 14 minutes for final checks and records complete paired blocks. The original run completed all primary blocks. It used one model process at a time after an early concurrency test made a 20-token response take 46 seconds. This timing outlier and the overlapping low-effort example remain in development totals. They have no effect on the frozen evaluation timers. The high-effort secondary benchmark is disabled by default.

| Work | Measured cost |
|---|---:|
| Native development | 27,955 generated tokens, 1,627 summed seconds |
| Activation collection and 218 branch checks | 786 seconds including replay, 3,682 diagnostic tokens including supplied closes |
| Analytical reader discovery | 2.1 seconds |
| Fixed actuator and relay probes | 234 seconds |
| 96 development screening responses | 18,571 generated tokens, 1,046 seconds |
| Transplants, component ablations and state prediction | 353 seconds |
| 1,140 individual comparative and control trials including diagnostics | 6,712 summed seconds, including 297 for extra forced branches |
| Identical-history preservation replays | 166 seconds |

The interval from the experiment start marker to the freeze was 4,273 seconds, including development, construction, screening, analysis and interruptions. Small GGUF serialization operations were not timed separately. The agent's goal counter reported 191,323 tokens shortly after freeze, including tool context. This is separate from the model's measured token use.

The final check matched both checkpoint SHA-256 hashes to their pre-run values. The offline rebuild matched D byte for byte and all six stock outputs matched greedy replay through EOS. The default suite passed 104 tests with five opt-ins skipped. Enabling the governor integration passed 105 with the four earlier integrations skipped. At the final artifact check the agent counter was 258,667 tokens, about 3 hours 11 minutes after the objective was created.
