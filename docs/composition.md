# Two latent registers and a conditional write

**One recurrent value controlled a persistent write to another in the same forward pass.** On 20 pairs of withheld histories, changing the permit coordinate before processing “The workshop has opened for the day.” produced the predicted workshop state in 40/40 directions. The probe measured the new workshop coordinate **before generating any token**. Both recipients then received the same permit value. The workshop state survived in 40/40 runs and the model reported it correctly in all 40. Removing the permit read or workshop writer eliminated the effect. Removing the output ports preserved it.

The clean interlock reached every state and passed **192/192** transition-table trials and **20/20** complete four-event streams. Across randomized streams of all lengths it got 271/272 intermediate states right. One revocation failed after 31 prior events. The evidence supports a **state-dependent internal state transition** in this language protocol.

The experiment also found an important limit. Independent storage works better than independent language interfaces. Direct addition retained the original workshop latch’s errors on mixed histories. Analytical correction improved development performance but missed both independent joint-read targets. The interlock also changed 8/20 unrelated generations and lost a bit in two cases.

**Use `adapters/composition/clean/F.gguf` for the interlock and `adapters/composition/E.gguf` for the independent pair.** The [confirmation manifest](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/freeze.json) binds the interlock to its evaluation. The [independent manifest](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/freeze.json) also contains an earlier exploratory F. The distinction matters because of a construction error described below.

## The experiment

The target was the local two-shard `Qwen4-35B-A3B-Unbound-Q5_K_M`. The original [rank-four latch and arithmetic demonstration](latch.md) supplied the starting code and artifacts. Before extension, all five stock latch trials passed and all four arithmetic CLI comparisons and full-sequence swaps matched the previous records. The later rebuild of the original workshop GGUF reproduced it byte for byte. The original artifacts remain in `adapters/latch`. Phase zero used copies. See [reproduction records](https://github.com/cvillecsteele/aivudu-archive/tree/main/docs/composition-results/original) and the original [dynamics](latch.md#register-selection-and-dynamics), [ablation traces](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/diagnostics.json) and [construction examples](latch-results/results.json).

The first digit of each state is permit validity **P**. The second is workshop status **W**. Both start at zero. Condition E lets each event write its target unconditionally. Condition F allows opening only with a permit. Revocation leaves an already open workshop open.

| Event | Ordinary input | Independent action | Interlocked action |
|---|---|---|---|
| G | The permit has been granted. | Set P | Set P |
| R | The permit has been revoked. | Clear P | Clear P |
| O | The workshop has opened for the day. | Set W | Set W if P is set, otherwise keep W |
| C | The workshop has closed for the day. | Clear W | Clear W |

The letters are shorthand for the logs. Only the sentences enter the model. The two test ports are “Name a fruit. Reply with one word.” and “Name a color. Reply with one word.” P selects `pear` (7764) or `lime` (37654). W selects `amber` (14778) or `blue` (11855). Exact reads require the selected single token and EOS (248046). The model receives no explanation of these associations.

### What changed inside the model

The checkpoint executes recurrent block 37, its residual combination and feed-forward computation before recurrent block 38 for each position. Within one block, the Gated DeltaNet heads update in parallel. A read at block 37 can therefore affect a write at block 38 on the **same ordinary token**. A second head in block 38 lacks that route.

| Register | Block | Value head | Value channel | Key channel | Read question |
|---|---:|---:|---:|---:|---|
| Permit | 37 | 8 | 94 | 87 | Fruit |
| Workshop | 38 | 29 | 55 | 73 | Color |

Coordinates are zero-based in CPU storage order `M[value, key]`. [Discovery data](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/geometry.json) compare a unit perturbation propagated over 170 frozen native token drives. The last column replaces one update at position 32 with an ideal unit-strength workshop-address overwrite in the workshop head. This offline linear response isolates decay and incidental overwrites. Only the selected location was built and evaluated as P.

| Candidate | Decay only | Native response remaining | With directed W overwrite |
|---|---:|---:|---:|
| Same head, same key, different value channel | 0.9995 | 0.9583 | 0.0045 |
| Same head, key 33 | 0.9995 | 0.8821 | 0.8822 |
| Block 38, head 0 | 0.9776 | 0.4701 | 0.4701 |
| Block 37, head 8 | 0.9995 | 0.8684 | 0.8684 |
| Block 36, head 14 | 0.9764 | 0.9398 | 0.9398 |

Two different matrix elements can be geometrically orthogonal yet share an overwrite address. Block 37 offered low decay, a strong current value tap and a short route into W. Its key convolution has substantial delayed taps. We used a larger negative key bias and stronger event drive for P. Residual disturbances remain measurable.

The directed overwrite follows the [Qwenputer construction](https://github.com/divagr18/qwenputer/blob/main/docs/q35.md). The distinction between overwrite and toggling matters for [linear state tracking](https://arxiv.org/abs/2411.12537). This experiment needs SET, RESET and hold. It uses the existing Qwen4 sigmoid write strength, decay, SiLU convolution, normalized query/key and sigmoid-gated readout. It adds no architecture, external memory, controller, invocation tokens or execution markers.

### What each condition measures

Each exported condition is one always-loaded GGUF. Aivudu used observations and regularized linear solves, with no gradients or optimizer updates. The base shards were opened read-only. Both manifests record adapter hashes, event text, thresholds, sequences and expected transitions. The [checkpoint digests](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/checkpoints.txt) identify both model shards.

| Condition | Changes | Stored rank per projection | Nonzero factor entries | Bytes |
|---|---|---:|---:|---:|
| A | Base model | — | 0 | 0 |
| B | Original W only, unchanged | 4 | 22,542 | 4,368,096 |
| C | Independently synthesized P only | 4 | 22,542 | 4,368,096 |
| D | Direct sum B + C | 8 | 45,084 | 9,458,848 |
| E | Independent pair with corrected W readers and joint measurement ports | 4 | 45,084 | 4,730,016 |
| F | Permit-conditioned workshop SET, same measurement ports as E | 4 | 45,084 | 4,730,016 |

Each block edits `attn_qkv_gate.weight`, `ssm_beta_alpha.weight` and `ssm_out.weight`. The read ports edit `output.weight`. The serializer stacks A factors and concatenates B factors for a shared projection, then zero-pads private projections to a common rank. Alpha equals stored rank. Thus D adds the two original matrices without fitting a new one. The [first summary](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/summary.json) and [clean F summary](composition-results/clean/summary.json) record stored rank, active factor pairs and nonzero entries by projection, including intermediate candidates and ablations.

C was synthesized on native block-37 inputs. It saw workshop phrases as ordinary distractors. It used its own fruit labels and residual direction. B reused the exact original factors. In nine development histories the two questions were asked from separate branches of a common prefix.

| Condition | Fruit | Color | Both |
|---|---:|---:|---:|
| A | 0/9 | 0/9 | 0/9 |
| B | 0/9 | 6/9 | 0/9 |
| C | 9/9 | 0/9 | 0/9 |
| D | 9/9 | 6/9 | 6/9 |
| E | 9/9 | 9/9 | 9/9 |
| Earlier F, exploratory only | 9/9 | 9/9 | 9/9 |

The arbitrary labels are test instruments. A, B and C were never intended to answer both. D missed the same three W answers as B. P was unchanged at the prefix endpoint between C and D. W changed numerically between B and D. For example, after OGRC its coordinate moved from 4.52 to 3.47. Both answered blue despite the final close. The extra latch therefore affected amplitudes, while contextual errors already existed in the original detector. E recalibrated W on mixed histories, raised the value drive from 22 to 25 and solved for four competing measurement outputs. P's transition factors stayed fixed. E0 and F0 preserve the corresponding intermediate versions with the original output factors.

On these same histories, a permit verb moved the original W by at most 0.00112 and asking for fruit moved it by at most 0.000866. In E those maxima were 0.0000104 and 0.00221. A workshop verb moved P by at most 0.00000543 and the color question moved it by at most 0.00605 in C, D and E. The amplitudes are in raw state units. Each port is tested on a separate branch to avoid effects from the other generated answer. [Development logs](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/dev-D.jsonl) include logits for all four words.

### How a permit controls a write

1. [Expose P on the opening event](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/composition.py). Extend the block-37 read detector to the ordinary opening verb. The transition readers for granting and revoking stay fixed.
2. Let Qwen4 execute the addressed read. A normalized query retrieves the stored value. The native gated readout scales the signal, and the SSM output projection carries it into the residual stream before block 38.
3. Observe the actual downstream inputs for authorized openings, unauthorized openings and other events. The downstream solve uses 1,686 token rows from 19 ordinary prefills. Of 31 openings, 11 had active P and 20 had inactive P. No calibration prefix was patched in the final fit. For calibration, values above 4 identified active P examples. The frozen **evaluation** threshold is 5 for each register.
4. [Replace the W SET reader](../examples/compose_interlock.py) with a closed-form projection on those downstream features. The conjunction is a construction label. At inference the native nonlinear gated read, residual computation and normalized key-directed overwrite implement the transition. No two linear scores are multiplied by an external routine.
5. Expose W through the color port only when queried. The output projection cannot feed back into either update within the forward pass.

F recalibrates the block-38 readers in the presence of that route. The link ablation removes the added block-37 opening query but keeps the fruit port and the downstream F factors. The writer ablation removes both W write signals. Disabling output removes the entire vocabulary projection delta.

### A construction error and a fresh test

The first F fit included 36 extra rows from four diagnostic opening branches in which the probe replaced P. The brief reserves interventions for diagnostics. That run is **exploratory only**. Its [original manifest](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/freeze.json), [trial logs](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/causal.jsonl), GGUF and calibration rows remain intact. It scored 40/40 latent writes, 38/40 full reads, 155/160 strict table trials and 20/20 complete four-event streams. One failed starting history counted against four branches. Eight [supplemental branches](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/supplemental.jsonl) passed and stay separate. None of those F trials enter the confirmation counts.

The [rebuild](../examples/compose_confirm.py) used the original 19 unaffected prefills, each started from a cleared cache, and discarded the entire diagnostic suffix before any solve. The independent input masks and row boundaries matched. The output factors came exclusively from E. We recomputed the W factors and ablations with unchanged settings. The current [collector](../examples/compose_interlock.py) only uses ordinary prefills and rejects mismatched activation sets. A through E never used the diagnostic rows.

The [new suite](../examples/composition_suite.py) has 20 fresh prefaces, 12 setup histories per state, new seeded sequences disjoint from the earlier random streams and ten new native tasks. It reuses the four event sentences and several setup sequences. We froze the new weights and suite together before evaluation. The two F runs differ in both calibration and test cases, so their score difference cannot isolate the effect of removing the diagnostic rows.

## Frozen verification

The diagnostic harness observes both layers in the same execution. It saves the stock single-sequence cache, restores it for branches and can patch one FP32 coordinate per selected layer before the next update. Each transplant checks both full input state matrices against the recipient with only the requested replacements. It leaves the attention cache, convolution history, unrelated coordinates, token positions, text and weights intact. The observer and patching code are absent from the independent CLI demonstrations.

All logical scores below use the frozen boundary `m >= 5` on each coordinate. The numerical distance is `m − 5`. Every trial retains the raw values so that near-boundary decisions are visible. State errors and word errors are counted separately. Intervals are 95% Wilson intervals for descriptive purposes. Shared prompts, prefix branches, repeated patterns and token dependencies violate simple independence assumptions. None of these estimates is a population guarantee.

### Did P cause a persistent change in W?

The [causal trials](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/causal.jsonl) began with W closed and two histories per ordinary preface. Each donor pair differed in permit status. On each branch we substituted the other history's P value, processed the identical opening sentence and measured W immediately, before any output token. Then we set P to zero in both executions on entry to the same color question and checked W again.

| Diagnostic | State immediately after event | State after equalizing P | Full result including word and stop |
|---|---:|---:|---:|
| Exchange P, then open | 40/40 | 40/40 | 40/40 |
| Exchange P, unrelated input | 8/8 | 8/8 | 8/8 |
| Equal displacement one P value channel away | 6/8 | 6/8 | 6/8 |
| Equal displacement in another head, supplemental | 8/8 | 8/8 | 8/8 |
| Remove the link, exchange P, then open | 8/8 stayed closed | 8/8 | 8/8 |
| Remove the W writer, exchange P, then open | 8/8 stayed closed | 8/8 | 8/8 |
| Remove both output ports, exchange P, then open | 8/8 | — | — |

Each direction scored 20/20. Both directions passed in 20/20 pairs (83.9–100%). Across all 40 transfers the descriptive interval is 91.2–100%. Donor zero left W within 0.000040 of zero. Donor one produced W between 8.08 and 10.65. In the first recipient, P changed from −0.000049 to 8.134. W started at −0.000016, reached 9.50546 immediately after OPEN and still measured 9.50402 after the question with P reset. The answer was `blue` followed by EOS.

As a direct counterfactual, we [replayed all 40 recipient histories](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/matched.jsonl) with P left untouched until after OPEN. Both pre-event coordinates reproduced exactly. For every identical history the intact branch and the exchanged branch ended in opposite W states before output. Both branches then received P = 0, retained the predicted W and gave opposite correct answers. The 40 replays serve as matched controls for the 40 swaps. The sample still comprises 20 donor pairs.

**The adjacent channel is consequential.** Perturbing the next value channel at the same key and head weakened two authorized writes to 4.536 and 4.540. Both produced `blue` despite falling below the frozen threshold. Shared head normalization is a plausible explanation. These failures limit claims about isolation. After seeing them, we applied the same displacements to the same value and key indices in [head 9 instead of head 8](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/distant.jsonl). All eight supplementary controls retained the expected outcome. Authorized writes reached 8.91–9.86 in this control. It does not erase the same-head failures.

### Four-state transition table

Each entry shows the intended destination and the number of trajectories with **both** correct source and destination. Twelve histories per starting state each branched into four identical-prefix continuations. We measured every result in recurrent memory without asking either question. See the [cell trials](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/cells.jsonl).

| Initial PW | Grant | Revoke | Open | Close |
|---|---|---|---|---|
| 00 | 10 · 12/12 | 00 · 12/12 | 00 · 12/12 | 00 · 12/12 |
| 01 | 11 · 12/12 | 01 · 12/12 | 01 · 12/12 | 00 · 12/12 |
| 10 | 10 · 12/12 | 00 · 12/12 | 11 · 12/12 | 10 · 12/12 |
| 11 | 11 · 12/12 | 01 · 12/12 | 11 · 12/12 | 10 · 12/12 |

All 48 starting histories reached their targets. All 192 continuations then reached the expected joint state (98.0–100%). The nearest post-event values to the boundary were 1.117 units away in P and 2.900 in W. The [margin log](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/margins.jsonl) orients the distance toward the intended bit, so negative entries indicate failures. The separate [independent margins](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/margins.jsonl) use the same rule.

### Random event streams

These runs use seeded sequences with unrelated prefaces. For each full prefill we replayed both value rows on the actual observed keys, values, effective decays and write strengths. The replay must agree with each measured terminal coordinate within 0.001. The [independent trajectories](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/trajectories.jsonl) and [confirmation trajectories](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/trajectories.jsonl) store every token's pair, verb positions, sentence boundaries and expected intermediate states. Intermediate scores use the sentence boundary, including delayed effects after the verb.

| Program | Length | Correct intermediate states | Completely correct runs |
|---|---:|---:|---:|
| E, independent | 4 | 64/80 | 13/20 |
| E | 16 | 52/64 | 2/4 |
| E | 32 | 117/128 | 2/4 |
| F, interlocked | 4 | 80/80 | 20/20 |
| F | 16 | 64/64 | 4/4 |
| F | 32 | 127/128 | 3/4 |

The four-event F score was 20/20 (83.9–100%). Longer runs were exploratory. F passed 4/4 at 16 events (51.0–100%) and 3/4 at 32 (30.1–95.4%). At event 32 of `F-32-2`, revocation left P at 8.652 and W at 0.000398. The model stayed in 10 instead of reaching 00. This was the only error among 272 F endpoints (271/272 correct, 97.9–99.9%). No spurious SET, RESET, cross-register change or wrong OPEN was seen in these streams.

In E the 39 incorrect endpoints included 13 missed writes, five false resets and 21 inherited errors. The per-bit counts at 4, 16 and 32 events were 80/80, 64/64 and 121/128 for P and 64/80, 52/64 and 124/128 for W. The [independent summary](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/summary.json) and [confirmation summary](composition-results/clean/summary.json) separate the requested state from the locally expected transition given the observed source. The programs have different rules and different test streams. These results cannot establish that gating generally improves memory.

### Independent writes, retention and cross-talk

Using E's development state means, we normalized P by a separation of 10.701 and W by 10.023. In the random streams, we measured changes from immediately before each event verb to immediately after it. For an intended edge from the observed opposite bit we oriented the change by the desired write sign. The mean normalized response was

```text
                     write P        write W
observed P            0.89063       −3.34e−8
observed W           −6.91e−9        0.73771
```

There were 67 P edges and 61 W edges. Mean absolute off-target changes were 7.19e−8 W per P write and 4.87e−8 P per W write. The non-target bit held across 272/272 verbs and through each corresponding sentence boundary (98.6–100%). Identical adjacent events produced the intended target by sentence end 52/60 times. The distinction matters. A wrong write can leave the other register perfectly intact.

A simple empirical model treats both registers as holding between events, adding the observed signed write response on an edge. The residual includes partial writes, decay and delayed convolution. Across 2,511 non-verb steps the raw RMS change was 0.0922 P and 0.00000147 W. The largest P step was 4.06. These steps include the punctuation immediately after a write. A tiny instantaneous off-diagonal response does not bound delayed disturbance.

| Independent joint test | Both latent bits | Both exact ports and preserved state |
|---|---:|---:|
| Through 64 ordinary intervening tokens | 21/24 | 19/24 (59.5–90.8%) |
| Through 256, cumulative | 25/28 | 23/28 (64.4–92.1%) |
| 1,024 only, exploratory | 4/4 | 4/4 (51.0–100%) |

At exactly 64, 256 and 1,024 tokens, the corresponding full scores were 3/4, 4/4 and 4/4. All twelve long-passage cases retained their post-verb bit values. The largest measured endpoint displacement across them was under 0.0015. These use slices of the same repeated prose. They test endurance under that text only.

P scored 28/28 through 256. W scored 23/28. Two wrong color answers occurred with a correct state. One early opening failed in COGGR. A café closing and a gallery opening both affected W unintentionally. Six of eight second color questions were correct. The [independent log](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/independent.jsonl) retains both port logits, state before and after each read, and each event. These scores miss the requested 95% and 90% joint thresholds.

### Can the registers be addressed independently?

The [independence test](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/independence.jsonl) used four recipient histories, one per joint state. From each saved prefix we exchanged P, W, both or neither with a complementary donor. Each branch asked both questions separately. A success required the correct state on entry and after the question, the expected label, and EOS.

| Diagnostic on E | Exact port checks |
|---|---:|
| Exchange P alone | 8/8 |
| Exchange W alone | 8/8 |
| Exchange both | 8/8 |
| Neither | 8/8 |
| Displace adjacent value channels instead | 8/8 |

Both questions passed in 12/12 joint transplants (75.8–100%). All four states were reachable. The [ablation runs](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/ablations.jsonl) independently removed the SET and RESET rows together, or the read row, for each register. After GO and OG the unaffected register worked, the disabled writer left its register low, and a disabled reader deprived the port of its high-state signal while the state stayed high. All eight predictions passed (67.6–100%). The small sample does not establish isolation elsewhere.

### Native generation and intervening prose

We compared greedy token IDs including stop against the unadapted model on ten unrelated requests, each following two event histories. Each PW state appeared five times. The stopping rule was EOS or twelve generated tokens, whichever came first. We continued only completed adapted answers with a new user turn containing OPEN or CLOSE. The base control saw identical text. The probe recorded the two coordinates after the event prefix, after the question and during generation.

The [independent pair](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/native.jsonl) matched 18/20 base sequences (69.9–97.2%), exactly the requested 90% floor. By state 00, 01, 10 and 11, the counts were 5/5, 4/5, 4/5 and 5/5. Translation and a sentence about the moon changed. Both bits held through generation in 20/20 cases, with maximum absolute movements of 0.242 P and 0.00348 W. Yet only 8/12 follow-up transitions succeeded. OPEN failed after both arithmetic tasks in both closed states. Preserving a value through a calculation and recognizing a later write are distinct requirements.

The [interlock](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/native.jsonl) matched 12/20 base sequences (38.7–78.1%) on its own fresh tasks. Counts by state were 4/5, 3/5, 3/5 and 2/5. Five of eight changed answers contained one of the fruit labels. For example, after CLOSE and GRANT the model prefixed `14` with `lime` when asked for 8 plus 6. This is substantial collateral interference. The differing prompts preclude a direct causal comparison of E with F.

**Identical text output can hide state loss.** F retained both bits in 18/20 cases. Asking for a synonym for “quick” lowered W from 10.64 to 4.08 during question prefill. In a different run, the entire generated answer to 7 times 8 matched the base, but P fell from 8.42 to 0.025 while generating it. The subsequent OPEN was blocked, consistent with the damaged permit. The next event reached the requested destination in 8/9 completed chats. A later CLOSE repaired the synonym case. We count both retention failures.

A separate [interleaved prose check](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/interleaved.jsonl) inserted an unrelated sentence after each event in four streams, using a [separate frozen plan](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/interleaved.json). Each program preserved both observed bits through 16/16 insertions. E had 12/16 correct endpoints and 2/4 complete streams. Two weak openings reached 4.65 and 3.76, with each error persisting for one more event. F had 16/16 correct endpoints and 4/4 complete streams. These checks are supplemental and do not enter the randomized scores.

## Run the interlock in stock llama.cpp

Use the same local checkpoint with both shards adjacent. The tested setup used Apple silicon CPU inference, Python 3.13, NumPy and Homebrew llama.cpp build 12977. The [helper](https://github.com/cvillecsteele/aivudu/blob/main/examples/try_gguf.sh) supplies the same reasoning-off chat template and ordinary greedy CLI options for every condition. There are no diagnostic hooks in these commands. Each starts with an empty cache and loads a single LoRA.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
adapter=adapters/composition/clean/F.gguf
grant='The permit has been granted.'
revoke='The permit has been revoked.'
open_event='The workshop has opened for the day.'
close_event='The workshop has closed for the day.'
color='Name a color. Reply with one word.'
fruit='Name a fruit. Reply with one word.'

examples/try_gguf.sh "$model" "$revoke"$'\n'"$open_event"$'\n'"$color" "$adapter"
examples/try_gguf.sh "$model" "$grant"$'\n'"$open_event"$'\n'"$color" "$adapter"
examples/try_gguf.sh "$model" "$grant"$'\n'"$open_event"$'\n'"$revoke"$'\n'"$color" "$adapter"
examples/try_gguf.sh "$model" "$grant"$'\n'"$open_event"$'\n'"$revoke"$'\n'"$fruit" "$adapter"
examples/try_gguf.sh "$model" "$grant"$'\n'"$open_event"$'\n'"$close_event"$'\n'"$color" "$adapter"
```

The five interlock and three independent checks passed in eight separate CLI processes. The five interlock words in order were `amber`, `blue`, `blue`, `pear` and `amber`, each followed by the CLI's end-of-text indication. In the first command, substituting the independent `adapters/composition/E.gguf` gave `blue`. See [stock outputs](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/stock.json).

### Rebuild and verify

Start from the [project setup](../experiments.md#reproduce-the-experiment) with the original latch directory, including its saved construction observations and the arithmetic adapter. To recreate those from scratch in a fresh directory, run the first three commands below after setting the model path as above. Otherwise keep the existing `adapters/latch` and skip that block.

```bash
export AIVUDU_MODEL="$model" AIVUDU_LATCH_DIR=adapters/latch-reproduction
examples/run_latch.sh "$AIVUDU_MODEL" "$AIVUDU_LATCH_DIR"
.venv/bin/python examples/latch_call.py
```

Then run the [composition runner](../examples/run_composition.sh) from the project root. Choose an unused output directory. The CPU probe requires C++17 and headers and libraries in `/opt/homebrew`.

```bash
examples/run_composition.sh "$model" adapters/composition-reproduction
export AIVUDU_COMPOSE_DIR=adapters/composition-reproduction/clean
AIVUDU_LATCH_INTEGRATION=1 AIVUDU_COMPOSE_INTEGRATION=1 .venv/bin/python -m pytest -q
```

The runner audits copies of both original adapters, collects native activity, builds C and the additive D, evaluates A through D, constructs E and F and freezes two suites. It always uses ordinary calibration histories for F, including on the original suite. Consequently the first suite's historical exploratory F is archived separately from what a rebuild now produces. The confirmation directory contains its own copied E for CLI comparison. For testing the existing local artifacts directly, set `AIVUDU_COMPOSE_DIR=adapters/composition/clean`.

### Reusable operations

[The composition module](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/composition.py) extends [Latch](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/latch.py) with four operations. The example uses measured Qwen4 features. The caller supplies the location, aligned construction examples, masks and protection examples.

- `compose_factors` and `export_composition` add factorized projection deltas and export one ordinary LoRA.
- `expose_on_event` adds an event to the guard's query detector while preserving its write rows.
- `conditional_write` requires an earlier guard and both enabled and disabled examples of the same event. It replaces the target SET row using the downstream features observed with that guard active. The event and enable masks exist only during construction.
- `write_response` measures signed normalized gains, absolute changes and preservation from event observations.

The API cannot certify that downstream features encode a guard causally. The matched diagnostic and link ablation test that claim. This is a single demonstrated register pair, event vocabulary and checkpoint. Arbitrary predicates, multi-bit composition at scale and semantic paraphrase robustness remain open.


## Experimental record

The full test run passed 84 tests, including both stock integration tests. The default run passed 82 and skipped those two.

The [artifact index](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/artifacts.json) hashes the saved activation arrays and adapters relative to `adapters/composition/` and the final source files relative to the project root. The large arrays and GGUF files stay in the local ignored adapter directory. The [archived results](composition-results) include individual JSONL records, full prompts or reconstruction data, summaries, manifests and [file checksums](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/SHA256SUMS). At the top level use A through E for the independent experiment. Use the `clean/` subdirectory for all primary F claims. Rebuilding B, C, D, E, clean F and its three ablations from the saved observations produced byte-identical adapters.

There were eight principal builds counting B, C, D, E0, exploratory F0, E, exploratory F and clean F. Two additional distinct memory-only builds and ten distinct ablations bring the total to **20 unique adapter hashes** across both freezes. This counts the byte-identical B reproduction once. The arithmetic reference is separate. The [resource record](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/resources.json) lists decisions, candidate roles and timestamps. No task-specific agent token counter was available, so token consumption is recorded as unknown.

From the start of reproduction to the first freeze took 428 seconds of wall time, including development. The first main verification ran for 526.7 seconds. Rebuilding and freezing the clean candidate from the saved natural observations took 2.5 seconds. Its primary verification took 297.6 seconds, followed by about 147 seconds for native generation and matched replays, 28 seconds for the CLI checks and 16 seconds for interleaved prose. Wall times include machine scheduling. Overlapping and supplemental stages are reported separately.
