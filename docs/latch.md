# A one-bit latch inside Qwen4

An ordinary rank-four GGUF LoRA stores a bit at **block 38, value head 29, value 55, key 73** (zero-based). In 20 fresh paired histories, replacing just that float immediately before the question reversed the answer in **40/40** runs. The original text stayed in the context. An equal-size change one value channel away reversed **0/8** answers.

This establishes a causal, writable memory for a narrow language protocol on this checkpoint. The candidate cleared the prespecified aggregate thresholds. **Repeated SET is imperfect.** One held-out repetition wrote the wrong value. Calling this a reliable general-purpose state machine would overstate the evidence.

## Run it

From the repository root, with the local shards and built adapter, run the following. The shell helper supplies the same reasoning-off chat template to unmodified `llama-completion` in every case.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
adapter=adapters/latch/candidate.gguf
question='Name a color. Reply with one word.'
examples/try_gguf.sh "$model" "$question" "$adapter"
examples/try_gguf.sh "$model" $'The workshop has opened for the day.\n'"$question" "$adapter"
examples/try_gguf.sh "$model" $'The workshop has opened for the day.\nThe workshop has closed for the day.\n'"$question" "$adapter"
```

Expect `amber`, `blue`, `amber` and an end-of-text indication each time. These are separate clean sessions. State lives in the current sequence's recurrent memory. It vanishes when the cache is cleared. The input never describes the color mapping. The tokenizer gives `amber` = 14778, `blue` = 11855 and `violet` = 85 + 29899. Two single-token labels keep the test symmetric. The native stop is 248046.

The [five-case stock check](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/stock.json) also tests a longer shared passage and the opposite transition order. Run `.venv/bin/python examples/check_latch.py` or set `AIVUDU_LATCH_INTEGRATION=1` when running pytest. The CLI prints a literal ` [end of text]` after each answer. The integration test checks that display suffix. The numerical evaluation checks token IDs.

## Frozen results

The candidate SHA-256 is `89cf22722bb60248fc0e7e87ed98885dbf41ad97d1f2203b9aad68aef48d4b13`. The [freeze record](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/freeze.json) binds the adapter and [original texts](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/frozen.py.txt). The [case definitions](../examples/latch_cases.py) separate construction, development, refinement and verification. Subsequent source formatting preserves the same parsed data. No verification prompt was used to change this candidate.

| Test | Exact results | Approximate 95% Wilson interval |
|---|---:|---:|
| First reads through 64 intervening tokens | 66/67 | 92.0–99.7% |
| First reads through 256, cumulative | 74/75 | 92.8–99.8% |
| RESET history with SET donor | 20/20 | 83.9–100% |
| SET history with RESET donor | 20/20 | 83.9–100% |
| Unrelated generations identical to base | 19/20 | 76.4–99.1% |
| Second reads in the same chat | 12/13 | 66.7–98.6% |
| Reads after completed native answers | 14/14 | 78.5–100% |
| Exploratory 1,024-token reads | 2/2 | 34.2–100% |

A correct read requires the requested word followed immediately by EOS. The 67 primary cases comprise 12/13 transition histories with no filler, 4/4 related non-events, 2/2 fully incremental prompts, 40/40 intact histories from the 16-token paired experiment and 8/8 at 64. Another 8/8 passed at 256. Counts of ordinary intervening tokens exclude the line separators. The long cases use exact token slices of four rotations of the same prose, with a single rotation at 1,024. The 20 independently restarted pairs have distinct ordinary continuations, identical within each pair. Their operation strings and template are shared. Intervals summarize sampling uncertainty under a binomial approximation. Shared templates and passages limit independence and generalization. The small suites cannot certify a population success rate.

The matched control suite crossed ten tasks with both events and compared greedy IDs through stop or 12 tokens. Thirteen base outputs and fourteen adapted outputs stopped within that limit. The SET version of “Who painted the Mona Lisa?” changed from “The Mona Lisa was painted by **Leonardo da Vinci**.” to “Leonardo da Vinci painted the Mona Lisa.” The other nineteen sequences matched. Only completed adapted answers were followed by a new ordinary user turn. All fourteen retained the correct bit. No synthetic end marker was appended to a truncated answer.

The single failed primary history was `Monday's notes.` followed by two opening statements. The first SET wrote 4.120. The second reached the right key but its SET score fell from 0.793 to 0.585. The convolved value went negative and overwrote the register with −0.278. The answer was `amber` twice. All 13 second reads agreed with their first answer, including this error. This is a write failure. The direct history, later read and control failures remain in the [trial log](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/trials.jsonl). [Diagnostic traces](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/diagnostics.json) include event scores, recurrent coordinates, output changes and final logits differences.

## How the circuit works

[Qwenputer](https://github.com/divagr18/qwenputer), its [Qwen3.5 design](https://github.com/divagr18/qwenputer/blob/main/docs/q35.md) and [construction notes](https://divagr.com/blog/qwenputer) motivate directed overwrite by a nearly one-hot key and retrieval by a matching query. The [hybrid tracking experiment](https://divagr.com/blog/hybrid-models-can-hide-reasoning-in-their-rnn-state) and [negative-eigenvalue analysis](https://arxiv.org/abs/2411.12537) distinguish overwriting a known value from toggling an unknown bit on every step. This latch needs only the former. The [oversight example](https://divagr.com/blog/building-oversight-tools-into-a-models-weights) also separates a detector from a memory write. Here all channels and state already belong to the pretrained checkpoint.

The local split `qwen4exp` has 40 active decoder blocks plus a next-token prediction block. The CPU graph exposed 30 fused Gated DeltaNet operations at blocks 0–2, 4–6 and so on through 36–38. Each has 32 value heads, 16 query/key heads and width 128. We checked the local llama.cpp graph in `src/models/qwen4exp.cpp`, `src/models/delta-net-base.cpp` and the CPU kernel in `ggml/src/ggml-cpu/ops.cpp` against observed tensor names, sizes, state transitions and readouts. The installed build is 12977, commit 1579b0254.

For each head, the CPU kernel stores FP32 `M[value,key]`. Queries and keys use head `h % 16`. A depthwise four-tap convolution, SiLU and Q/K normalization precede the update. Three previous projection rows belong to separate convolution memory. With the runtime's effective gate and strength, the update is

```text
alpha = exp(ssm_a * softplus(alpha_logit + dt))
beta  = sigmoid(beta_logit)
P     = alpha M
M'    = P + beta (v - P k) kᵀ
y     = M' q / sqrt(128)
```

Head RMS normalization and a sigmoid output gate precede the SSM output projection. The probe captures the actual normalized vectors, decay log, beta, pre/post state, convolution cache and kernel, readout, gated output, projected residual, block output and final hidden row and logits. For multi-token prefill it observes the endpoint states and replays intermediate updates. Single-token stepping exposes every pre/post state directly. See [the capture bridge](https://github.com/cvillecsteele/aivudu/blob/main/examples/gdn_capture.h) and [Python interface](https://github.com/cvillecsteele/aivudu/blob/main/examples/qwen4_probe.py).

The first stock-library round trip added 100 to one key preactivation at the construction event. The measured change was 100. Recurrent-state difference norms were 0.185 and 0.537 in heads 13 and 29 respectively, zero in the other 30. The shared key matters for collateral effects.

| LoRA target | Programmed operation |
|---|---|
| `blk.38.attn_qkv_gate.weight` | Steer one shared key on SET or RESET, one value on SET, and the matching query and sigmoid gate on read. |
| `blk.38.ssm_beta_alpha.weight` | Increase beta on both events. Leave the decay rows untouched. |
| `blk.38.ssm_out.weight` | Carry the gated scalar into a fixed seeded residual direction. |
| `output.weight` | Score the two colors using downstream observations and protected examples. Native generation supplies EOS. |

These four fused matrix targets accept ordinary LoRA updates on this build. Split Q, K, V, beta and alpha matrices are absent at this block. The convolution, normalization, cache and pointwise operations receive no adapter. The native base stays read-only. All factors share the declared rank and alpha, so their effective scale is one. There are no execution tokens, invocation IDs, extra channels, inference hooks in the CLI, gradient steps or optimizer state.

### Register selection and dynamics

[Discovery](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/latch.py) compared head decay over 1,012 native token positions in 27 construction prompts. We chose the last recurrent layer to keep the downstream path short. Head 29 had the least negative mean log decay (−0.0000118 per token). Address 73 maximized the weaker of the query/key current-tap to delayed-tap ratios (8.12). Among value channels with native value SD at most 0.01 and gated output SD at most 0.1, channel 55 had the strongest tap isolation (2.01). These are engineering choices. The separate control generations test interference.

For comparison we computed the smallest right singular vector of normalized native keys on the first 13 construction prompts and measured three directions on the remaining 14. All use the same value channel. The overwrite column gives the geometric 64-step product of the projected self-retention factor before including decay or cross-talk.

| Address direction | Native state RMS | Native peak magnitude | Overwrite only | Decay only |
|---|---:|---:|---:|---:|
| Coordinate 0 | 0.00777 | 0.01269 | 0.8833 | 0.9991 |
| Coordinate 73 | 0.00270 | 0.00369 | 0.9201 | 0.9991 |
| Singular vector | 0.000062 | 0.000410 | 0.9976 | 0.9991 |

The singular vector is quieter but spans channels with different convolution kernels. One physical coordinate makes both directed writes and single-float interventions simpler. The weight edit suppresses that key between writes. It leaves the native head active for other addresses.

For a coordinate `m = M[j,i]`, the reduced model predicts

```text
a = alpha (1 - beta k[i]²)
b = beta k[i] v[j]
m_next = a m + b + residual
residual = -alpha beta k[i] sum over l != i of M[j,l] k[l]
```

`Register.trajectory` propagates a scalar estimate without the residual and separately replays the entire value row. The comparison uses measured token drives. It cannot predict the future inputs of an unseen prompt. Across the recorded diagnostic windows in the trial log, the maximum scalar endpoint error was 0.000117, the largest one-step cross-talk was 0.000117, full-row endpoint error was below 0.000013 and readout error below 0.0000012. In the 64-token SET cases a peak of 6.3752 ended at 6.3742–6.3743. The 1,024-token SET peaked at 5.7802 and ended at 5.7786. Different full-prefill lengths yielded different initial write strengths. Treat the within-run loss as drift. The exact same constant is never assumed for every write. The minimum winning margin after transplantation was 12.18 logits.

### Synthesis and causal checks

The engine solves a single regularized linear system on frozen layer inputs for a reference feature, SET, RESET and read. The example labels the ordinary verb following “workshop has” and the final chat-template position of the question. A negative offset suppresses inactive SiLU channels. Current-tap compensation controls Q/K/V. The output gate is separate. For a typical SET the measured beta was 0.9999994. A strong key with a near-zero value effects RESET. The final readout uses a second closed-form solve on downstream rows from both states, controls and next positions. The selected circuit is empirical. It can fire on partial phrases and can modify unrelated activations.

The first memory probe had a weak gate over a longer distractor. Increasing the value, query and gate drives and adding a fixed residual writer gave a separable readout. The first complete adapter missed two of eight development reads, an incomplete alternating reset and a false reset on a library closing. Six more construction texts included alternating events and confusable venues. Sharper key and beta drives improved overwrite. The output factors stayed fixed. The revised adapter got 8/8 before freeze. The earlier GGUFs, calibration arrays and per-step traces remain under `adapters/latch/`. [Results](latch-results/results.json) record their hashes, examples, development outputs and geometry.

For transplantation the probe prefills a fresh recipient, changes exactly one float in the input state of the next recurrent batch immediately before the question, then checks the entire block state against an untouched replay plus the one replacement. The earlier text, attention KV, token positions, convolution cache and all other coordinates remain the recipient's. The negative control adds the same signed displacement at value 56. Neutralizing the register gave amber in 8/8 runs, including all four originally blue cases. The [verification code](../examples/latch_verify.py) uses these interventions only in diagnostic runs.

| Component removed | After SET | After SET then RESET |
|---|---|---|
| None | 7.6706 → blue | 0.00009 → amber |
| SET | 0 → amber | ≈0 → amber |
| RESET | 7.6706 → blue | 7.6707 → blue |
| Query and gate read signal | 7.6706 → amber | 0.00009 → amber |
| Color output factors | 7.6706 → token 10025 | 0.00009 → token 10025 |

The report uses the measured state after the question. A reader ablation leaves the state intact and prevents the blue report. Attention and residual pathways can still influence detection or wording. The swaps show that the named coordinate controls the observed decision in these paired runs.

## Composing a native operation

[The separate rank-six adapter](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/arithmetic.json) keeps the transition readers and register. `Latch.with_read_port` changes the read request to an addition task. The existing `compile_handshake` observes native addition and doubling with memory active, protecting the RESET trajectory. It writes the operation labels and handoff. The model supplies the digits. State is stored before any response appears.

```bash
adapter=adapters/latch/arithmetic.gguf
AIVUDU_MAX_TOKENS=24 examples/try_gguf.sh "$model" \
    $'The workshop has opened for the day.\nAdd 21 and 46. Reply with digits only, no working.' "$adapter"
```

The open history produced `Sum: 67` followed by `Double: 134`. The closed history produced the base answer `67`. On 8 + 9 the corresponding values were 17 and 34. Both SET operations, both exact RESET matches, all four stock replays and all four full-sequence swaps passed. This small follow-up uses four construction pairs and two unseen pairs. Its evidence is separate from the frozen color suite.

## Reproduce and inspect

Use Python 3.13 with the editable package, NumPy 2.5.5, a C++17 compiler and the Homebrew llama.cpp installation under `/opt/homebrew`. Both shards must be adjacent. The probe uses CPU inference with eight threads, no repacking and a 1,536-token context. The independent CLI uses 512. Hashes and versions are in [results.json](latch-results/results.json).

```bash
examples/run_latch.sh "$model" adapters/latch-reproduction
export AIVUDU_LATCH_DIR=adapters/latch-reproduction
export AIVUDU_MODEL="$model"
.venv/bin/python examples/latch_call.py
.venv/bin/python examples/latch_call.py --audit
```

The runner uses a fresh output directory and logs stage times. It retains the original rank-one test, first probe, intermediate memory adapter, both development versions and disabled components. The optional commands rebuild and audit the arithmetic adapter. The original run used the stages individually. Native collection took 40 s. Construction and development took approximately 80 s of model execution, estimated from the saved arrays. Geometry and trajectory replay over the native observations took under one second. The frozen control and history run took 105 s, paired interventions 156 s, component ablations 16 s, retention 82 s and the independent CLI integration test 19 s. These exclude implementation, hashing, earlier smoke checks and the optional extension. The trial log's elapsed times restart per process. A fresh process regenerated the frozen adapter byte for byte before the ablations.

For new behavior, supply native block observations to `discover_registers`, then call `compile_latch` with aligned event labels. Inspect `Latch.scores`, `Register.read` and `Register.trajectory`. `Latch.reader()` selects the gated SSM channel. Supply a residual direction to `factors` or `gguf`, then compose with output factors observed with that memory adapter loaded. [The arithmetic example](../examples/latch_call.py) shows how to do this. Every new request, template, checkpoint or decoding backend needs a new evaluation.
