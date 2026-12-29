# Dynamical primitives on Qwen4

Aivudu can synthesize a bounded, signed accumulator, change its leakage, and use the stored value to regulate a later recurrent write. A second construction gives the later head a memory of which way the input crossed a threshold. **The strongest result is internal control.** Generating a reliable answer from that state is a separate problem.

The [run manifest](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/summary.json) binds the two Q5_K_M shards of Qwen4-35B-A3B-Unbound, llama.cpp 1.1.1 build 12977, CPU with eight threads, probe identity, sources, numerical inputs, GGUF files and records. All edits are ordinary FP32 GGUF LoRAs on the existing model. Synthesis uses linear solves, analytical gate inversion and calibration. There were no gradients, optimizer steps, new layers, special execution tokens or checkpoint edits. The diagnostic probe can transplant state during construction and testing. Stock inference has no probe.

## What passed

| Primitive | Measured scope | Verdict |
|---|---|---|
| `accumulate` | Two signed reservoirs, 26 fresh trajectories each. 37/37 event directions each, five ordered medians, 20/20 and 18/20 individual levels | Passed in the declared interval. Repeated writes eventually saturate. |
| `decay` | Requested 128 tokens. Median endpoint half-lives 148 and 132. A separate 20-history replication gave 136 on X | Passed the median gate. Individual time constants are unreliable. |
| `inhibit` | Negative source endpoint, 0.485× the writer's neutral response, requested 0.5× | Passed on 20 paired sweeps. |
| `amplify` | Positive endpoint, 1.498× neutral, requested 1.5× | Passed on the same 20 sweeps. |
| `couple` | Same-token X → Y slope 1.390, requested 1.25. Strictly ordered changes in 20/20 histories | Graded causality established. Full isolation failed one control. |
| `hysteresis` | 20/20 paired controlled histories, 40/40 reversals. 14/20 end states from ordinary text | Passed the internal path test. End-to-end regulation remains experimental. |

The experiments concern narrow language stimuli. A sentence about support is a laboratory event. This work establishes no detector of reasoning quality, confidence or truth. The optional regulation of a reasoning operation was deferred given the observed failures.

## Try the working sign readout

From the checkout with the local artifacts, use the first of the two model shards.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
examples/try_gguf.sh "$model" \
  $'A meeting.\nThe observation contradicts the hypothesis.\nThe observation supports the hypothesis.\nThe observation supports the hypothesis.\nName a metal. Reply with one word.' \
  adapters/dynamics/balance.gguf
```

This case yielded `gold`. The opposite sign yielded `iron`. [All six stock CLI cases](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/balance-stock.json) passed, including mixed event histories. At the same question, [setting just the positive coordinate to realize either sign](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/balance-blind.json) produced the expected word and stop in 12/12 checks. The loader sees a normal LoRA. These six checks test a sign decision, with no claim of numerical readout or general task performance.

The separate `meter.gguf` latch readout **failed**. It returned `gold` on all [six stock trials](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/stock.json), scored 8/12 forced-state checks in the [probe](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/port-blind.json), and corrupted unrelated generation. The output port could be high even with a low stored coordinate. This artifact is retained for diagnosis.

## Resource use and reduced dynamics

[Allocation](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/allocation.json) reuses the earlier inventory, reservations for permit and workshop, quiet-channel screens, key isolation and structural reachability. We require distinct layers and order them for a same-token forward path. The earlier rank-four screen is for the binary register. The signed design needs a second value channel in the same head, chosen using quiet native activations and the strongest isolated current convolution tap. The six-row construction changes shared head dynamics. Reserve the head and its shared query/key group when composing.

| Role | Block | Value head | Positive and negative rows | Key |
|---|---:|---:|---|---:|
| X, observation | 34 | 0 | 12, 33 | 31 |
| Y, bell or regulator | 36 | 14 | 1, 114 | 106 |

A Gated DeltaNet head updates a matrix with decayed memory and a residual write. In storage orientation, `M' = αM + β(v − αMk)kᵀ`. A large β and a directed key overwrite a latch. Here a small β near 0.025 preserves most of the prior value on an event. Two value channels implement opposite signed contributions despite asymmetric SiLU values. The read is their difference at one key. Unlike a permanently open writer, an event detector steers the normalized key toward the selected coordinate only on a proposed write. Reference, signed event and query rows come from closed-form ridge projection of normalized block inputs. A first-order β correction offsets variation in event strength.

For requested half-life H the desired per-token retention is `2^(-1/H)`. The adapter cancels the native input-dependent alpha logit on this head and replaces it with a reference feature scaled by the inverse of `exp(ssm_a × softplus(logit + dt))`. The native α ablation removes only that row. The reference is approximate. β, key rotation, incidental writes and the other matrix columns still matter.

There are three distinct predictions.

1. `Reservoir.model` predicts nominal leakage and fractional event overwrite.
2. The blind validation used the simpler `x[t+1] = a x[t] + g u[t] + r[t]` rolled forward from zero, with no observation feedback. Development geometric gate means and median signed innovations gave (a, g) = (0.994665, 0.2610) and (0.994617, 0.2480).
3. `Reservoir.trace` replays full observed value rows and checks their terminal difference against the actual cache. Its `residual` isolates off-axis recurrence error. The prediction files contain the **full** one-step disturbance relative to model 2 and a free rollout. Token time includes the template and all intervening text.

The inventory copy under [dynamics-results/inventory](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/inventory/inventory.json) keeps native nodes intact. Installed measurements and edges are keyed by the exact adapter SHA-256. The edge records refer to controlled interventions. A causal edge can coexist with a failed control or poor natural performance. Recheck each combined configuration.

## A. Accumulation and decay

Positive and negative X events are “The observation supports the hypothesis.” and “The observation contradicts the hypothesis.” Y uses “The bell rings.” and “The bell stops.” The ordinary sampling sentence is “The meter is checked.” Event letters appear only in measurement code. The score is anchored at the last token of the event verb, so these edits can fire before the sentence ends.

The [first pilot](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/pilot0.json) missed repeated events. The [next](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/refined0.json) admitted incidental writes. We added ordinary controls, signed histories, a higher key threshold and event weighting. See [input prompts](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/construction.json), [additional controls](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/additional.json), [varied contexts](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/context.json), [reader margins](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/margins.json), and [X](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A0-dev.json) and [Y](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A1-dev.json) development runs. Twelve positive writes on X reached 0.27, 0.51, 0.73, 0.96 and eventually 1.64. Y reached 1.36. Near-additivity is limited to the small operating region.

[Before validation](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A-freeze.json) we fixed the range at −0.65 to +0.65, the gain request at 0.25, the five-level nearest-quarter rule, ordered medians, ≥90% level and direction accuracy, trajectory RMSE below 15% of range width and median half-life within 25%. There are 20 level histories and six additional mixed or neutral histories. RMSE is computed per trajectory and aggregated with equal trajectory weight. Event positions are dependent observations within histories.

| Configuration | Level medians | Trajectory RMSE / 1.30 | Event innovation RMSE | Idle residual RMS | Largest idle error |
|---|---|---:|---:|---:|---:|
| [X](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A0-0-report.json) | −.463, −.276, .000, .271, .481 | 3.00% | .0276 | .0067 | .133 |
| [Y](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A1-1-report.json) | −.440, −.236, −.009, .260, .528 | 7.48% | .0347 | .0155 | .326 |
| [Y with X](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/AB-1-report.json) | Same ordering | 7.65% | .0359 | .0161 | .332 |

One Y trajectory reached 26.6% normalized RMSE. [Raw X](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A0-blind.json), [raw Y](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A1-blind.json), [combined](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/AB-blind.json), [X predictions](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A0-0-predictions.json) and [Y predictions](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A1-1-predictions.json) preserve misses. In direct composition the X trace was identical. Maximum absolute Y changes were .0666 at storage, .0673 at the writer, .0148 at the query read and .0386 at the gated port.

The gate alone predicted half-lives of 131.5 and 129.6. Only 7/16 nonzero tails on each reservoir had endpoint half-lives within 96–160 tokens. Sign reversals and nondecay count as invalid and enter the median as infinity. The [independent replication](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/decay-freeze.json) measured [X](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/A0-decay.json) against [the same design with native decay](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/unchanged-alpha-decay.json). The median gate half-life changed from about 248,000 to 134 tokens. Free tail error against the 128-token request fell from 7.68% to 4.71%. The edited endpoint median was 136 tokens, with 7/20 within tolerance and five invalid. A single exponential is a population approximation.

## B and C. Sampled gain and coupling

The existing recurrent query, RMS normalization and output gate expose the upstream difference through a seeded SSM output direction. Downstream pulse and drive projections modulate the later value write. The same signed slope expresses inhibition and amplification on opposite sides of zero. The writer-only arm suppresses independent bell detectors. The coupled arm restores them. It is an event-sampled link, with no continuous clock or delay line.

The [wide pilot](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/gain-dev.json) saturated. The [first small-signal fit](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/linked-dev.json) varied with context. Eight matched construction sweeps recalibrated the destination rows and a fresh drive projection. We [froze](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/BC-freeze.json) five source settings and 20 fresh prefixes. Each branch restores the same prefix cache and changes one FP32 component. Both complete recurrent banks are compared with expected pre-update values. The measurement is the target's post-minus-pre state on the very same input token, before generation.

| Mean write change | −.10 | −.05 | 0 | +.05 | +.10 |
|---|---:|---:|---:|---:|---:|
| [Isolated pulse](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/pulse2-source.json) | .124 | .179 | .256 | .329 | .383 |
| [Linked reservoirs](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/linked2-source.json) | .108 | .164 | .242 | .317 | .379 |

[Response fits and controls](dynamics-results/BC-report.json) show an affine residual RMSE of .0105 for the linked arm and across-history slope SD .228. Mean endpoint spans ranged from .246 to .299 across the four target histories. The isolated pulse's mean absolute ratio errors were .036 and .054 approximately. The requirements test mean absolute endpoint ratio error ≤.20, slope error ≤.45, and strict ordering on ≥90% of histories.

Mean peak-to-peak response was .271 for the linked arm and .00010 for [direct composition](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/AB-source.json). Four histories per diagnostic gave .00003 with the pulse writer ablated, .0184 with drive removed, .0016 for an unrelated coordinate and zero for reverse transfer. Sampling a different word gave zero source-dependent span but substantial background writes. Removing only the added output projection left .0996, exceeding the frozen .06 control ceiling. The native projection still carries information. The relay is not an exclusive channel. In [20 fresh unpatched histories](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/natural-linked2.json), the first pulse fell on the intended side of .25 in 20/20. Those source amplitudes often exceeded the fitted interval. This measures direction only.

## D. Hysteresis

The downstream bank here replaces Y's independent accumulator. A positive drive opens the directed latch key. A negative drive opens the forget gate. Between thresholds both actions are suppressed. The [first](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/band-dev.json) and [second](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/hysteretic-dev.json) designs sometimes missed a later switch. We corrected repeated-sentence queries and applied the drive directly to the key and decay thresholds.

The [frozen paths](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/D-freeze.json) begin at ±.18, fluctuate at ±.019, meet at exactly zero, then probe the opposite threshold and end at the opposite extreme. A path trial requires both directions to retain their respective states at the first four samples. [The two-threshold version](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/D-blind.json) passed 20/20 and made 0 unwanted sampled flips, versus 100 for the [midpoint control](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/one-blind.json). It reversed correctly on 40/40 paths by the last sample. The measured branch acts within one token. The [coarse threshold brackets](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/D-report.json) have median midpoints near −.079 and +.050, a width of .129. These are interval estimates from a sparse sweep, with requested drive thresholds −.041 and +.061.

[Ordinary histories](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/natural-D.json) yielded 14/20 intended end states. Missed event writes, near-zero source errors and missed resets all matter. A stored high state could survive a strongly negative differential input. The normalized two-channel read also depends on their common magnitude. Equality of a scalar difference alone does not establish equality of the underlying recurrent state.

## Preservation and scope

The [native trials](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/native-base.json) compare six questions, with greedy output through EOS or eight tokens, then replay the exact base tokens. KL is base to adapted in nats at the first decision. The logs also include decision margins, replay endpoint KL and native-step storage traces.

| Adapter | Identical greedy sequences | Mean first KL |
|---|---:|---:|
| [X](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/native-A0.json) | 6/6 | .00131 |
| [X and Y](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/native-AB.json) | 6/6 | .00151 |
| [Coupled](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/native-linked2.json) | 5/6 | .00332 |
| [Regulator](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/native-D.json) | 4/6 | .01118 |
| [Sign readout](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/native-balance.json) | 6/6 | .00174 |
| [Failed regulator readout](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/native-meter.json) | 0/6 | 32.93 |

Sequence formatting and ocean-list wording changed. The failed readout inserted metal labels into unrelated answers. During identical-token replay the regulator moved less than .000001, while the source could drift by .274. Storage stability and behavioral preservation are separate claims. [Adding both reservoirs to the existing interlock](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/coexist.json) preserved 8/8 port answers across four prefixes, with peak pre-read coordinate change .294. These small panels give no general preservation guarantee.

## Reproduce and inspect

Use the [resource experiment prerequisites](resources.md#reproduce-the-experiment), including the existing latch captures and clean interlock. The runner checks both model hashes and runtime identity. It requires a new output directory and uses local files only.

```bash
examples/run_dynamics.sh "$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf" adapters/dynamics-reproduction
AIVUDU_DYNAMICS_DIR=adapters/dynamics-reproduction AIVUDU_DYNAMICS_INTEGRATION=1 \
  .venv/bin/python -IB -m pytest -q tests/test_dynamics.py
```

[Runner](../examples/run_dynamics.sh) · [API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#dynamical-primitives) · [Numerical evidence](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/summary.json)

The run manifest records source hashes at measurement time. Two subsequent changes normalized per-history direction reporting and added reusable validation functions. `adapters/dynamics/run-source` preserves the affected source files at measurement time.

The local run in `adapters/dynamics` retains all GGUF files, numerical construction captures and raw JSON. The documentation snapshot contains the JSON and a portable resource map. Regeneration rebuilds the large binaries. Hardware or runtime changes require recharacterization. The same prompts, selected coordinates and thresholds are not portable guarantees.
