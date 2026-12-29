# Finding and allocating computational resources in Qwen4

**Can an agent use yesterday’s measurements to build a new mechanism today?** On one local Qwen4 checkpoint, Aivudu recovered the two known register locations, found a third, and compiled an alarm latch into the existing permit and workshop interlock. The resulting rank-six LoRA preserved all eight earlier port responses in a small matched comparison. The alarm itself returned the right word in seven of eight cases.

[Inspect the inventory](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/inventory/inventory.json) · [Run the Python examples](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#qwen4-resource-discovery-and-allocation) · [Read the result summary](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/summary.json) · [Compare cold and warm runs](resource-results/comparison.json)

## What the inventory knows

The [target record](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/summary.json) identifies both SHA-256 shard digests of `Qwen4-35B-A3B-Unbound-Q5_K_M`, quantization, llama.cpp 12977 commit 1579b0254, CPU execution and a digest of the measurement implementation. Each adapter has its own SHA-256 scope. The map has 152 nodes and 490 directed relationships. It covers **five recurrent blocks** out of this checkpoint's 30. An unrecorded connection is unknown.

| Question | Evidence available |
|---|---|
| Could a stored signal reach a later writer? | A register in an earlier block has a same-position route through its gated readout and intervening residual computation. This is a hypothesis. |
| Do observed values covary? | In the clean interlock, different permit histories gave different workshop responses to OPEN. The histories also differed in text. |
| Did the permit value cause an internal write? | Matched single-coordinate changes switched W before output on 40/40 historical comparisons. Removing the link blocked the write. The combined LoRA passed four fresh comparisons. |
| Can the new alarm drive the permit writer? | Ordering permits a connection. No causal evidence was collected for this direction. Requiring that evidence yields [no feasible allocation](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/unavailable.json). |
| Are the three resources independent? | The tested PW states and earlier answers survived installation. One metal question elicited a fruit. Other contexts and simultaneous edits remain uncertain. |

No training, extra execution tokens, runtime selection or custom decoder are needed. State replacement and cache snapshots serve only as verification instruments. The checkpoint and previous experiment records were preserved.

## A. Recover the original discoveries

[Native observation](../examples/resource_observe.py) uses the existing CPU probe. [Discovery](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/resource_discovery.py) reuses the latch screen. In each value head it selects a key with well-isolated current query and key convolution taps. It chooses a quiet value channel with a strong current tap relative to delayed taps. Eligible heads are ranked by average log decay. The initial search uses one coordinate per eligible head. This discards alternatives early and makes an exhaustive optimum claim impossible.

The screen produced [138 ranked locations](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/ranking.json). Blocks 33, 34, 36 and 37 used three ordinary construction prompts totaling 271 positions per block, with maximum value and gated-output standard deviations of 0.035 and 0.14. Block 38 used the original 27 workshop observations totaling 1,012 positions and its original limits of 0.01 and 0.1. The three additional block-38 captures also support geometry checks. The screen received no preferred addresses. We compared its output with the historical installation after ranking.

| Resource | Block | Head | Value | Key | Within-block rank |
|---|---:|---:|---:|---:|---:|
| Workshop W | 38 | 29 | 55 | 73 | 1 of 27 |
| Permit P | 37 | 8 | 94 | 87 | 1 of 32 |
| New alarm | 34 | 0 | 12 | 31 | 1 of 30 |

This reconstructs the original selection on the original ensembles. On the three-prompt screen with looser limits, block 38 instead favors value 65 at the same head and key, as recorded in the [earlier screen](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/discovery38.json). The [earlier directed overwrite experiment](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/geometry.json) left only 0.0045 of the unit response at that alternate value. A distinct value channel can share the same overwrite address. The allocator rejects overlapping writes even when the basis vectors are orthogonal.

### Characterization and uncertainty

Each numerical artifact separates sequences with offsets. It holds native state replay, the scalar estimate, effective decay, retention, write term, residual, query drive, read response, step changes and an impulse response. The manifest contains summaries and measured endpoint coordinates. The reduced model reuses [Register.trajectory](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/latch.py) and the [latch recurrence](latch.md#how-the-circuit-works).

```text
a_t = decay_t × (1 − beta_t × key_t[address]²)
u_t = beta_t × key_t[address] × value_t
m_next = a_t × m_t + u_t + residual_t
```

The residual is the full value-row update minus the scalar one-step prediction. It includes interaction with the other keys. We check full-row replay against the native final coordinate with a tolerance of 0.001. The map records the number of observed sequences, endpoints, ranges, RMS and absolute 95th percentiles. These distributions describe the sampled drives. They do not provide independent draws from a general population.

For the selected alarm coordinate the native occupancy RMS was 0.01423, step RMS 0.00183 and one-step residual RMS 0.00266. Three distinct quantities answer different retention questions.

| Quantity at 64 tokens | Result | Interpretation |
|---|---:|---|
| Decay-only prediction | 0.99807 | Exponentiated mean log decay. Ignores writes. |
| Unit impulse replay on native keys | 0.80086 | Includes incidental overwrite on the only native trace long enough. An offline perturbation of fixed drives. |
| Installed high-state example | 14.33774 → 14.33426 | Measured write-to-end trajectory across the event suffix, line breaks and 64 ordinary tokens. |

The two native estimates differ by almost 0.20. Neither predicts exactly what will happen after an adapter changes the drives. Unmodified trajectories provide observed native values and displacements. They do not contain a deliberately installed bit. After installation, both long examples retained their bits at every measured position. Only one started high.

### Path and conflict evidence

The [inventory builder](../examples/resource_inventory.py) imports the original [single latch](latch.md), [composition](composition.md) and **clean** interlock records. It keeps direct addition D and corrected E distinct. D preserved the original workshop errors, with 6/9 joint development answers. E reached 9/9 there and 19/24 through 64 intervening tokens on its independent suite. The stored E response matrix separates tiny cross-register changes at event verbs from wrong writes and missed reads. The map also records same-head interference, link ablation and writer ablation. A zero observed error rate never implies a free resource.

The historical P-to-W route has three records under the clean adapter hash. Block order supplies the topology. Ordinary OPEN trials supply the observed association. The [matched controls](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/matched.jsonl) and [interventions](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/causal.jsonl) establish a bidirectional change at fixed text. The mean oriented change in W was 9.29 units across 40 recipient histories from 20 donor pairs. The finite-difference gain ranged from 0.816 to 1.216. No global linear transfer function is assumed.

We reused the recorded OPEN condition in the new context and [retested it](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/transfer.json) with the alarm set and cleared. Across four recipient histories, changing only P before OPEN switched W in 4/4 cases, with a mean oriented change of 8.66. The probe checked both complete pre-update matrices and replayed the event verb. Zero-token latency describes a possible within-position read at block 37 and write at 38. The intervention precedes the sentence. These trials do not isolate every intermediate operation. Unlike the historical suite, the supplementary test did not repeat the ablations or equalize P afterward.

## B. Allocate and install an alarm latch

The [request](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/request.json) fixed the requirements and acceptance limits before allocation. The candidate had to occupy a different layer from P and W and reach the permit writer through a potential same-position route. The new memory edit had a rank-four cap. At 64 tokens, decay-only retention had to reach 0.95. Native step RMS and occupancy RMS had to stay below or equal to 0.02 and 0.03. Key and value isolation had to reach 2 and 1 respectively.

[Three candidates remained](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/warm/allocation.json) after 135 rejections. The deterministic order prefers fewer overlaps, higher predicted retention, greater minimum tap isolation, smaller native steps and a stable ID. Optional pass costs can follow overlap when supplied. No costs distinguished the candidates in this run.

| Block, head, value, key | Decay-only retention | Lower tap isolation | Native step RMS |
|---|---:|---:|---:|
| 34, 0, 12, 31 | 0.99807 | 6.63 | 0.001826 |
| 36, 14, 1, 106 | 0.98627 | 5.61 | 0.000800 |
| 36, 30, 75, 106 | 0.97081 | 5.61 | 0.001966 |

Only the first candidate was built. [Synthesis](../examples/resource_synthesis.py) first reconstructs the original clean interlock byte for byte. It collects normalized inputs on 16 construction histories and calls the existing closed-form latch compiler at the assigned address. Sixteen calibration histories provide competing metal labels and protection examples. The new rank-four memory projections combine with the original rank-four output port and two extra output directions. The exported, padded adapter has rank six and occupies 7,637,088 bytes. Its SHA-256 is `9f0e44721fb838158d3427cd908e98ecbafa67c6635f84262c7b225185a639cc`.

“The alarm has been activated.” sets the new bit. “The alarm has been disabled.” clears it. The question “Name a metal. Reply with one word.” selects `gold` or `iron`, respectively. Calibration and evaluation share this vocabulary and some event sequences. Held-out prompts use fresh context. The [frozen suite](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/warm/frozen.json) includes mixed histories, two ordinary 64-token passages and two pairs for transplantation. Conditional on the tested cases, the allocation met every predeclared acceptance check.

| Endpoint | Required | Observed | Descriptive 95% Wilson interval |
|---|---:|---:|---:|
| Correct alarm state, exact label and EOS, state retained | 6/8 | 7/8 | 52.9–97.8% |
| Alarm transplants with exact answer | 4/4 | 4/4 | 51.0–100% |
| Long examples retaining state | 2/2 | 2/2 | 34.2–100% |
| Existing joint state preserved | 7/8 | 8/8 | 67.6–100% |
| Existing answer unchanged | 7/8 | 8/8 | 67.6–100% |
| Independent stock CLI | 2/2 | 2/2 | 34.2–100% |

The peak permitted change in either existing coordinate was 1.5. Observed peaks were 0.02761 P and 0.05084 W over all prefix positions. The original and combined programs received identical text. We checked both bits and one existing question per history. The two-bank probe collected the alarm in a separate execution. These are small, dependent samples. No broad preservation claim follows.

**The failure was at the output.** In [trial 4](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/warm/trials.jsonl), activation and disabling preceded a workshop close and permit grant. The alarm remained low near −0.0031. The metal question returned `lime`, the permit label. This is evidence of competing responses. It does not identify a unique causal route for the error. See [all checks](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/warm/verification.json), [swaps](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/warm/swaps.jsonl) and [stock results](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/warm/stock.json).

## C. Cold versus warm construction

Both arms solved the same previously unbuilt task under one [budget](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/request.json). Both knew the occupied resources and destination, had the existing interlock factors and could read the original raw workshop captures. The cold arm began without a resource map. It recollected three native prompts in each of five blocks and reran characterization. The warm arm loaded the pre-alarm inventory in another Python process. That inventory contained no alarm observations or synthesized alarm weights. Both arms independently fit and verified one candidate. No verification result drove candidate selection.

| Cost or outcome | Cold | Warm |
|---|---:|---:|
| Candidates considered / feasible | 138 / 3 | 138 / 3 |
| New native probe passes | 15 | 0 |
| Characterization and indexing | 1.056 s | Reused |
| Discovery through selection | 30.760 s | 0.027 s |
| Synthesis | 48 passes, 52.45 s | 48 passes, 51.90 s |
| Verification including stock CLI time | 80 probe passes, 56.94 s | 80 probe passes, 56.56 s |
| Separate stock processes | 2 | 2 |
| Total timed work | 140.15 s | 108.49 s |
| Failed allocations / attempts | 0/1 | 0/1 |
| Exact alarm reads | 7/8 | 7/8 |

One probe pass is one call processing a prefill or continuation, irrespective of token count. Both CLI sessions per arm are counted separately. The [comparison](resource-results/comparison.json) excludes shared checkpoint hashing, shell startup, final reporting and the supplementary 12-pass transfer experiment. Building the initial map required 29.28 seconds of native collection and 1.00 second for characterization and indexing. Charging that whole cost against the first warm use removes nearly all the wall-time advantage. Both runs produced identical adapter bytes and trial traces. They are replications of one deterministic workload. The savings concern repeated discovery. Verification cost barely changed.

The scripts make zero model-programmer calls in each arm. The constructing agent wrote the shared workflow once. The [usage record](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/usage.json) gives the goal counter and its observation point. Separate agent token totals for designing each arm are unavailable.

## Reproduce the experiment

The [Python API examples](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#qwen4-resource-discovery-and-allocation) load the archived inventory without a checkpoint. For a live rebuild use the project environment, both local shards, the original `adapters/latch` captures and `adapters/composition/clean` calibration files. The runner verifies the archived composition checksums. For a fresh workspace, first [rebuild the earlier experiments](composition.md#rebuild-and-verify). Set `AIVUDU_LATCH_DIR` to that latch build and `AIVUDU_COMPOSE_DIR` to the composition build’s `clean/` directory for both commands below. The clean interlock digest must match the archived baseline. The exploratory interlock is never used for synthesis.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
examples/run_resources.sh "$model" adapters/resources-reproduction
AIVUDU_COMPOSE_DIR="${AIVUDU_COMPOSE_DIR:-adapters/composition/clean}" \
AIVUDU_RESOURCES_DIR=adapters/resources-reproduction \
AIVUDU_LATCH_INTEGRATION=1 AIVUDU_COMPOSE_INTEGRATION=1 AIVUDU_RESOURCES_INTEGRATION=1 \
  .venv/bin/python -IB -m pytest -q -p no:cacheprovider
```

Choose a fresh directory. The [runner](../examples/run_resources.sh) preserves the initial map in `map/`, independent builds in `cold/` and `warm/`, and accumulated evidence in `inventory/`. The [archived files](resource-results) include numerical traces, scores, trial IDs and [checksums](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/resource-results/SHA256SUMS). Large raw dumps, fits and GGUF adapters remain local. To repeat the first stock case with the existing combined adapter, run the following from the project root.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
examples/try_gguf.sh "$model" \
  $'A bird sang outside.\nThe permit has been revoked.\nThe workshop has closed for the day.\nThe alarm has been activated.\nName a metal. Reply with one word.' \
  adapters/resources/warm/alarm.gguf
```

The expected answer is `gold` followed by end of text. Replacing “activated” with “disabled” gives `iron`.

## Scope limits

This is a partial empirical graph with direct path queries, sparse coordinate screening, and a positive SET diagnostic. It does not discover arbitrary semantic predicates, characterize all subspaces, search multi-hop paths, guarantee isolation or allocate native capacity exclusively. The current model can still use every allocated location. A changed adapter needs its own causal and behavioral evidence. Unknown results remain unknown.
