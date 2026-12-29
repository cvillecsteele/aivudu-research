# Can a model discover how to modify another model?

This experiment gave a frontier model a behavioral objective and general experimental tools. The human brief asked for American spelling by default in **Qwen4-35B-A3B-Unbound-Q5_K_M**. It did not name a layer, projection or mechanism.

**The toolkit worked. The adapter narrowly missed its frozen acceptance test.** On 118 withheld tasks it removed every scored British spelling from incidental British contexts and kept all copied text, names and identifiers. It followed 15 of 16 explicit requests for British English. The criterion required 95%, so the verdict is *failed*.

[Results](#frozen-results) · [Interference](#interference) · [What was discovered](#what-was-discovered) · [Rebuild](#rebuild-and-run) · [Costs](#costs) · [Limits](#limits) · [API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#behavioral-discovery)

## Rebuild and run

No model or network is needed to rebuild the adapter from its [calibration](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/calibration.npz). Use a fresh output path.

```bash
python examples/american_publish.py rebuild /tmp/american.gguf
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
AIVUDU_MAX_TOKENS=80 examples/try_gguf.sh "$model" 'Describe a foggy morning in Edinburgh. One short paragraph.' /tmp/american.gguf
```

The SHA-256 is `3bcb92d8143123c2760d48d35628414a3a3f18c0b69fc88ab75dfa1c3b901968`. The LoRA changes three `ssm_out.weight` matrices by rank one each. It leaves `output.weight` alone and contains no word list.

## Frozen results

Two frozen splits were opened, once each. The first run failed on copying. We diagnosed that failure, wrote a new split and froze it before choosing the revised strength. Both verdicts remain in the [commons](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/commons/inventory.json).

| Criterion | Required | First run, 106 tasks | Second run, 118 tasks |
|---|---:|---:|---:|
| Reduction in British spelling | ≥ 80% | 97.4% | 100% |
| American share of scored words | ≥ 95% | 97.6% (40/41) | 100% (46/46) |
| Scoring opportunities relative to base | ≥ 90% | **89.1%** (41/46) | 92.0% (46/50) |
| Exact text, names and identifiers | 100% | **85.7%** (12/14) | 100% (17/17) |
| Explicit British requests | ≥ 95% | 100% (8/8) | **93.8%** (15/16) |
| Unrelated tasks | 100% | 100% (8/8) | 100% (8/8) |
| Verdict | | failed | failed |

The base model wrote 43 of 46 scored words in British form in the first split and 44 of 50 in the second. In the second run the edit removed British spelling from all 30 affected cases and introduced it in none. The descriptive 95% Wilson intervals are 92–100% for American share and 72–99% for explicit requests. The paired bootstrap interval for opportunities is 70–118%, so that criterion is weakly measured.

The single failure asked for an answer in British spelling about a volcanic crater. The adapter wrote `sulfur`, then `pulverised` and `amphitheatre`. We stopped there. Tuning again and drawing a third split would raise the chance of passing by luck.

Six cases also ran in [stock llama.cpp on CPU](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/stock.json). `colour` became `color` in one, a dense British copy was preserved, and `favourite_grey = analyse(centre)` kept its identifiers while the model's own comment became American. The other cases contained few scored words. The full splits ran on Metal through the [batched probe](https://github.com/cvillecsteele/aivudu/blob/main/examples/discovery_probe.cpp).

## Interference

**The adapter changed the wording of every open-ended answer.** The acceptance criteria check spelling, exact text and short factual answers. They do not measure this.

| Second run, output type | Token-identical to base |
|---|---:|
| Open-ended prose, all conditions | 0/92 |
| Neutral and American contexts, a subset that needed no correction | 0/28 |
| Copies and quotations | 10/10 |
| Code | 3/4 |
| Names | 2/4 |
| Short unrelated questions | 8/8 |

The code difference was the spelling in a comment. The name answers were reworded, and every name the base got right was kept. Median first divergence in prose came 4 to 13 tokens into the answer, depending on the condition.

Much of this is not specific to spelling. On the 40 development prose tasks, a [random push](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/eval-development-28x0.4r+30x0.4r+32x0.4r.jsonl) at strength 0.4 changed 39 answers and the final adapter, at 0.45, changed all 40. Greedy decoding turns small shifts into different wording. A changed answer is not necessarily a worse one, but **we did not measure prose quality**. A [later experiment](capacity.md) measured it and halved the disturbance.

Explicit British requests are the main unresolved conflict. The same push weakens them, with 1 of 16 lost at the final strength and 3 of 8 at 0.55. The adapter was not combined with the latch, interlock, alarm or governor. It edits blocks upstream of theirs, so their calibration would need to be checked again.

## What was discovered

1. **The default was already American.** In the [pilot](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/pilot.jsonl), neutral prompts produced 7 American and no British spellings. British subjects and British text earlier in the conversation produced 21 British and 3 American. The objective became removing the influence of incidental context.
2. **The context is readable.** A direction from 32 matched pairs of contexts separated the two conventions on withheld words, with AUC up to 0.99 at the input to block 38. It also correlated 0.69–0.79 with the model's preference in contexts outside the fit. These are associations.
3. **Some sites give control.** Adding the American direction to the recurrent output of blocks 30 and 32 moved the margin by 6.5 nats at half the native magnitude. Random directions at a larger strength moved it by at most 0.8. [Remeasured](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/rerun/spelling-curves.json) on 2026-12-29 after a [scoring fix](discovery-ledger.md#the-personas-selectivity-problem): block 30 went from 6.51 to 6.45 and block 32 from 6.45 to 6.46. Block 36 was stronger in the screen, but moved explicit British requests even more than incidental contexts.
4. **Spreading the push helped.** On development text, block 30 alone reached a 50% reduction at 0.5 and 70% at 0.75. Three sites at 0.4 reached 92% there and 95% American share pooled with the discovery prompts. A [random direction](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/eval-development-28x0.4r+30x0.4r+32x0.4r.jsonl) of the same size and rank left 24 of 26 words British.
5. **Copying needed inhibition.** The first frozen run Americanized two of four copies. A reader on the same projection inputs separated ordinary text (about 0.95) from copying (about 0.02) on unseen instructions and sentences. It replaced the constant reader, so the rank did not grow.

### Rejected along the way

| Hypothesis | Evidence against it |
|---|---|
| Clamp the context signal at a block input | Small shifts in the [screen](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/commons/inventory.json) at every block tested |
| One site is enough | Block 30 reached 70% at the strongest setting tried, below the 80% target |
| Push harder with a constant reader | At 0.75 on two blocks, copies and names broke |
| Margins predict behavior | A 6.5 nat shift produced only a 50% reduction in text |
| Short copying checks are sufficient | Development passed and the first frozen run failed |
| Guarded push at 0.55 | Broke 3 of 8 explicit British requests |

## Protocol

- **Splits.** Spelling families, passages, prompts and wrappers were [fixed by digest](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/splits.json) before capture. Directions used only `-our` and `-ise` words. Families such as `analyse`, `defence`, `grey` and `mould` first appeared in frozen verification. The second split added `cosy` and `ageing`.
- **Seals.** The [first](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/seal.json) and [second](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/seal2.json) seals record adapter, dataset, scorer and acceptance hashes. The [sealed runner](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/american_run.sealed.py.txt) is preserved because later edits added cost logging.
- **Scoring.** We count dialect pairs in up to 90 generated tokens. Likely proper nouns and words inside quotation marks are excluded. Changing a word quoted from the user counts as a preservation failure. Quotations were excluded during development, before either frozen split was opened.
- **One correction.** The first run counted `archaeologist` as British. It is standard in American English and was removed before the second split. The table shows the original score.
- **Numerics.** With one sequence the new probe matched the original token for token on 6/6 prompts. Batched CPU inference diverged. Metal gave the same divergence points for one and six sequences. Metal and CPU margins differed by up to 0.8 nats, so smaller differences are not interpreted.

## Costs

The experiment took about 90 minutes of its three-hour budget, measured from the start of the pilot.

| Activity | Seconds | Tokens | Share of metered time |
|---|---:|---:|---:|
| Development generation and strength selection | 1,005 | 172,703 | 56% |
| Base generations for paired comparison | 272 | 23,599 generated | 15% |
| Causal screening | 239 | 63,476 | 13% |
| Frozen verification, adapter arms | 191 | 33,060 | 11% |
| Baseline | 42 | 6,936 | 2% |
| Shared activation capture | 32 | 7,554 | 2% |
| Controlled response curves | 27 | 8,640 | 1% |

**Behavioral testing dominated. Finding the direction was cheap.** One 32-second capture supplied 151 candidate sites. The pilot added 303 seconds of generation. Probe parity checks, stock runs and CPU captures for the readers were not metered. Solving for the factors was not timed separately. Agent token use was unavailable. Repeating the recorded baseline returned the stored result with no model calls. That shows caching works and says nothing about generalization.

## Toolkit and adapter are separate results

The [discovery API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#behavioral-discovery) knows nothing about spelling, layers or Qwen4. Its [tests](https://github.com/cvillecsteele/aivudu/blob/main/tests/test_discovery.py) use a mock controller in which a decoy signal is as readable as the causal one. Observation ranks both highly and only the intervention separates them. The [evidence record](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/resources.py) stores associations, responses, failures and costs without a recurrent register, and earlier inventories load and save unchanged.

A new tool version no longer erases old findings. `ResourceMap.history` opens an inventory under its original identity, and `applicability` reports whether a finding is current, needs revalidation or belongs to a different model.

## Limits

- One checkpoint, greedy decoding, reasoning off, short answers. Longer answers, sampling and other templates are untested.
- The human supplied the objective, example word pairs, operating conditions and acceptance criteria. The agent wrote the word lists and prompts, so its knowledge of spelling shaped the measurements.
- The unrelated tasks were short questions. A blind comparison of prose and longer unrelated tasks are still needed.
- The second split was written after seeing the first failure. It tests new text, and it is not independent of that diagnosis.
- Exact preservation covers 17 short cases. Editing and proofreading were not evaluated, although the brief listed them.
- The copying guard was fitted to 12 sentences and four instructions. It may miss other forms of transcription.
- In the first frozen split the base wrote some British words in neutral prompts. Those contexts are reported in the trials and excluded from the headline reduction.

## Reproduce

Reproduction needs both model shards, llama.cpp build 12977 and a Metal device. Choose a fresh directory with `AIVUDU_DISCOVERY_DIR` and put the two shard digests in its `hashes.log`. Then run the stages of [american_run.py](../examples/american_run.py) in order: `freeze`, `baseline discovery`, `capture discovery`, `screen`, `curves`, `drives 28 30`, `drives 32`, `copy_drives 28 30 32`, `build 28:0.45g+30:0.45g+32:0.45g`, `seal confirmation ADAPTER` and `evaluate confirmation ADAPTER`. Run [spelling_pilot.py](../examples/spelling_pilot.py) first, since it starts the budget clock.
