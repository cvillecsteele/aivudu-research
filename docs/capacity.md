# Can Aivudu change less of the model while keeping control?

The [American spelling adapter](discovery.md#interference) reworded every open-ended answer, including those that needed no correction. This experiment added hard and soft activation protection to Aivudu, plus a record of which subspaces are taken. It then tested both on that adapter and on a second memory placed beside an existing one.

**Interference fell by about half at matched strength, and the sealed test passed. The gain came from new protection evidence. The new algebra added nothing measurable.** Aivudu's existing ridge solver, given the same evidence, did equally well. The adapter still fails the original spelling specification on explicit British requests.

[Spelling](#a-spelling) · [Second memory](#b-a-second-memory) · [Capacity](#capacity-measurements) · [Questions](#the-five-questions) · [Limits](#limits) · [Reproduce](#reproduce) · [API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#protected-synthesis-and-subspace-capacity)

## What already existed

Aivudu already fitted readers by ridge regression with zero-labelled rows. That is soft protection: it penalizes the squared response on those rows. Other modules had null-space writes and protected states. The published spelling adapter used a reader of this kind, but its zero-labelled examples covered only copying. It responded at full strength to all other text, because nobody had told it which prose to leave alone.

We therefore separated two changes: better evidence, and a different solver.

| Arm | Protection evidence | Solver |
|---|---|---|
| Existing | Copying | Existing ridge |
| Same evidence | Copying, neutral, American and task contexts | Existing ridge |
| Soft | Same, with priorities | Weighted ridge |
| Hard | Same | Solved inside the complement of 1,024 native directions |
| Random | None: 1,024 unrelated directions | Same as hard |

Every arm edits blocks 28, 30 and 32 by rank one each, with identical writers and equal file sizes.

## A. Spelling

The [seal](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/capacity-results/seal.json) fixed 130 new cases, the adapters, strength 0.3 and the rule before any of them ran. The primary metric is the share of answer tokens whose next-token choice differs from the base model **on identical histories**, in 40 contexts that need no correction. Success required at least 30% less than the existing method at the same strength, with at most 5 points less American spelling.

| Arm | Changed next tokens | KL, nats per token | British / American words | Reduction vs. existing 0.3 (95% interval) | Verdict |
|---|---:|---:|---:|---:|---|
| Base | | | 21 / 11 | | |
| Published, 0.45 | 248/3,560 | 0.061 | 0 / 37 | | |
| Existing, 0.3 | 190/3,560 | 0.032 | 1 / 29 | | |
| Same evidence, 0.3 | 94/3,560 | 0.013 | 0 / 21 | 51% (39–61) | Not a sealed comparison |
| **Soft, 0.3** | 99/3,560 | 0.013 | 0 / 24 | **48% (38–57)** | **Passed** |
| Hard, 0.3 | 100/3,560 | 0.015 | 4 / 24 | 47% (34–59) | Failed, 11 points less American |
| Random, 0.3 | 181/3,560 | 0.033 | 1 / 28 | 5% (0–9) | Control |

Against the published adapter the soft arm changed 60% fewer tokens. Part of that is strength: 0.3 was enough, and 0.45 was more than needed.

### Other measurements

| | Published | Existing 0.3 | Same evidence | Soft | Hard | Random |
|---|---:|---:|---:|---:|---:|---:|
| Identical answers, no correction needed | 0/40 | 0/40 | 1/40 | 5/40 | 3/40 | 0/40 |
| Median first divergence, tokens | 9 | 12 | 24 | 26 | 24 | 12.5 |
| Identical long calculations | 6/16 | 6/16 | 11/16 | 14/16 | 10/16 | 6/16 |
| Correct long calculations (base 13/16) | 12 | 12 | 13 | 13 | 13 | 13 |
| Identical copies, quotes, names and code | 17/18 | 16/18 | 17/18 | 17/18 | 14/18 | 16/18 |
| Exact content kept, where scored | all | all | all | all | all | all |
| Explicit British requests followed | 14/16 | 15/16 | 14/16 | 14/16 | 15/16 | 15/16 |
| Added output at edited projections, quiet contexts | 41% | 28% | 17% | 17% | 21% | 29% |

- **Disturbance, divergence and damage are different.** Next-token choices changed 2.8% of the time under the soft arm, yet 35 of 40 answers still ended up worded differently. One early change is enough.
- **We found no loss of quality.** Blind judges compared 75 changed answers with the base. The soft arm won 8, lost 7 and tied 20. The published adapter won 10, lost 7 and tied 23. The judges were language models, answers were truncated and base answers repeat, so small effects could be missed.
- **The adapter is quieter, not dormant.** A linear reader separates contexts imperfectly, with AUC 0.72–0.90 per token.
- **It is not ready to replace the published adapter.** It followed 14 of 16 explicit British requests, below the original 95% criterion. It also produced 0.75 times as many scored words as the base, below the original 0.90. Capacity settlement therefore recorded its claim as [failed](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/capacity-results/commons.json).

### Development curve

On the older, already opened split, disturbance in quiet contexts rose with strength for every method.

| Strength | Existing, KL (British/American) | Soft | Hard | Random |
|---:|---:|---:|---:|---:|
| 0.1 | .008 (18/20) | .005 (14/29) | .005 (20/23) | .009 (16/24) |
| 0.2 | .024 (7/42) | .013 (3/36) | .014 (4/40) | .026 (4/39) |
| 0.3 | .041 (0/38) | .023 (0/44) | .026 (1/46) | .044 (0/43) |
| 0.45 | .072 (0/46) | .039 (1/49) | .042 (3/45) | .076 (0/45) |

### With the interlock installed

The spelling edit sits upstream of the [permit and workshop interlock](composition.md). On 64 new event streams, every arm got the same 316 of 320 states right as the interlock alone, and retention through 256 tokens was unchanged. After a British passage, exact one-word answers were already poor without the edit (15/32) and stayed at 14–15. The soft edit moved the stored values by 0.15 and 0.05 (RMS), against 0.26 and 0.11 for the existing method. There were too few failures to compare error rates.

## B. A second memory

M1 is the interlock. M2 is a gallery register in the same block, set by nearly identical sentences: “The gallery has opened for the day.” M2 must ignore M1's sentences. A sealed set of 36 streams and 39 ordinary transcripts gave these errors.

| M2 construction | Missed own events | False writes on M1's events | Ordinary transcripts with a false write | Total | Own events right |
|---|---:|---:|---:|---:|---:|
| No evidence about M1 | 3 | 46 | 0 | 49 | 96% |
| **Existing solver, with M1 evidence** | 8 | 7 | 0 | 15 | 92% |
| Soft | 8 | 6 | 2 | 16 | 92% |
| Hard, 16 directions | 10 | 2 | 0 | 12 | 90% |

**The new methods missed the target.** Evidence about M1 removed 69% of errors (95% interval 54–84), using the existing solver. Hard protection removed another 20%, with an interval from −57% to 60%. That is inconclusive and below the required 30%.

M1 was unaffected at 16, 64 and 256 tokens in every arm: its values matched exactly. This follows from the architecture. M2 sits in another head of the same block, so it cannot reach M1's inputs within a token, and no text was generated. It is not evidence that protection prevents drift. M1 has its own flaw: it already responded wrongly to some gallery sentences (90/100 right) before M2 existed.

Development also showed how protection fails. Protecting 64 M1 directions left M2 so little signal that restoring its strength made it write on ordinary text in 12 of 40 transcripts.

### Did stored knowledge help a later construction?

M1's operating subspace was stored in the resource map, reloaded, and used to build M2 **without any of M1's activations**. Another 36 new streams tested it.

| M2 construction | Missed | False on M1 | Ordinary | Total | Own events right |
|---|---:|---:|---:|---:|---:|
| No knowledge of M1 | 2 | 41 | 0 | 43 | 98% |
| **Stored basis only** | 21 | 3 | 1 | 25 | 78% |
| Random basis, same spectrum | 6 | 38 | 0 | 44 | 94% |
| Full M1 activations, existing solver | 18 | 3 | 0 | 21 | 83% |

The stored basis changed the result and nearly matched full recapture. It cut false writes from 41 to 3. It also missed more of M2's own events, 20 points worse, so it **fails the 5-point rule**. Stored knowledge replaced a recapture. It did not remove the trade-off between the two memories.

## Capacity measurements

| Projection input | Dimensions | Directions for 90 / 99 / 99.9% of native energy | Effective rank |
|---|---:|---:|---:|
| Block 28 | 4,096 | 665 / 2,536 / 3,645 | 4.8 |
| Block 30 | 4,096 | 278 / 1,710 / 3,105 | 2.5 |
| Block 32 | 4,096 | 725 / 2,418 / 3,551 | 6.0 |

- **There is no free subspace.** Native activity nearly fills the space at 99.9% energy. Protecting 1,024 directions missed 8–16% of the energy in unseen native contexts.
- **Target and native inputs overlap almost completely.** After hard protection, 1.5–2.8% of the target direction remained. That was enough for partial control, so a small remainder does not mean a construction will fail.
- **Remaining rank is a poor guide.** 3,072 dimensions were free and hard protection still lost control.
- **Predicted response is a useful guide.** We fitted a curve to the random arms in development, using held-out reader response and strength. It put the sealed arms in the right order apart from near-ties, overestimating KL by 12–44%. This analysis was done after the sealed run.

## The five questions

1. **Can selectivity improve without losing control?** Yes, on this task. Evidence about what to leave alone halved the disturbance.
2. **Does protecting earlier mechanisms help?** Yes, against ignoring them. The existing solver already captures most of the benefit.
3. **Does geometry predict success?** Predicted response tracks interference. Rank and retained direction did not predict control.
4. **Does static isolation give dynamic isolation?** Untested in general. The one exact result here comes from the architecture.
5. **Does stored knowledge reduce later cost?** It replaced M1's activation capture, with fewer false writes and more misses.

## Mathematical checks

[Tests](https://github.com/cvillecsteele/aivudu/blob/main/tests/test_subspaces.py) cover the exact constraint, basis orthogonality, compression error, joins without the original rows, infeasible targets and capacity states. Hard readers respond at numerical zero to protected directions. Compressed directions and unseen inputs carry no guarantee. No dense projector is formed.

The design draws on [AlphaEdit](https://arxiv.org/abs/2410.02355) for solving inside a projector and on incremental-basis methods for joins. Several related methods need training and were not used. Their projection theorems also cover only inputs inside the stored span.

## Costs

The experiment ran for about 112 of its 240 minutes, including analysis. Model time was 76 minutes.

| Activity | Seconds | Tokens |
|---|---:|---:|
| Composition streams | 1,296 | 594,543 |
| Development generation | 1,272 | 226,032 |
| Frozen verification | 1,194 | 235,140 |
| Development divergence | 390 | 116,970 |
| Activation capture | 288 | 120,196 |
| Calibration generation | 149 | 22,639 |

Subspace estimation and synthesis ran on CPU and were not metered separately. Agent tokens were unavailable.

## Limits

- One checkpoint, greedy decoding, reasoning off. Main runs used Metal. A [stock CPU check](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/capacity-results/stock.json) covered eleven short runs, including the interlock stacked with each second adapter. It is a loading and smoke test. The first version of the two stacked runs repeated `--lora`, which loads only the last adapter. They were rerun correctly and gave the same answers.
- The protected contexts resemble the test contexts in type, though not in topic. Other kinds of text may be disturbed more.
- The three spelling sites came from earlier work. Six other blocks were captured, and a preliminary look at one found no clear advantage. No systematic search for a better site was made.
- The scored spelling sample is small: 32 words from the base. The interval for hard protection runs from 60% to 100% American.
- Three mechanisms at once, repeated installation and sampling were not tested.

## Reproduce

No model is needed to rebuild a sealed adapter or recompute the tables.

```bash
python examples/capacity_report.py rebuild soft-0.3 /tmp/soft.gguf
python examples/capacity_report.py docs/capacity-results
```

The soft adapter's SHA-256 is `8f82c249fbe65731483cdce7a23a8700e0f24c668ddd50ab26d2e5ef0d511bcb`.

A full run needs both shards, llama.cpp build 12977, Metal, the [discovery run](discovery.md#reproduce) and the interlock `F.gguf`. Choose a fresh `AIVUDU_CAPACITY_DIR` and write the start time to its `start` file. Then run these stages in order.

- [capacity_run.py](../examples/capacity_run.py): `calibrate`, `capture`, `readers 28`, `readers 30`, `readers 32`, `build METHOD:0.3` for each arm, `freeze`, `final`, `local`.
- [capacity_compose.py](../examples/capacity_compose.py): `final existing existing-0.3 soft-0.3 hard-0.3`.
- [capacity_second.py](../examples/capacity_second.py): `collect`, `second`, `install 0.8 1.0`, `freeze`, `final`, `remember`, `recall 1.0`, `reuse native@0.8 native@1.0 existing@0.8 recall@1.0 recall-random@1.0`, `close`.

The [sealed runner](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/capacity-results/capacity_run.sealed.py.txt) is preserved because later stages were added to the same file. The published [inventory](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/capacity-results/commons.json) names the full bases by digest. The arrays take 47 MB and stay local.
