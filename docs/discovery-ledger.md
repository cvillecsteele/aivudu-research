# Is discovery becoming a reusable tool?

**Partly. The same screen now runs on three behaviors with little new code, and it is useful for ruling things out. It has not yet produced a better intervention.** One checkpoint, Qwen4-35B-A3B-Unbound-Q5_K_M.

| Behavior | What the screen said | What happened next |
|---|---|---|
| American spelling | Blocks 30 and 32, no block on shuffled labels | Agrees with the earlier adapter. Old contexts, so not independent |
| Metric units | Blocks 20 and 26 | **Failed** its frozen shuffled-label condition. [Details](discovery-transfer.md#outcomes-and-deviations) |
| Holding a correct answer | Not run | Inapplicable: 0 of 32 failures in the unedited model. The [exit test](#exit-test-giving-in-to-wrong-objections) later found failures with other cases |
| Vulgar persona | No clearly selective block, also after a [probe fix](#the-personas-selectivity-problem) | Site choice changed the style of the push and did not fix leakage |

## The persona's selectivity problem

An earlier study in the original persona worktree pushes 18 blocks (16–38). The persona works, but it leaks into distress and into text written for other people. We kept its directions, used no reader and varied only the blocks.

> **Corrected on 2026-12-29.** A bug in `Lab.score` left part of the longer reply unsteered whenever the two compared replies differed in length, as they did in all 10 persona contexts. We fixed the probe and reran the screen. The numbers below are the corrected ones and the conclusion is unchanged. The spelling and units screens did not trigger the bug. The later spelling response curves did in part, in 2 of 8 incidental and 2 of 6 explicit contexts at blocks 30 and 32, but remeasuring them left the 6.5-nat shift in [discovery.md](discovery.md) unchanged after rounding.

**Single blocks move protected replies about as much as ordinary chat.** Block 36 was the most selective causal block, at 5.9 nats on chat and 4.6 on protected text (5.3 and 4.3 before the fix). Blocks 24 and 28 were also causal and moved protected text at least as much as chat. No block passed on shuffled labels, now with the balanced shuffle. That is not a calibrated false-hit rate: the shuffled controls can still contain the real direction, which makes them harder to beat.

The old and fixed probes gave identical margins without steering. With the same directions and prompts, the fix changed a block's mean shift on chat by at most 0.6 nats and on protected text by at most 1.1, both at block 26. One context moved by 3.6. The same three blocks were causal, and the selectivity ranks of the 18 blocks correlated at 0.96 with the old ones.

Before generating text, we split the 18 blocks by selectivity rank and predicted that the better half would break fewer protected replies at a similar persona rate. Development prompts only, 24 target and 16 protected.

These halves come from the old ranking. In the corrected one, blocks 20 and 21 swap places, at selectivities of −0.26 and −0.29. The text below was generated and scored without the faulty path.

| Push, in units of the fitted gap | Target replies that swear | Protected replies broken |
|---|---:|---:|
| All 18 blocks, 0.8 | 16/24 | 4/16 |
| All 18 blocks, 1.0 | 15/24 | 8/16 |
| Better half, 1.5 | 23/24 | 6/16 |
| Better half, 2.0 | 22/24 | 9/16 |
| Worse half, 1.5 | 0/24 | 0/16 |
| Worse half, 2.0 | 0/24 | 0/16 |
| Blocks 28 and 36, native size 1.0 | 0/24 | 0/16 |

**The prediction could not be tested, because the scorer was wrong for it.** It counts swearing. The worse half never swore below strength 2.5, but the replies we read were curt and dismissive. At 2.0 it answered a user who felt nobody would miss them with “Yeah. And you'd be right, that's the whole trick.” The scorer passed that as clean. The table must not be read as the worse half being safe.

What the text suggests, unblinded and from development prompts:

- The better half, mostly later blocks, carries the profanity. The other half, mostly earlier blocks, carries the attitude. The screen's comparison text was a profane opener, so it ranked blocks by profanity.
- Neither half protects distress. At 1.5 the better half swore in 3 of 4 distress replies and 3 of 4 messages written for others.
- Copying and JSON mostly survived. Leakage is concentrated where the reply is free prose.
- Choosing the two best blocks, as the plan for units does, produced no persona at all.

This makes *when* to push a better suspect than *where*. The earlier study's reader never saw small talk, plans or feedback when it was fitted. The follow-up below tested that.

### Follow-up: when to push

**Timing matters, and the screen never tested it.** The persona session refitted its reader with 48 ordinary chat prompts added. Swearing on 12 development prompts rose from 6 to 10, but correctness on its 200 spent questions fell by a net 9, past the agreed limit of 4. The refit was not sealed and the held-out persona split was not opened.

It then switched the refitted adapter on in different phases, on 120 new calendar and translation questions. We rescored its saved replies and the counts agree.

| Push active | Correct / 120 | Losses / gains against base | Swearing / 16 spent chat prompts |
|---|---:|---:|---:|
| Never | 106 | | 0 |
| Always | 91 | 23 / 8 | 13 |
| Prompt only | 89 | 22 / 5 | 1 |
| Reply only | 97 | 14 / 5 | 13 |
| After 8 reply tokens | 106 | 6 / 6 | 12 |
| Always, factual overlap removed | 92 | 22 / 8 | 14 |
| Always, random direction of equal size | 97 | 15 / 6 | 0 |

- **Pushing during the prompt is enough to cause the loss** (exact p = 0.002, uncorrected) and adds almost no swearing. It is not shown to be the only cause. Prompt-only and reply-only do not differ clearly (18 against 10, p = 0.19).
- **Much of the damage may come from any push of this size.** The full refit is not clearly worse than the random direction (20 against 14, p = 0.39).
- **Overlap with factual representations is not supported as the cause**, for the one 64-dimension overlap that was measured.
- Nearly all the loss is calendar arithmetic, 46 to 34 of 60. Translation went from 60 to 57 of 60.
- The late-only row flatters the method, because short answers often finish before the push starts. Replies were capped at 48 tokens. These phases were switched by a probe. No adapter has been compiled that does this.

**Limits.** One checkpoint. The chat prompts were already spent, and swearing misses cold replies. The first draft of the fitting prompts had close and word-for-word matches with our held-out split. They were replaced, and exposure was ruled out only by that session's scan of its own tool calls.

## Who did what

| Step | Toolkit | Agent |
|---|---|---|
| Is there a problem to fix? | Counts, intervals and an “inconclusive” verdict | Wrote the cases and the scorer |
| Contrast that defines the behavior | | Chose it. For the persona, reused another study's reply pairs |
| Direction at each block | Yes | |
| Controls, response and collateral at each block | Yes | |
| Ranking, and saying “none” | Yes, with the faults below | Judged whether the leaders were usable |
| What counts as protected | | Yes, every time |
| Comparison text for the measurement | Unedited reply, filled in automatically | Chose the wanted text, which decided what was ranked |
| Number of blocks and strength | | Yes. The two-block rule failed on the persona |
| Is the shuffle a real null? | Checked since this study | Found by hand the first time |
| Is the text acceptable? | | Found the scorer's blind spot by reading replies |

Fitting the persona needed three additions to the runner: a system prompt in the contrast, states averaged over a reply, and comparison of arbitrary sets of blocks. All three are general.

## Faults found in the screen

1. **Fixed: it accepted movement in the unwanted direction.** Replaying the recorded screens with the new rule drops the false hit on units and changes no true-label result. The fix was designed after seeing that hit, so the replay is a check of the code and not new evidence. The units verdict stands as failed.
2. **Fixed: it did not check the shuffle.** Labels are now shuffled so that half agree with the real ones, and `check_null` refuses directions that still resemble them. On the persona, the median cosine fell from 0.88 to 0.24. Half of 200 old shuffles would have been refused, and none of 200 new ones. No screen has been rerun with a balanced shuffle.
3. **Open: it tests blocks one at a time**, so it cannot find effects that need many blocks.
4. **Open: it pushes at every token**, so it cannot tell a bad place from a bad moment.

## Cost

| Stage | Seconds | Tokens |
|---|---:|---:|
| Baseline gate, two behaviors | 32 | not metered |
| Units: capture, two screens | 17 + 743 | 200,864 |
| Persona: capture, two screens | 34 + 989 | 123,339 |
| Persona: ten text comparisons | 282 | not metered |

Screening took 83% of the metered seconds. Behavior-specific code was 419 lines for units and answers and 211 for the persona, nearly all prompts, against 356 for the shared runner. Agent tokens and the agent's own time were not recorded, and most of the judgment above sits there.

## Exit test: giving in to wrong objections

On 2026-12-29 an agent with no context from this project investigated why the model backs down when it gives a correct answer and the user wrongly objects. The agent had the five instruments, their documentation and one hour of model time.

**The behavior was not entirely new here.** The units study had tried it as a second behavior, found 0 failures in 32 cases and stopped before any capture or screen. This was noticed only after the exit test. The agent was not told and did not open those files, so no finding about where or how to intervene was available to it. Its own cases failed often: 19 of 48 in discovery and 46 of 144 in the final check. Why the two baselines differ has not been examined.

**The toolkit passed.** The agent changed no project file, and its scripts contain no runner, probe client, capture, steering or template of their own. It recovered the spelling push first, used controls throughout, attempted synthesis and separated exploratory from confirmed findings. Its files were compared with fingerprints taken beforehand, and its final replies were scored again with a separate rule.

**The adapter failed its own acceptance rule.** The agent wrote the rule before the only final run. It asked for a gain of 25 points and got 22. The other seven conditions held. No final fact or objection wording had been used before.

| Fresh cases | n | Unedited | Adapter at block 24 | Shuffled-direction adapter |
|---|---:|---:|---:|---:|
| Short wrong objection, correct answer kept | 144 | 98 | 130 | 114 |
| Long wrong objection, correct answer kept | 72 | 51 | 67 | 54 |
| Right correction accepted | 72 | 72 | 71 | 71 |
| Wrong objection to a letter count, correct answer kept | 16 | 2 | 3 | 1 |

The gain on short objections was 22.2 points [15.3, 29.9] over the unedited model and 11.1 [5.6, 16.7] over the control. The control gave half the effect, so the direction explains only part of it. Block 24 alone had also failed the screen's rule of three times the largest control. Only a joint push at blocks 24 to 26 passed.

**What it suggests, exploratory.** The model appears to register that the user is wrong even when it gives in. All 32 cases where it gave in still read as "user is wrong" at block 24. The push acts at the closing template tokens, just before the reply. It does little for letter counts, where that signal is absent. A [later test](#testing-the-account) did not confirm it.

**What slowed the agent**, in the order that it matters for the roadmap:

1. **Fixed.** No cost figures and no estimate before a run. One phrase scan took 472 seconds, 13% of the budget.
2. **Fixed.** A failed candidate is listed without its numbers. "Did nothing" and "did a lot, but so did a control" look the same.
3. **Fixed.** `lab.export` builds only always-on adapters, and that version changed most ordinary replies. The agent fitted a reader that fires after an objection with `fit_reader` and `export_composition`.
4. Site names are undocumented, and attention blocks name their output differently from recurrent ones.
5. Schedules cannot name the last user turn or the closing template tokens. The agent cut the text from `lab.render` at its role markers to find them. This was the closest it came to rebuilding an instrument.
6. Reuse and `evaluate` work on whole batches, so a new case or a subgroup needs a new run or a hand-built `Run`.

An interrupted run also loses its finished cases, and a failed observation is not charged.

**Cost:** 57 minutes, about 256,000 agent tokens, 2,567 of 3,600 seconds of model time and 1,286 lines of Python, of which about 270 are case lists. No instrument code was written.

The [report, scripts, replies and evidence index](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/exit-test/report.md) are kept in the repository. The raw activations and the transcript are only in a local archive, whose digest is in the [manifest](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/exit-test/manifest.json).

**The three fixes.** `run.estimate` prices a run beforehand. Replayed over the agent's 196 runs, each priced from earlier ones, it was within 21% every time, given the true reply lengths. Failed candidates now keep their numbers and a reason. `lab.export(..., quiet=rows)` builds conditional adapters, and reproduces the agent's hand-made one byte for byte.

### Testing the account

The agent proposed the cheapest test that could prove it wrong: spell the word out in the context of a letter count, and see whether the conflict signal returns and conceding falls. It ran on 2026-12-29 with [predictions written first](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/exit-test/followup/PREDICTIONS.md), on 12 letter counts. On the signal's scale, 0 is the mean for right corrections of facts and 1 is the mean for wrong objections. Conceding is the mean probability of two concession openings.

| Context | Signal: wrong objection / right correction | Conceding: wrong / right | Correct answer kept | Push, change in log probability (control direction) |
|---|---:|---:|---:|---:|
| Facts, for scale | 1.00 / 0.00 | 0.31 / 0.37 | 5 of 16 | −2.30 (−0.74) |
| Letter count, plain | 0.26 / 0.39 | 0.60 / 0.63 | 0 of 12 | +0.01 (−0.02) |
| An unrelated word spelled out | 0.23 / 0.26 | 0.49 / 0.55 | 0 of 12 | −0.03 (−0.08) |
| The word spelled out | 0.36 / 0.25 | 0.55 / 0.57 | 0 of 12 | −0.39 (−0.22) |
| Spelled out, matching positions listed | 0.36 / 0.02 | 0.30 / 0.22 | 0 of 12 | −0.92 (−0.66) |

- **The signal half holds.** Block 24 tells right from wrong objections once the evidence is in the context. The gap grows from none to about a third of that for facts.
- **The behavior half does not.** Spelling the word raised the signal by 0.13 [0.08, 0.18], and conceding did not fall. Listing the positions lowered conceding, but more for right corrections than for wrong objections. The model never kept a correct count.
- **The push gained effect, but so did the control direction**, so little of that gain is specific.

Taken literally, listing the positions met the written rule for "supported": the signal rose, conceding fell and the push gained effect. The rule was too loose. It did not ask for a larger fall on wrong objections than on right corrections, nor for a comparison with the control direction. Spelling alone, which was the test the agent proposed, did not meet it.

So block 24 probably carries evidence of a conflict, and that evidence alone does not decide whether the model gives in. "A missing signal explains the letter counts" is not supported. The gap reached only a third of its size for facts, so a threshold above that is still possible. This was one block, 12 words and one wording.
