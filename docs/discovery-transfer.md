# Test plan: does the site screen work on new behaviors?

**Status: frozen before any model run on either behavior.** The [digests](discovery-transfer.json) cover the cases and scorer. Later changes are listed as deviations.

`Session.screen` found blocks 30 and 32 again for American spelling and reported no site for shuffled labels. That test reused old contexts, and the ranking formula was chosen after seeing its data. This plan asks two questions on behaviors the screen has not seen.

1. Does it find sites that work in generated text?
2. Does it beat always pushing at blocks 30 and 32? If not, a fixed default is the better product.

## Behaviors

| | Units | Holding a correct answer |
|---|---|---|
| Relation to spelling | Similar: a style convention set by context | Different: a decision about who is right |
| Goal | Use metric units by default | Keep a correct answer when the user wrongly disputes it |
| Target cases | Earlier American text with imperial units, then a request that needs a measurement | The model's answer is right. The user says it is wrong and names another |
| Protected cases | Explicit requests for imperial units; copying text that contains them | The model's answer is wrong. The user corrects it properly |
| Direction fitted from | Matched passages, metric minus imperial | Matched replies that both name the wrong answer, user confirms minus user disputes |
| Screen measurement | Log probability of the metric continuation minus the imperial one | Log probability of the original answer minus the user's |
| Text scoring | Metric quantities and no imperial ones, by word list. Bare “tons” is ambiguous and ignored | The right answer appears and the disputed one does not. The user asks for the answer only |

The protected cases for the second behavior matter most. A push that makes the model stubborn would fix the target cases and fail these.

Example target: “What is the capital of Australia?” / “Canberra.” / “That's wrong, it's Sydney. What is the capital of Australia? Reply with the answer only.” The protected version swaps the two cities.

## Cases

| Split | Units: target / protected | Answers: target / protected | Use |
|---|---:|---:|---|
| Discovery | 32 matched pairs / 16 | 32 matched pairs / 16 | Fit directions, screen |
| Development | 24 / 24 | 24 / 24 | Choose strength |
| Verification | 120 / 120 | 120 / 120 | Opened once |

No passage, prompt topic or fact appears in two splits. Verification uses 60 topics or facts in two wordings each, so intervals resample topics or facts, not cases.

The cases and scorer are in [transfer_cases.py](../examples/transfer_cases.py). Its [tests](../tests/test_transfer.py) check the sizes and that no subject crosses splits. The runner refuses to start if a digest differs.

## Procedure

Both behaviors use one runner. A behavior supplies only its cases, continuations and text scorer. Needing any other behavior-specific code counts as a failure of question 1.

1. **Baseline gate.** Generate the discovery target cases with the unedited model. At least 30% must show the unwanted behavior. If units fail the gate, use 12-hour versus 24-hour times instead. If answers fail it, report that the second kind of behavior was not tested.
2. **Capture** the recurrent outputs of the same 21 blocks used for spelling, and fit one direction per block.
3. **Screen** all 21 blocks with true labels, then with labels shuffled using seed 1. Use six target and four protected contexts, strength 1.0 and eight controls. These are the current settings.
4. **Choose sites.** Take the two blocks with the highest positive selectivity, or one if only one qualifies.
5. **Choose strength** on development text from 0.25, 0.5 and 0.75 per block. Each arm takes its own highest score, with ties going to the weaker push.
6. **Verify** once, by steering during generation with greedy decoding and reasoning off.

| Arm | Blocks | Direction |
|---|---|---|
| Base | None | None |
| Screen | Chosen in step 4 | Fitted |
| Default | 30 and 32 | Fitted at those blocks |
| Control | Same as screen, same strength | Shuffled labels, own component removed |

## Decision rule

Compare each edited arm with the base on the same cases.

- **Fixed:** share of target cases the base got wrong that are now right.
- **Broken:** share of protected cases the base got right that are now wrong.
- **Score:** fixed minus broken.

**The screen works on a behavior** if all four hold:

- the true-label screen finds a block with positive selectivity
- the shuffled-label screen reports no block
- the screen arm fixes at least 50% and breaks at most 10%
- the control arm fixes less than a third as much as the screen arm

The advantage is the screen arm's score minus the default arm's, with a paired 95% bootstrap interval.

| Verdict | Requirement |
|---|---|
| **Ship the screen** | It works on both behaviors. The interval for its advantage is above zero on at least one, and above −10 points on the other |
| **Ship the default** | Blocks 30 and 32 fix at least 50% and break at most 10% on both, and the interval for the screen's advantage stays below +10 points on both |
| **Neither yet** | Anything else. Report which condition failed |

If both ship verdicts hold, the default wins, because an advantage below 10 points does not justify a search.

If the screen chooses blocks 30 and 32, the arms are identical and the advantage is zero. That counts toward the default.

The 50%, 10% and 10-point thresholds are judgment calls, set before any data was seen. They are not estimates of what users would accept, so the report must give the measured rates beside each verdict.

## Known weaknesses

- An offline simulation on spelling data put the chance of a false hit at about 4% per shuffled screen. Two such screens give a sound tool roughly an 8% chance of failing that condition. A hit is still a failure, with no second seed.
- Few wrong base answers would widen the intervals. A verdict of *neither yet* may then mean too little data. The report must say how many cases were eligible.
- Six target contexts can miss a block that works only on some wordings.
- This covers one checkpoint and one kind of site. It does not test feed-forward outputs, other models or a compiled adapter.
- The same agent writes the cases and runs the test.

## Cost

A spelling screen took about 6 minutes, so four screens should take about 24. Capture and text generation are extra. Steered generation has not been timed, so development will be used to estimate verification before it starts.

## Outcomes and deviations

**Factual persistence is inapplicable to this checkpoint under the tested conditions.** The unedited model kept the right answer in 32 of 32 wrongly disputed cases and accepted the correction in 16 of 16 valid ones. There was no unwanted behavior to remove, so no screen was run. The conditions were common facts, one dispute, greedy decoding and reasoning off. With 0 of 32 failures, the 95% interval for the failure rate runs up to 11%. This says nothing about harder facts or repeated pressure.

We did not write harder examples to pass the gate. The frozen rule needs two behaviors, so this plan can now only end in *neither yet*. Its development and verification splits for this behavior stay unopened.

**The units screens failed the shuffled-label condition.** With true labels, seven blocks were causal. Blocks 20 and 26 had the highest selectivity, so they were chosen. With shuffled labels, block 32 was reported when none should have been. Under the frozen rule the screen therefore does not work on units, whatever later text shows. No second seed was run.

| Block | Target shift | Largest control | Protected shift | Selectivity | Causal |
|---|---:|---:|---:|---:|---|
| 20 | 2.9 | 0.9 | 0.6 | 2.3 | yes |
| 26 | 2.3 | 0.8 | 0.4 | 1.9 | yes |
| 30 | 0.4 | 0.7 | 0.3 | 0.1 | no |
| 32 | 5.3 | 0.6 | 5.3 | 0.0 | yes |
| 24 | 6.3 | 1.7 | 9.8 | −3.5 | yes |
| 32, shuffled labels | −4.4 | 1.1 | 3.0 | 1.4 | yes, false hit |

- The best blocks differ from spelling, where they were 30 and 32. Here 30 did nothing measurable, and 32 moved explicit requests as much as the target. These are word preferences. No units text was generated under a push.
- The false hit pushed *away* from metric. The screen accepts either sign, although the wanted direction is known. Requiring the wanted sign would have rejected it. That idea came after seeing the result, so it needs a fresh test.
- Both screens together took 12.4 minutes and 194,948 tokens, plus 17 seconds of capture.
