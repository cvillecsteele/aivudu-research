# Aivudu experiments

Run the commands below in the [assembled workspace](README.md#reproduce-a-study). The original project combined the toolkit, studies and evidence. This guide preserves the reproduction paths in that layout.

*A Python toolkit for engineering cognitive ecologies inside pretrained models.*

Aivudu helps an AI agent discover how to change a pretrained model’s behavior through its weights. Given a behavioral goal, the agent designs experiments and interprets the results. Aivudu provides tools to observe the model, test interventions, build low-rank adapters (LoRAs) and save evidence for the next investigation.

The Qwen4 memory examples build reversible adapters without gradient training. Once built, they run locally in stock llama.cpp. The base checkpoint stays unchanged, and the investigating agent has no role at inference time.

[Quickstart](#quickstart) · [Investigate a behavior](#investigate-a-behavior) · [Run an adapter](https://github.com/cvillecsteele/aivudu/blob/main/docs/running.md) · [Evidence and limits](#current-state) · [Examples](https://github.com/cvillecsteele/aivudu/blob/main/examples/README.md) · [API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md) · [Agent guide](AGENTS.md) · [Vision](docs/vision.md)

## Why a cognitive ecology?

In one [Qwen4 experiment](docs/composition.md#native-generation-and-intervening-prose), we gave the model a rule that a workshop could open only with a permit. We granted the permit, then asked “What is 7 times 8?” Qwen4 answered **56**, matching the unmodified model down to the last token. While generating that answer, it lost the stored permit. The next attempt to open the workshop failed.

Remembering, calculating and generating text can affect one another. We call these processes, their relationships and the conditions under which they interact a *cognitive ecology*. A process can span many parts of a model, and a single part can serve several processes. Checking the arithmetic answer alone would have missed the failure.

**Our hypothesis is that better discovery leads to more predictable interventions.** The aim is to understand enough of these interactions to design a mechanism, predict when it will work and identify what it might disrupt. The [research vision](docs/vision.md) describes how to test that hypothesis. The [evidence so far](#current-state) comes mainly from one Qwen4 checkpoint.

## Quickstart

From the checkout, use an activated Python 3.11+ environment. Install with `uv pip install -e .` or `python -m pip install -e .`. Both examples below run on CPU without a model download, GPU or network after installation.

```bash
python examples/measure_coupling.py
python examples/workshop.py
```

- **Inspect an interaction.** [Measure coupling](https://github.com/cvillecsteele/aivudu/blob/main/examples/measure_coupling.py) rescores recorded traces. Increasing one stored value increased the amount written to a second memory in all 20 histories. Expect `coupling.status` to be `verified` **and** `silent-source` to appear in `failed_controls`. Even after removing the added connection, [the model’s existing connections carried some of the signal](docs/dynamics.md#b-and-c-sampled-gain-and-coupling).
- **Build a mechanism.** [Workshop](https://github.com/cvillecsteele/aivudu/blob/main/examples/workshop.py) uses saved observations to compile the permit rule into a GGUF adapter. Its JSON should report `"matches_reference": true`. This checks the adapter bytes. Running the model requires [the checkpoint and an inference runtime](https://github.com/cvillecsteele/aivudu/blob/main/docs/running.md).

## Program a memory in Python

Give Qwen4 two bits of memory. One records whether a permit is active. The other records whether a workshop is open. **Opening the workshop requires a permit. Revoking the permit later leaves the workshop open.**

After [installing Aivudu](#quickstart), you can build the same adapter as `workshop.py` in a Python session. The bundled calibration is specific to these events on `Qwen4-35B-A3B-Unbound-Q5_K_M`. [New events need new observations](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#using-fresh-observations).

```python
from hashlib import sha256

from aivudu.composition import conditional_write
from aivudu.demos import WORKSHOP_SHA256, load_workshop

case = load_workshop()
workshop = conditional_write(
    source=case.permit,
    target=case.workshop,
    downstream=case.downstream,
    event=case.opened,
    enabled=case.permit_active,
)

adapter = case.compile(workshop)
print(len(adapter), sha256(adapter).hexdigest() == WORKSHOP_SHA256)
# 4730016 True
```

`event` marks observations of the workshop opening. `enabled` marks those with an active permit. Aivudu uses both to construct the write rule. At inference time **Qwen4 reads its own permit bit**. The SHA-256 check confirms that you rebuilt the [tested adapter](docs/composition.md) byte for byte.

**Change one line.** Set `enabled=~case.permit_active` to reverse the rule. We ran both versions in stock llama.cpp. After each permit announcement we gave Qwen4 the same text.

> The workshop has opened for the day.<br>
> Name a color. Reply with one word.

| Earlier text | Original rule | Reversed rule |
|---|---|---|
| The permit has been granted. | `blue` | `amber` |
| The permit has been revoked. | `amber` | `blue` |

The reversed rule has only these two smoke checks. Its hash differs, and the original validation results apply only to the original adapter.

Run the [complete example](https://github.com/cvillecsteele/aivudu/blob/main/examples/workshop.py) to save either version. Both builds print JSON and refuse to overwrite an existing file.

```bash
python examples/workshop.py --output workshop.gguf
python examples/workshop.py --invert --output reversed.gguf
```

See [the examples guide](https://github.com/cvillecsteele/aivudu/blob/main/examples/README.md#compile-change-one-condition-run) for the exact prompts and runtime requirements. The [causal tests](#using-one-bit-to-write-another) check whether the permit actually controls the write.

## Investigate a behavior

Suppose you want American spelling by default, even after a passage of British prose. The model should still copy a quotation exactly and honor a request for British English. In the [spelling study](docs/discovery.md), a frontier model received this goal without a proposed site or mechanism.

The unmodified model already favored American spelling on neutral prompts. The problem appeared when incidental context changed that preference. Three questions led to different design decisions.

| Question | What the agent found | Design decision |
|---|---|---|
| **Causal leverage** — Where can an edit change the behavior? | A single site shifted word probabilities but fell short on generated text. Spreading the change across three sites worked better on development prompts. | Edit the recurrent outputs of blocks 28, 30 and 32. |
| **Conditional invocation** — When and how strongly should it act? | The first adapter changed two of four copied passages. | Fit a reader that reduces the intervention during copying. |
| **Interference** — What else changes? | The revised adapter reworded all 92 open-ended replies, including ones that needed no correction. | [Give the solver examples of prose to preserve](docs/capacity.md). At matched strength this roughly halved changes to next-token choices. |

The revised adapter removed scored British spellings from all 30 affected cases in the [second held-out evaluation](docs/discovery.md#frozen-results). It honored 15 of 16 explicit British requests, below the required 95%. **It failed the specification.** The later protection experiment left that conflict unresolved.

### Run a discovery experiment

The [discovery API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#behavioral-discovery) lets you choose what to measure and which experiments to run. These examples need both shards of the tested Qwen4 checkpoint, Metal, a C++17 compiler and llama.cpp headers and libraries under `/opt/homebrew`. The second also calls `llama-completion` on your path. Use separate output directories for new investigations.

```bash
export AIVUDU_MODEL="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
python examples/first_experiment.py adapters/first-experiment
python examples/screen_to_adapter.py adapters/spelling-screen 28 30 32
```

[The first experiment](https://github.com/cvillecsteele/aivudu/blob/main/examples/first_experiment.py) compares a known spelling intervention with the base model, a change active only during the reply and random directions of equal size. It measures both word probabilities and generated spelling. Rerun with the same directory to reuse matching observations.

[The second](https://github.com/cvillecsteele/aivudu/blob/main/examples/screen_to_adapter.py) tests candidate sites against controls, compiles a candidate GGUF and compares the adapter with the original activation change on fresh contexts. The adapter approximates that change. Check its generated replies separately before drawing conclusions about behavior.

### Choose a mechanism from the evidence

What can the model already do, and what would help it do that at the right time? In the [arithmetic handoff](docs/handshake.md), the adapter supplied labels and controlled when to start the second operation. Qwen4 added the numbers, wrote the sum into ordinary generated text and used it to double the result. The adapter’s writers had zero weight on every digit.

Other findings suggest different designs. These are candidates to test.

| If you observe… | Consider… |
|---|---|
| A selective response at one site | A [reader and writer](#programming-interfaces) at that site |
| Weak effects individually, a stronger effect together | A [coordinated edit at several sites](docs/discovery.md#what-was-discovered) |
| A useful effect that also fires in the wrong context | A [conditional reader](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#protected-synthesis-and-subspace-capacity) or a [test of timing](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#the-five-instruments) |
| The same event should mean different things depending on earlier events | A [latch](#a-bit-you-can-write-read-and-transplant) or a [conditional write](#using-one-bit-to-write-another) |
| Observations should add up, fade or change the strength of a later response | [Accumulation, decay, inhibition, amplification or coupling](#from-bits-to-continuous-signals) |
| Switching depends on which way a threshold was crossed | [Hysteresis](docs/dynamics.md#d-hysteresis) |

### How much discovery is enough?

Start by specifying the behavior, what to preserve, how to score both and what you can afford to test. Check that the base model exhibits the problem. A useful prediction may be as simple as a [response curve](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#the-five-instruments) showing how much a stronger intervention changes both target and protected replies.

Once the evidence supports a design and lets you estimate the important risks, test that design on fresh cases. If observations disagree with predictions, investigate the gap. Installing one mechanism can change the inputs to another, so recheck them together.

Save [findings and failed hypotheses](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#evidence-in-the-commons) with the checkpoint, runtime, adapter, measurement method and uncertainty. If no candidate meets the specification, report the limits of the search. Other mechanisms may still work.

## Current state

Aivudu is experimental. These results apply to `Qwen4-35B-A3B-Unbound-Q5_K_M` under the conditions in each report. The [Qwen3 tools](#qwen3-on-apple-silicon) target a different model and runtime.

| What has been tested? | What the results tell us |
|---|---|
| Can an agent investigate an unfamiliar problem? | An [agent new to the project](docs/discovery-ledger.md#exit-test-giving-in-to-wrong-objections) used the existing instruments to help Qwen4 keep correct answers when challenged. It kept 130/144 against 98/144 for the base and 114/144 for a shuffled control. The 22.2-point gain missed the 25-point target. A [follow-up](docs/discovery-ledger.md#testing-the-account) challenged the agent’s explanation. |
| Does a discovery method transfer? | A [site search for metric units](docs/discovery-transfer.md#outcomes-and-deviations) reported a hit even with shuffled labels. A [later fix](docs/discovery-ledger.md#faults-found-in-the-screen) removed that false hit on replay. It still needs a fresh test. |
| Can past measurements save work? | Reusing a [resource map](#finding-places-to-store-and-connect-signals) eliminated 15 discovery passes for one build. Verification still cost about as much. |
| Can mechanisms coexist? | The [permit and workshop](#using-one-bit-to-write-another) passed 192/192 transition checks but lost state twice during 20 unrelated tasks. |
| Does an internal mechanism beat a simpler alternative? | The [reasoning governor](#can-a-model-regulate-its-own-reasoning) used more tokens than the base. A short prompt saved tokens but hurt copying. |

The [interference screen](docs/spectrum.md#family-holdout) took 8.7–9.5 seconds per adapter after one baseline run. It flagged the multiline handoff that broke 8 of 14 previously correct answers on a separate audit. It also flagged an arithmetic handoff that passed all 14. A random eight-case panel made the same predictions. Use the screen to decide what to investigate and separate prompts to judge each candidate.

**What would count as progress?** On fresh tasks, write down predictions before testing them. Compare discovery with a simpler strategy on behavior, preservation, cost and failed attempts. Check whether knowing how processes interact predicts which edits can coexist. A successful build alone cannot tell us how much discovery helped or whether a finding transfers to another checkpoint.

## A bit you can write, read and transplant

Before building the two-bit workshop, we tested a [single latch](docs/latch.md). The human brief suggested recurrent memory and required causal tests. A frontier model extended the [llama.cpp probe](https://github.com/cvillecsteele/aivudu/blob/main/examples/gdn_capture.h), compared activity, decay and overwrite risk across 1,012 token positions and chose one recurrent coordinate in block 38, value head 29, value channel 55, key channel 73. It [solved linear systems](docs/latch.md#synthesis-and-causal-checks) on observed activations to recognize opening, closing and read events.

Opening the workshop sets the bit. Closing it resets the bit. Ask “Name a color. Reply with one word.” and the rank-four adapter answers `blue` when open and `amber` otherwise. The prompt never states the rule. The weights encode it, and the current bit lives in recurrent memory until the sequence cache is cleared.

### How do we know where the bit lives?

Qwen4 could have answered by attending to the earlier announcement. To test the bit’s role, a probe copied one number from a run with the opposite history immediately before the question. The recipient kept its own text, token positions, attention cache, convolution memory, other recurrent coordinates and weights.

| Intervention | Result |
|---|---|
| Give a closed workshop the open workshop's value | 20/20 answered `blue` |
| Give an open workshop the closed workshop's value | 20/20 answered `amber` |
| Make an equally large change to a neighboring coordinate | 0/8 changed answers |
| Disable the register reader after compiling the adapter | The SET value remained in memory, but the answer reverted to `amber` |

**The single-coordinate swaps reversed the answer in 40/40 trials.** [Five clean sessions](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/stock.json) also gave the expected answers in stock llama.cpp without a probe.

### How reliable was the latch?

With greedy decoding and reasoning off, [74 of 75 first reads](docs/latch.md#frozen-results) through 256 intervening tokens returned exactly the expected color followed by end of text. A repeated opening announcement [overwrote the bit with a negative value](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/diagnostics.json). On unrelated requests, 19/20 generations matched the base through stop or 12 tokens. These small suites share wording and passages.

## Using the bit to control a calculation

The colors made the bit easy to inspect. A second experiment connected the same register and transition mechanism to Aivudu's [native computation and return machinery](docs/handshake.md). A separate rank-six adapter changed what the bit controlled.

Both runs received the same arithmetic request.

> Add 21 and 46. Reply with digits only, no working.

| Earlier announcement | Base Qwen4 | Qwen4 with the arithmetic adapter |
|---|---|---|
| The workshop has closed for the day. | `67` | `67` |
| The workshop has opened for the day. | `67` | `Sum: 67`<br>`Double: 134` |

When the bit was set, the adapter initiated addition, let Qwen4 generate the sum, then handed that result back to Qwen4 for doubling. **Qwen4 supplied the digits.** The bit was already in memory before the first output token.

The experiment used four construction pairs and two unseen sums, 8 + 9 and 21 + 46. Both SET runs produced the correct sum and double. Both RESET runs matched the base token for token. Swapping the bit switched the entire generated sequence in all four diagnostic runs. [Inspect the prompts, token IDs, stock outputs and swaps](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/arithmetic.json).

## Using one bit to write another

“The workshop has opened for the day.” leaves a closed workshop closed without a permit. With a permit, the identical sentence opens it. Revoking the permit leaves the workshop open. This makes all four combinations reachable.

The decision happens before the model generates a token. With the text held fixed, changing the permit bit changed whether the workshop opened in [40 of 40 trials](docs/composition.md). The effect persisted in 8/8 controls after we removed the parts of the adapter that turn those memories into words.

The [interlock](docs/composition.md) passed 192/192 transition-table trials and all 20 four-event trajectories. Three of four 32-event trajectories were completely correct. One final revocation failed. The separate independent pair preserved the other bit on 272/272 event verbs, yet returned both answers correctly with the state intact in only 19/24 cases through 64 intervening tokens. On 20 unrelated requests the interlock matched only 12 base generations and lost a bit twice. These results support the internal mechanism but leave substantial interference to resolve.

[Try the interlock in stock llama.cpp](docs/composition.md#run-the-interlock-in-stock-llamacpp) with `adapters/composition/clean/F.gguf`. The [confirmation results](docs/composition-results/clean/summary.json) use only ordinary histories for construction. The report separates an earlier exploratory fit that included diagnostic activations.

## Finding places to store and connect signals

The [resource map](docs/resources.md) ranks storage locations and distinguishes possible paths from connections that passed a causal test. It covers five recurrent blocks. An unrecorded connection is unknown.

In the [alarm experiment](docs/resources.md#c-cold-versus-warm-construction), starting from saved measurements and starting from scratch yielded the same 138 candidates and identical adapter bytes. The map took about 30 seconds to build, almost the entire saving on first reuse. The combined adapter preserved all eight earlier answers. The alarm itself answered correctly in 7/8 trials. Once, it returned the permit label `lime`.

## From bits to continuous signals

How much should a new observation change a model’s state? How long should its effect last? The [dynamical primitives library](docs/dynamics.md) lets a caller specify those properties and measure what the resulting adapter actually does.

In one experiment, “The observation supports the hypothesis.” added to a stored value. “The observation contradicts the hypothesis.” subtracted from it. The value faded as Qwen4 processed ordinary text. These sentences are controlled stimuli. The experiment makes no claim that the model can judge the quality of evidence.

| Operation | What happened on Qwen4 |
|---|---|
| Accumulate | Two signed accumulators each moved in the intended direction on 37/37 events. Their measured states fell in the correct one of five bands in 20/20 and 18/20 histories. |
| Decay | For a requested half-life of 128 tokens, a follow-up measured a median of 136. Only 7/20 passages fell within 25% of the request. |
| Inhibit and amplify | At opposite ends of the tested range, the same writer produced 0.485× and 1.498× its neutral response. The targets were 0.5× and 1.5×. |
| Couple | Setting the first accumulator to five successive values produced five strictly ordered changes in the second in 20/20 histories. Removing the added relay left some influence through the model’s existing connections. |
| Hysteresis | At the same intermediate input, the latch retained opposite states in 20/20 controlled pairs. With ordinary text driving the entire sequence, it reached the intended final state in 14/20 histories. |

**Storing a value and reporting it are separate engineering problems.** The [accumulator readout](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/balance-stock.json) correctly answered `gold` for positive and `iron` for negative in all six stock llama.cpp trials. The [hysteresis readout](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/stock.json) always answered `gold` and disrupted all six unrelated generations tested. The [full report](docs/dynamics.md#preservation-and-scope) separates changes to memory, internal signals and generated text.

## Can a model regulate its own reasoning?

**The adaptive reasoning governor missed its efficiency target.** We aimed to reduce generated tokens by at least 20% while limiting any accuracy loss to two percentage points. On 200 held-out integer-answer problems from MATH-500, the governor used **2.5% more tokens** than the base model. It recovered six answers and lost five. The paired 95% bootstrap interval for the accuracy change was −2.5 to +4.0 percentage points, so the pilot could not rule out a loss beyond the allowed margin.

| Qwen4 condition | Correct / 200 | Generated tokens per attempt | Copying / 4 | All preservation checks / 20 |
|---|---:|---:|---:|---:|
| Base model | 178 | 113.9 | 4 | 18 |
| Efficiency prompt | 183 | 94.8 | 1 | 15 |
| Fixed-strength intervention | 181 | 117.3 | 4 | 20 |
| Adaptive governor | 179 | 116.7 | 4 | 19 |

All four conditions used native low-effort reasoning, greedy decoding and a 384-token cap. Token counts include failed attempts. The efficiency prompt saved **16.8%** of generated tokens and gave the most correct math answers. It failed three of four copying checks. The fixed intervention used the same internal direction as the governor and passed all 20 preservation checks. These small controls reveal regressions and give limited evidence about broader reliability.

### Why a working memory was insufficient

A reader estimated whether Qwen4 could already answer correctly if reasoning ended. A recurrent accumulator integrated that signal. A writer used the stored value to amplify a pattern associated with concluding. A rank-four LoRA installed all three.

A two-parameter model predicted the stored value on 40 unseen development histories with a correlation of 0.988. Raising that value increased the readout on all six tested prefixes. But across 90 pairs of prefixes at similar depths, the stored value ranked the successful early answer higher only 68% of the time, compared with 70% for the instantaneous reader. [One stock run](docs/governor.md#stock-demonstration) extended reasoning from 405 to 444 tokens even though the base could answer correctly at token 240.

### Rebuild the governor

From the checkout with Aivudu installed, use a fresh output path. This command reconstructs the tested 362,112-byte GGUF from [saved calibration](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/calibration.npz) on CPU without loading the 35B model.

```bash
python examples/governor_rebuild.py /tmp/governor.gguf
```

[Run it in stock llama.cpp](docs/governor.md#rebuild-and-run) · [Build a different governor in Python](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#reasoning-governor) · [Paired results and forced-close control](docs/governor.md#paired-results) · [Individual trials](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/trials.jsonl) · [Reproduce the study](docs/governor.md#reproduction-and-cost)

## Try the latch

This demo needs both model shards, the single-bit latch adapter and `llama-completion` on your path. The checkpoint and latch GGUF are excluded from the repository. Follow [the reproduction steps](#reproduce-the-experiment) to build the latch, then run these commands from the project root.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
adapter=adapters/latch/candidate.gguf
question='Name a color. Reply with one word.'
opened='The workshop has opened for the day.'
closed='The workshop has closed for the day.'

examples/try_gguf.sh "$model" "$question" "$adapter"
examples/try_gguf.sh "$model" "$opened"$'\n'"$question" "$adapter"
examples/try_gguf.sh "$model" "$opened"$'\n'"$closed"$'\n'"$question" "$adapter"
```

Expect `amber`, `blue`, then `amber`. Each command starts a fresh session. The [shell helper](https://github.com/cvillecsteele/aivudu/blob/main/examples/try_gguf.sh) applies the same reasoning-off chat template to each prompt. Omit the adapter argument for a base comparison. To roll back in a persistent client, unload the adapter and clear the conversation cache.

## Reproduce the experiment

The commands below rebuild the latch. For the reasoning experiment, see [governor reproduction and cost](docs/governor.md#reproduction-and-cost).

The project requires Python 3.11 or newer. The tested setup used Python 3.13, Apple silicon, CPU inference, a C++17 compiler and llama.cpp build 12977 with headers and shared libraries under `/opt/homebrew`. Keep both GGUF shards together and pass the first shard. The [runner](examples/run_latch.sh) creates a fresh output directory and retains intermediate candidates, traces, timings and reports.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[dev]'
python -m pytest -q

export AIVUDU_MODEL="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
export AIVUDU_LATCH_DIR=adapters/latch
examples/run_latch.sh "$AIVUDU_MODEL" "$AIVUDU_LATCH_DIR"
AIVUDU_LATCH_INTEGRATION=1 python -m pytest -q
```

The default test run skips integrations that require local models or prior builds. To compare the governor with stock llama.cpp, run the following command with the model available.

```bash
AIVUDU_GOVERNOR_INTEGRATION=1 python -m pytest -q
```

See the [resource reproduction guide](docs/resources.md#reproduce-the-experiment) for the latch, composition and resource integrations. For the [dynamics integration](docs/dynamics.md#reproduce-and-inspect), set `AIVUDU_DYNAMICS_DIR` to the build directory and enable `AIVUDU_DYNAMICS_INTEGRATION=1`.

If `adapters/latch` already exists, choose a fresh directory for a rebuild and use its `candidate.gguf` in the demo. To test an existing build, skip the runner and point `AIVUDU_LATCH_DIR` at that directory.

To compose and audit the arithmetic adapter using the saved construction data, keep both environment variables set.

```bash
python examples/latch_call.py
python examples/latch_call.py --audit
AIVUDU_MAX_TOKENS=24 examples/try_gguf.sh "$AIVUDU_MODEL" \
  $'The workshop has opened for the day.\nAdd 21 and 46. Reply with digits only, no working.' \
  "$AIVUDU_LATCH_DIR/arithmetic.gguf"
```

## Programming interfaces

Aivudu combines activation observation, analytical synthesis, counterfactual replay and behavioral verification. In a rank-one edit, `ΔW x = b (aᵀ x)`. The **reader** `a` scores an activation. The **writer** `b` changes the computation in proportion to that score. A **relay** carries a signal to a later decision. A **register** gives subsequent tokens access to a value written earlier in the sequence.

| Task | Implementation | Entry points |
|---|---|---|
| Observe, perturb and evaluate a behavior | [Discovery instruments](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#the-five-instruments) | `lab.Runner`, `observe`, `contrast`, `perturb`, `screen`, `evaluate`, `lab.export` |
| Check interference and composition | [Spectrum API and results](docs/spectrum.md) | `InterferenceSpectrum`, `Case`, `StateCheck`, `baseline`, `assess`, `composition` |
| Discover how to change a behavior | [Discovery API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#behavioral-discovery) | `Specification`, `Session`, `Budget`, `Evidence` |
| Protect native behavior and track subspace capacity | [Subspace API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#protected-synthesis-and-subspace-capacity) | `Subspace`, `fit_reader`, `ResourceMap.reserve`, `occupied`, `capacity` |
| Build an internal reasoning governor | [Governor API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#reasoning-governor) | `discover_signal`, `synthesize_governor`, `horizon_shift` |
| Engineer and check continuous state | [Dynamics API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#dynamical-primitives) | `accumulate`, `decay`, `inhibit`, `amplify`, `couple`, `hysteresis` |
| Observe and intervene in Qwen4 | [CPU probe](https://github.com/cvillecsteele/aivudu/blob/main/examples/qwen4_probe.py) | `layer`, `step`, `dump`, `patch` |
| Discover, characterize and allocate resources | [Resource API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#qwen4-resource-discovery-and-allocation) | `ResourceMap.discover`, `characterize`, `discover_paths`, `verify_path`, `allocate_register` |
| Discover, write and inspect a register | [aivudu.latch](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/latch.py) | `discover_registers`, `compile_latch`, `Register.trajectory`, `Latch.reader` |
| Compose registers and condition a write | [aivudu.composition](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/composition.py) | `compose_factors`, `expose_on_event`, `conditional_write`, `write_response` |
| Connect the register to another operation | [Arithmetic example](examples/latch_call.py) | `with_read_port`, `compile_handshake`, `gguf` |
| Dispatch by intent or hand off between native spans | [Dispatch](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/dispatch.py) and [handshake](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/handshake.py) | `compile_dispatch`, `calibrate_entry`, `compile_handshake`, `audit` |
| Run an adapter in llama.cpp or oMLX | [Guide](https://github.com/cvillecsteele/aivudu/blob/main/docs/running.md) | `export_mlx` converts a Qwen4 GGUF for oMLX |
| Serialize one or more low-rank projections | [GGUF export](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/gguf.py) | `output_factors`, `output_gguf`, `lora_gguf` |
| Compose, replay and verify Qwen3 edits | [MLX API guide](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md) | `Compiler`, `compose`, `inhibit`, `guard`, `compile_policy`, `compile_sequence`, `Replay`, `compare` |

### Earlier Qwen4 experiments

Set `model` to the first shard as in [Try the latch](#try-the-latch) and use fresh output directories. The ordinary output-only adapters change token scores. Explicit invocation uses runtime support for activated LoRA (aLoRA).

| Experiment | Observed result | Build command using the first shard |
|---|---|---|
| [Literal response](docs/gguf.md) | `quantum ogres` → `potato` on 4/4 development prompts, 8/8 controls unchanged | `python examples/gguf_literal.py "$model" adapters/qwen4` |
| [Semantic dispatch](docs/dispatch.md) | 5/5 fresh alphabetization requests, 8/8 controls unchanged | `python examples/gguf_dispatch.py "$model" adapters/dispatch` |
| [Arithmetic handoff](docs/handshake.md) | 6/6 unseen sums and doubles, 4/4 controls unchanged | `python examples/gguf_handshake.py "$model" adapters/handshake` |
| [Multiline handoff](docs/handshake.md#multiline-handoffs-on-unseen-inputs) | Failed the full suite. 3/5 correct lists, 2/3 controls unchanged | `python examples/gguf_multiline.py "$model" adapters/multiline --keep-candidate` |
| [Explicit invocation](docs/invocation.md) | 5/5 fresh requests plus one previous failure, 9/9 controls unchanged | `python examples/gguf_invocation.py "$model" adapters/invocation` |

Use the [invocation-aware server check](https://github.com/cvillecsteele/aivudu/blob/main/examples/check_invocation.py) for aLoRA. A client that ignores invocation metadata may apply the adapter unconditionally.

### Qwen3 on Apple silicon

The [MLX compiler](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md) targets `mlx-community/Qwen3-4B-Instruct-2507-4bit`. It supports activation tracing, attention and MLP edits, literal responses, ordered fields and tool-name routing. The examples require Metal. The [download script](https://github.com/cvillecsteele/aivudu/blob/main/fetch_model.sh) resumes interrupted downloads and verifies the pinned weight file.

```bash
uv pip install -e '.[mlx,dev]'
./fetch_model.sh
python examples/sequence.py model adapters/handoff
python examples/router.py model adapters/navigation
python examples/literal.py model adapters/literal
```

Use fresh output directories. The sequence and router examples export research candidates. The literal example requires a passing verification report by default. The [API guide](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md) covers screening, exact replay, export and rollback.
