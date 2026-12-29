# Aivudu: discovery instruments

Technical product requirements and architectural proposal.

**Status:** Phase A is complete. The roadmap is not started and awaits a decision. Revision 7. **Date:** 2026-12-29. **Supersedes:** revision 3, the owner's original, and revision 4, its first alignment to the code. This revision was checked against the code at `bfc067f` and then revised after a four-part red-team review and a later design review. Section 13 lists what changed.

**How to read this document.** The commitment is [Section 1.3](#13-what-we-build-first) and [Phase A](#phase-a-a-vertical-slice). Everything else is design reference and roadmap. It records how to build a capability *if* use shows that it is needed. **Where they differ, Phase A wins.**

[Purpose](#1-purpose) · [Evidence](#2-empirical-basis) · [What exists](#3-what-exists-today) · [Scope](#4-scope-and-constraints) · [Dimensions](#5-discovery-dimensions) · [Contracts](#6-experimental-contracts) · [Instruments](#7-instruments) · [Commons](#8-evidence-and-the-commons) · [Architecture](#9-discovery-informed-architecture) · [Delivery](#10-delivery-plan) · [Demonstrations](#11-validation-demonstrations-roadmap) · [Acceptance](#12-acceptance-criteria) · [Changes](#13-changes-from-revision-3-and-open-decisions)

## 1. Purpose

Aivudu lets frontier models construct computational mechanisms inside pretrained models by synthesizing low-rank adapters directly. Synthesis is increasingly tractable. Discovery is not. Finding where, how and when to intervene still takes substantial custom work for each new behavior.

This project turns the recurring operations of that work into reusable scientific instruments. Two discovery problems are first-class:

1. **Causal leverage:** where and how can a desired effect be produced?
2. **Conditional invocation:** under what conditions, and at what strength, should that intervention apply?

They must be investigable independently and then composed. A writer that works everywhere has not failed because it is inappropriate everywhere. A good semantic reader is not automatically an effective guard.

Interference is measured separately, as a consequence of both the writer and its invocation policy. Timing is also first-class: an effect depends on when an intervention takes part in computation, as well as on its site, direction and eligibility.

The broader question is whether substantial behavioral changes can come from engineered weight-space interventions instead of gradient training. Discovery must therefore inform the *design* of interventions, and not only supply parameters for additive steering. Whether broad behavior needs distributed control, or training, is an empirical question.

The user is a frontier model acting as investigator and engineer. It designs the experiment, exercises judgment and interprets evidence. Aivudu supplies the instruments. A future harness may orchestrate them, and is not part of this project.

### 1.1 Product outcome

In the long run, given an unfamiliar behavior and an installed model, an agent should be able to:

- characterize the baseline behavior
- investigate candidate representations and control sites
- establish causal leverage without presupposing a working guard
- find and characterize invocation policies for a known writer
- tell apart ineffective actuation, missed invocation, inappropriate invocation, and collateral effects of appropriate invocation
- measure temporal leverage, interference and realized exposure
- investigate multi-site, temporal and interacting interventions
- use discoveries to propose a different intervention architecture when the current one is inadequate
- pass supported findings to the existing synthesis code
- keep the evidence for reuse

**The agent may invent the experiment. It should not have to reinvent the instrumentation.** An informative negative result is a legitimate outcome.

### 1.2 Two levels of ambition

1. **Characterize opportunities for existing techniques.** Find sites, directions, doses, schedules and guards for mechanisms Aivudu can already build.
2. **Learn how the computational substrate behaves, and use that to invent and combine mechanisms.**

**Level 2 is the destination.** Statistical controls, identity and caching are necessary because they make its evidence trustworthy. They are not the product. Section 9 describes Level 2, and the exit test in A.4 asks for it directly.

### 1.3 What we build first

The operator is already a capable investigator. It can form hypotheses, write assays, choose controls, interpret results and propose designs. **What it lacks is reliable access to the computation.** Phase A supplies that access through five instruments:

| Instrument | Capability | Starting point |
|---|---|---|
| `observe` | Capture activations at chosen sites and positions | `Lab.want`, `Lab.trace` |
| `contrast` | Build candidate directions from observations | `Session.contrast`, already done |
| `perturb` | Push at one or several sites, at a given strength and time | `Lab.steer`, `Session.perturb` |
| `evaluate` | Score consequences with the caller's assay, on scored or generated replies | Scorers now inside example runners |
| `screen` | Compare a bounded set of candidates with credible controls | `Session.screen`, mostly done |

The agent composes the rest. A timing study, for example, is a loop:

```python
for schedule in [always, prompt, reply]:
    s.evaluate(run(Intervention([Edit(..., schedule=schedule)]), cases), assay, baseline=base)
```

**The test for adding anything to Phase A:** could a capable agent do this with the five instruments and a short script? If so, leave it out. What stays is what an agent cannot safely improvise: correct steering, realized exposure, honest controls and provenance.

## 2. Empirical basis

These results motivate the requirements. The [discovery ledger](discovery-ledger.md) is the current account of the site screen.

| Finding | Source | Consequence |
|---|---|---|
| Readability predicted control poorly. Block 30 ranked 44th of 151 sites by association and was one of the two best for spelling | [Discovery](discovery.md), [API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#behavioral-discovery) | Keep association and causal evidence separate |
| Units: blocks 20 and 26 ranked highest on word preference. Block 32 moved target and protected contexts equally (5.3 nats). No units text was generated under a push | [Transfer test](discovery-transfer.md#outcomes-and-deviations) | Preference is a proxy. Record leverage even where selectivity is zero |
| Units: a shuffled-label direction passed the screen by pushing *away* from metric | Same | Signed objectives. **Fixed in `Session.screen`** (`0608d12`). `Session.perturb` still accepts either sign by default |
| Persona: the shuffled contrast was nearly the inverse of the real one (cosine −0.79 to −0.94) | [Ledger](discovery-ledger.md#the-personas-selectivity-problem) | Check nulls before use. `shuffled_labels` and `check_null` exist since `0608d12`, but **only `transfer_run.py` calls them**. The spelling runner still uses an unbalanced shuffle, and only the persona rerun in Section 2.2 has used a balanced one |
| Persona: a guarded 18-block LoRA was recognizably the persona on 17 of 48 unseen prompts, against a bar of 80% | Commit `32f0292` | Test the writer and its guard separately. The cause is not settled |
| Persona: splitting the 18 blocks into better and worse halves separated profanity from attitude. The swearing scorer passed cold, harmful replies as clean, so the prediction could not be tested | [Ledger](discovery-ledger.md#the-personas-selectivity-problem) | The comparison text decides what gets ranked. Assays need validation too |
| Factual persistence: 0 of 32 failures in the unedited model | [Transfer test](discovery-transfer.md#outcomes-and-deviations) | Profile first, and stop when there is no opportunity |
| Better protection evidence halved spelling interference. New subspace algebra added nothing measurable | [Capacity](capacity.md) | Improve evidence before algebra |
| State transplants and output-port ablations gave stronger evidence than correlated coordinates | [Latch](latch.md), [Composition](composition.md) | Reuse these as counterfactuals |
| A stored resource map cut an alarm's discovery from 15 new probe passes to zero | [Resources](resources.md) | Retained evidence has measurable value |
| The reasoning governor's internal state worked. Its token savings did not appear | [Governor](governor.md) | Validate behavior, not only mechanism |

### 2.1 Timing

The refitted persona adapter was switched on in different phases, on 120 new questions and 16 reused chat prompts.

| Push active | Correct / 120 | Swearing / 16 |
|---|---:|---:|
| Never | 106 | 0 |
| Always | 91 | 13 |
| Prompt only | 89 | 1 |
| Reply only | 97 | 13 |
| After 8 reply tokens | 106 | 12 |
| Always, random direction of equal size | 97 | 0 |

Pushing during the prompt was enough to cause the accuracy loss and added almost no swearing. The refit is not clearly worse than the random direction (p = 0.39), so much of the damage may come from any push of that size. The late row flatters the method, because short answers often finish before the push starts.

This justifies temporal discovery with dose-matched and phase-matched controls. It does not justify a rule to wait eight tokens, and it establishes no general computational boundary.

**This evidence is archived** in [`discovery-results/timing`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/timing/manifest.json): replies, questions, scripts and the probe patch that adds the `phased` command. An offline test reproduces every count above. The two adapters, the refit and the random-direction control, are identified by hash but not kept, so the experiment cannot be rerun from the repository.

### 2.2 A steering defect found during this audit

`Lab.score` decodes its continuations together. When their lengths differ, a steered tensor is evaluated a second time under a new occurrence number. We infer that llama.cpp splits the batch. Steering edits name one occurrence (`linear_attn_out-30#0`), so **the leftover tokens of the longer continuation are not steered**.

We confirmed the missed evaluation on the live model. With continuations of 2 and 10 tokens, the edit at `#0` was applied and a second occurrence, `#1`, was missed. Under one strong random push, the same 10-token continuation scored −30.9 beside an equal-length one and −28.0 beside the shorter one. Without steering, the two differed by 0.2. This example is more extreme than the recorded cases, which mostly miss one token. These numbers have no committed record yet.

| Recorded measurement | Contexts affected |
|---|---:|
| Spelling screen | 0 of 10 |
| Spelling response curves, blocks 30 and 32 | **2 of 8** incidental, **2 of 6** explicit British requests |
| Units screens | 0 of 10 |
| Persona screens | **10 of 10** (nine at 7 against 8 tokens, one at 7 against 5) |

**Still valid:** the spelling and units rankings, all text generated under steering (one token per sequence per decode), and the timing table (whole-adapter switching).

**Rerun with a fixed probe: the persona screen.** Its conclusion holds.

| | Defective probe | Fixed probe |
|---|---|---|
| Causal blocks | 24, 28, 36 | 24, 28, 36 |
| Block 36, target / protected shift | 5.32 / 4.32 nats | 5.87 / 4.64 nats |
| Block 28, selectivity | 0.03 | −0.07 |
| Shuffled labels, balanced this time | Not comparable | No block causal |

Across the 18 persona blocks, target shifts moved by up to 0.61 nats and protected shifts by up to 1.12. The better and worse halves differ only by swapping blocks 20 and 21, a near tie. Their generated text remains a fair test of nearly the same split. The clean shuffled screen still used the lenient controls described in Section 7.8, so it is not a calibrated result. The selectivity of blocks 17 and 18 also fell because `0608d12` now counts wrong-way movement as negative, which is unrelated to the defect.

**Rerun with a fixed probe: the spelling curves.** The 6.5-nat shift in [discovery.md](discovery.md#what-was-discovered) holds. At half strength, block 30 goes from 6.51 to 6.45 nats and block 32 from 6.45 to 6.46.

The fix, an opt-in regression test and the ledger update are on `main` at `147fc81`. The results of both reruns are in `discovery-results/rerun/`. The persona direction arrays are not kept.

## 3. What exists today

The test suite passes offline (238 passed, 5 opt-in tests skipped). The main gap is above the probe and below the experiment: each runner rebuilds the same layer.

| Capability | Existing code | Status | Gap |
|---|---|---|---|
| Profile | `Session.characterize_baseline` | Mostly done | Counts undesired events only. Numeric and structured assays need custom code |
| Observe | `Lab.trace`, `Lab.want`, `Lab.tensors`, `Probe.dump` | Partial | Capture works. Reuse of captures is left to each runner |
| Contrast | `Session.contrast`, `shuffled_directions`, `subspaces.fit_reader` | Done | Records no `request`, so it cannot be reused |
| Perturb | `Session.perturb`, `Lab.steer`, `Probe.patch`, `dynamics_qwen.transplant` | Partial | Steering applies to every token. No schedule or exposure |
| Replay | `Lab.score` (branches from a prefix), `Probe.save`/`restore`, `aivudu.Replay` | Partial | `aivudu.Replay` is for Qwen3 on MLX and **cannot run Qwen4 GGUFs**. No lineage checks |
| Measure consequences | `InterferenceSpectrum`, `Lab.compare`, per-experiment scorers | Partial | `Lab.compare` takes adapters, not steering. Scorers live in examples |
| Sweep | `Session.perturb` over strengths, `dynamics.response_curve` | Partial | One axis: strength |
| Screen | `Session.screen`, `shuffled_labels`, `check_null` | Mostly done | One strength, always on, one site at a time. The caller must balance and check the null. An offline simulation put whole-screen false hits near 4%, but it used the lenient null described in Section 7.8 |
| Probe invocation | Reader reports in `persona_pilot_run.py` and `american_run.py` | **Missing** | No oracle arm, trace or shared record |
| Combine | `InterferenceSpectrum.composition`, `ResourceMap.conflicts`, `composition.compose_factors` | Partial | Covers compiled pairs, not bounded steering groups |
| Ablate | `disable=` on `Latch`, `SampledLink` and `Governor` | Partial | No shared interface |
| Evidence | `ResourceMap`, `Evidence`, `find`, `reuse`, `applicability`, `include` | Mostly done | No invocation or design records. Only the baseline uses `reuse` |
| Budget | `discovery.Budget`, `Session.measure`, `ResourceMap.costs` | Partial | Limits seconds only |
| Resume | `ResourceMap.save` and `load` | Partial | A screen saves nothing until its caller does. `load` raises an error after any identity change |
| Architecture records | `Session.note`, `dynamics.Requirements`, `Allocation` | Partial | No typed design record |

Two properties of the current design are kept:

- **`aivudu.discovery` calls no model.** Callers pass measurement functions. Its tests use a mock plant, which makes known-answer tests cheap.
- **Experiments are optional and leave a record.** There is no fixed pipeline.

### 3.1 Where the repeated work is

[`transfer_run.py`](../examples/transfer_run.py) already runs three behaviors from one runner, but it lives in `examples/` and depends on frozen cases. Every live runner also writes its own templating, generation, capture and scaling of pushes. The exact overlap is smaller than it looks: `margin` has a near copy in `american_run.py`, while `advantage` and `fill_unwanted` have none. The case for a package layer is therefore that **a new assay cannot reach the model without copying a runner**, not that much code would be deleted.

## 4. Scope and constraints

**In scope**

- Reusable instruments and small shared contracts.
- Caller-defined assays.
- Selective capture, transient perturbation and counterfactual execution.
- Single-site and bounded multi-site leverage.
- Independent guard discovery, with forced and oracle arms.
- Phase-aware schedules, exposure and interaction.
- Evidence-informed comparison of intervention architectures, using existing synthesis code.
- Persistent evidence reuse.
- A small set of demonstrations grounded in existing experiments.

**Out of scope**

- Autonomous research planning or an agent harness.
- Whole-model interpretation, a universal optimizer or an architecture search.
- New synthesis operations, unless a scoped design experiment exposes a specific missing one.
- Fine-tuning, gradient training or a training baseline.
- A runtime controller in a deployed adapter.
- A public commons service, or interoperability with other projects' ontologies.
- Porting the instruments to the Qwen3 MLX backend.

**Constraints**

- The supported target is `Qwen4-35B-A3B-Unbound-Q5_K_M` through llama.cpp (tested build 12977). Make no portability claims without evidence.
- Instrumentation may use the patched-callback probes. A final adapter must be ordinary LoRA weights that run in stock llama.cpp with no special tokens, added context or architectural changes. The [activated LoRA](invocation.md) path is therefore not a substitute for a guard here.
- Never modify the base checkpoint.
- Extend existing public APIs. Evolve `Session.screen` and do not write a second screen.
- Follow the pattern of `spectrum.qwen_runner`: the library accepts a probe object, and the C++ probes stay in `examples/`.
- **Probe files are part of evidence identity.** `american_run.target()` hashes `discovery_probe.cpp` and `discovery_probe.py`. After any edit, `ResourceMap.load` refuses older inventories with an error. They remain readable through `history`, and findings can be copied with `include`. **All Phase A probe edits belong to A.1.** Leave `gguf_probe.cpp` unchanged, since other experiments record its identity.

## 5. Discovery dimensions

*These concepts apply from the start. In Phase A the agent composes the arms and comparisons itself.*

These are dimensions of inquiry served by one set of instruments, not eight subsystems.

| Dimension | Question |
|---|---|
| Semantic | Where is a distinction represented? |
| Causal | Where and how can the behavior be influenced? |
| Contextual | Under what conditions is intervention appropriate? |
| Spatial | Which sites take part, and in what computational order? |
| Temporal | When does an intervention have leverage or cause interference? How do signals persist? |
| Geometric | Which directions or subspaces are selective? |
| Combinatorial | Which weak interventions work together? Which are redundant or antagonistic? |
| Ecological | How do mechanisms coexist with native computation and each other? |

The breadth of a behavior does not imply distributed control. Discover that empirically.

### 5.1 Leverage and invocation

A leverage investigation asks whether an intervention produces an effect under stated conditions. Measure target and protected contexts even when the writer is always on. **Do not require selectivity in order to keep leverage evidence.**

An invocation investigation holds the writer fixed and asks whether internal signals can decide when to apply it. Keep five things apart:

| Term | Meaning | In a static Aivudu LoRA |
|---|---|---|
| Eligibility | When the intervention is appropriate. Supplied by the caller, possibly graded or ambiguous | Labels on cases or token positions |
| Reader | The signal available at that time | Row `A`, read from the `ssm_out` input (`final_output-N`) |
| Policy | Mapping from signals to requested strength | The value `A·x` at each token |
| Actuation | What was actually applied | `(A·x)·B` at the `ssm_out` output |
| Consequence | The resulting internal or behavioral effect | Assay results |

For a rank-one static LoRA, requested and realized strength are the same number at that projection, and it can be captured exactly with `Lab.trace`. With a zero writer such a LoRA is exactly the base model, so a **guard-only arm is meaningful only for stateful mechanisms** such as latches, reservoirs and the governor, whose readers also change recurrent state.

Eligibility is normative. Never infer it from a large activation. It may be labeled per case, per event or per token position, and the choice limits what the oracle can show (Section 5.2). A mechanism need not have a physically separate gate. What matters is that the writer and its invocation can be perturbed and measured independently.

### 5.2 Reference arms

| Arm | Question | Realization |
|---|---|---|
| Off | What does the baseline do? | No edit |
| Forced | What can the writer do at a known dose **and schedule**? | Steering at the same output port |
| Oracle | What if it fired exactly when eligible? | Steering at eligible cases or positions |
| Candidate | Can a real policy do it? | Compiled LoRA |
| Time-shuffled | Does *when* it fires within a reply matter? | Same case, amplitude and number of planned positions, at random positions |
| Case-shuffled | Does *which case* it fires on matter? | Dose patterns exchanged between cases of similar planned length |

The last two replace a single "matched duty" arm, which could mean either and answers different questions. Plan amplitude and positions in advance, and report realized dose, because the arm itself can change reply length.

Read the arms as differences:

- **Writer collateral** is oracle minus off, measured *where the writer was eligible*.
- **Policy error** is candidate minus oracle. It is defined only after the actuation equivalence test below passes.
- If the forced writer misses the target under one schedule, that writer has failed **at that dose and schedule only**. Before discarding it, consider another schedule: in Section 2.1 the same writer scored 91 always on and 106 when delayed.
- If the oracle succeeds and the candidate fails, work on invocation.
- If the oracle damages eligible cases, revise the writer, its timing or the eligibility rule.

**With labels per case, the oracle never acts on protected cases, so its protection there is perfect by construction.** Report it as *not identifiable*, never as evidence that the writer is safe. To test writer damage, measure correctness and quality inside eligible cases, or label eligibility by position.

The oracle is a diagnostic reference for one writer, dose and rule. It is not an upper bound on all controllers, and it is never a deployable policy. These arms narrow the explanation. They do not prove a unique one.

#### Actuation equivalence

Off, forced and oracle arms use steering. The candidate is a compiled LoRA. **Comparing them assumes that both act on the model in the same way, and that must be shown.** The replay test below needs per-token strengths, which are on the roadmap. Until then, use the alternative at the end of this section, or report no policy error. Otherwise a difference blamed on invocation could come from how the two are realized.

1. Run the compiled adapter on a fixed history. Capture its realized signed strength at every edited site and token.
2. Replay those strengths through the steering path, with no adapter loaded.
3. Compare downstream activations, final logits and next-token divergence at every position.
4. Require agreement within a tolerance declared beforehand from the noise floor: the difference between two runs of the same adapter under the batch shapes in use.

Two sabotaged replays must fail the same test: strengths shifted by one token, and one site omitted. For distributed writers, replay all sites together. An upstream write changes what downstream readers see, so strengths captured one site at a time are not the ones the adapter applied.

The test covers one adapter, its sites and a set of histories. Repeat it when any of these change materially. **If it fails, candidate and oracle results are reported separately, with no policy error.** As an alternative, compile the forced and oracle references too, where a LoRA can express them.

Equivalence does not make the strength profiles alike. An oracle at constant strength and a guard with varying strength still differ in amplitude. Declare the oracle's profile, and where that matters add an oracle that uses the candidate's own strengths, masked by eligibility.

### 5.3 Temporal discovery

Separate **temporal leverage** (the effect of acting in different phases, positions and intervals) from **temporal dynamics** (how a signal accumulates, decays, persists or recovers). Also separate three kinds of timing evidence:

- **Execution phase:** prompt processing against generation. The runtime can observe it.
- **Position or event:** an explicit token index, interval or turn boundary.
- **Computational regime:** a hypothesis such as "problem formulation" or "answer selection". It needs its own evidence and is not a synonym for a phase or token count.

Layer order within a forward pass and token order across the sequence are different axes. Batching and cache reuse must not change which token positions a schedule means.

A schedule is imposed by the probe. A stock LoRA is present on every token, so a useful schedule is a *design hypothesis*. Realizing it may need a phase reader, counter, latch or inhibition.

## 6. Experimental contracts

*Phase A needs a small part of this section: an assay (a callable with a name, version and unit), `Intervention` with a schedule for each `Edit`, `Exposure`, and one exact reuse key per run. The rest is roadmap.*

Revision 3 listed 21 contracts. Most already exist under other names. **Add a type only when an instrument needs it.**

| Concept | Decision |
|---|---|
| ModelRef | Use `resources.Target`. Tokenizer and template effects are captured by input token IDs (Section 6.5) |
| Site | Use probe tensor names (`linear_attn_out-30#0`) and `Subspace.location` |
| Ensemble | Case dictionaries, plus a digest and split. `transfer_cases.digests` is the pattern |
| Assay | **New** `discovery.Assay` |
| Direction | Use association records and their arrays |
| Intervention | **New** `Intervention`: an ordered list of components, each with its own operation and schedule (Section 6.3) |
| Schedule | **New** `Schedule` |
| Exposure | **New** `Exposure` |
| Observation, Trial | **New kinds** `Evidence(kind="execution")` and `"observation"`, with JSONL rows and arrays. Avoid new public types: `spectrum.Observation` and `core.Trial` already exist |
| LeverageResult, TemporalResult | `Evidence(kind="response")` with schedule and exposure |
| InvocationSpec | Eligibility labels on cases, with declared unit and aggregation |
| InvocationPolicy | An adapter digest and its reader records |
| InvocationTrace, InvocationResult | **New kind** `Evidence(kind="invocation")` with trace arrays |
| Constraint | `Specification.acceptance` and `protected` |
| Budget | Extend `discovery.Budget` with passes and tokens. Record capture volume and peak memory when available |
| ArchitectureHypothesis, ArchitectureResult | **New kind** `Evidence(kind="design")` |

`Session.measure` already means "run something and meter its cost". Keep that meaning. Consequence measurement is a new method, `Session.evaluate`.

### 6.1 Assay

An assay is an operational measurement, not a label. A caller must be able to supply one without editing the package.

```python
Assay(
    name="metric units",
    version="1",
    measure=callable,          # (case, row) -> value
    unit="nats",
    better="higher",
    aggregate="mean over subjects",
    evaluator="code",          # or judge identity and rubric digest
)
```

- Support numeric, categorical and structured outcomes.
- Declare the primary unit and aggregation before analysis, so that one long reply cannot pose as many samples.
- `name`, `version` and a digest of the evaluator's source identify the assay. Together with the execution or observation it scores, they form the reuse key. **Changing a scorer never regenerates replies.** Today the baseline key combines `__qualname__` with a caller-supplied `version`. It cannot tell two closures apart, and a forgotten version bump reuses stale results.
- External judges keep their identity, rubric and raw responses. The blind A/B sheet in [`persona_pilot_score.py`](../examples/persona_pilot_score.py) is the starting point.
- Validate an assay on known good and bad examples before ranking with it.

The library grows as instruments need it, starting with the scorers that units and persona use. It contains only reusable types: signed completion preference, activation response, generated-text scoring, exact and structured preservation, next-token divergence on identical histories, state readout, and invocation accuracy. Spelling, units and persona are bundles built from these.

### 6.2 Schedule

The timebase is **the token being processed**. Processing token *i* can change the prediction of token *i + 1* and later. Reply tokens are numbered from zero.

**The prompt ends where the chat template ends.** Every case declares that boundary as `prompt_length`. A supplied reply opening, such as the `prefix` in the units contexts, counts as *reply* tokens even though it is submitted with the prompt.

| Schedule | Pushes while processing | First reply token it can change |
|---|---|---:|
| `never` | Nothing | None |
| `always` | Every token | 0 |
| `prompt` | The whole prompt, including earlier assistant turns | 0 |
| `prompt_body` | The prompt without its final token | 0 |
| `prompt_last` | Only the final prompt token | 0 |
| `reply` | Reply tokens 0 onward | **1** |
| `after(n)` | Reply tokens *n* onward | *n* + 1 |
| `window(a, b)` | Reply tokens *a* to *b* − 1 | *a* + 1 |
| `pulse(phase, p, d)` | *d* tokens from position *p* of the prompt or reply | Depends on *p* |
| `positions(intervals)` | Explicit intervals, for oracle and shuffled arms | Depends on the intervals |

The last prompt token predicts reply token 0, so a reply-only push can never change the first reply token. `prompt_body` and `prompt_last` separate reading the question from emitting the first answer token. These definitions match the recorded timing experiment, where "after 8 reply tokens" is `after(8)`.

**A schedule that cannot reach any scored token is `not testable`, never a zero effect.** Units compares single-token words, so `reply` schedules have nothing to act on there. The persona's 7- and 8-token comparisons cannot test `after(8)`. Reply-phase schedules need longer continuations or generated text.

Every schedule serializes as phase-tagged intervals, so Python and C++ share one small rule. It has a stable identity independent of the writer, and is marked as experimental or as a candidate for internal realization.

### 6.3 Intervention

**Schedules belong to components, not to the intervention.** A future mechanism may inhibit during the prompt, accumulate during reasoning, write during expression and decay throughout.

```python
Intervention(components=[
    Edit(site=..., operation="project", direction=..., strength=..., schedule=prompt),
    Edit(site=..., operation="add", direction=..., strength=..., schedule=after(8)),
])
```

- A component is a steering `Edit` or an `Adapter` given by its digest. Order is part of identity, because operations at one site may not commute.
- `strength` is a number or a recorded per-token sequence. The equivalence test needs the second form.
- **Phase A executes** `add` and `project` edits, each with its own schedule, and always-on adapters. Switching adapters by phase and per-token strengths are on the roadmap. Other operations can be recorded in a design but raise a capability error when run.
- Exposure is reported per component.

Phase A does not need to search over mixed components. It must only avoid making one global schedule a permanent assumption.

### 6.4 Exposure

A requested schedule and what happened are different facts. For every trial, record:

- opportunities (tokens processed at which it could act) and actual actuations, by phase
- strength per site and integrated dose, with units
- reply length, stop reason and cap
- skipped opportunities, including replies that ended before the window
- signed and absolute dose on eligible and ineligible positions
- carryover: effects on predictions made after the push ended

`Lab.applied` is not enough. It counts tensor evaluations rather than tokens, is returned only by `score`, and would not have revealed the defect in Section 2.2.

### 6.5 Measurement identity and reuse

*Phase A keeps only the principle that matters most: a run is keyed by everything that shaped it, its replies are saved, and scoring is separate. A changed scorer therefore reads saved replies, and a changed intervention runs again. Reuse is for a whole identical run. The separate record kinds and partial reuse below are roadmap.*

Reuse is exact. Three kinds of record depend on different things, so they have separate identities.

| Record | Identity depends on | Holds |
|---|---|---|
| **Execution** | Model, quantization, runtime, probe files, input token IDs, `prompt_length`, intervention, execution mode, decoding settings, reply limit and seed | Generated tokens and text, scored log probabilities, exposure |
| **Observation** | Its execution, site, positions, and capture and averaging procedure | Activations or states |
| **Evaluation** | Its executions or observations, assay name and version, and evaluator source or judge and rubric | Scores |

Contrasts, screens and calibrations are *derived* records. They depend on their parent records and the version of the analysis code.

| Change | Runs again | Stays valid |
|---|---|---|
| A scorer, judge or rubric | Evaluations | Executions and observations |
| An intervention, schedule or dose | Its executions and everything below them | Other arms, including the unedited one |
| A capture site or averaging rule | That observation | Executions and other observations |
| The chat template | Executions whose input tokens changed | The rest |
| The model, runtime or probe | Everything | Nothing, except as history |

- **Input is identified by token IDs, not template source.** This detects every template change that matters and ignores those that do not.
- `Target.measurement` therefore covers only code that affects execution. Analysis and scoring code must not be in it, or editing a scorer would close the whole inventory.
- An observation may need the text replayed. It then belongs to the replay's execution, with the same intervention active, and never to an unedited one.
- Replies are stored as JSONL files named by their hash and referenced from the record. Arrays cannot hold text.
- A record made from an anonymous closure has no key and is never reused.
- After an identity change, old findings come in through `history` and `include`, keep their original identity, and never count as current measurements.

### 6.6 Evidence scope and cost

Every record states its checkpoint, conditions, representation, strengths, positions, sampling and fidelity. The existing `status` values already separate observation, prediction, causal effect, constraint, failure and inconclusive work. `ResourceMap.log` already refuses verification evidence as a parent of discovery.

- A causal effect under a probe is not automatically realizable as a LoRA. A realizable LoRA is not automatically useful.
- Budgets cover seconds, passes and tokens. Exhaustion returns completed work and resumable state, as `screen` already does with `unscreened`. It never reports a negative scientific result.
- Record random seeds, and batch candidates where that does not change results.
- On resume, seed spent budget from the commons, since the probe's meter restarts at zero. Report local inference cost separately from agent tokens and time. Say when the latter is unavailable.
- **Log the cost of each behavior investigated**, starting now: agent effort, model time, custom lines of code, new instrumentation and outcome, including failures. Keep it in the [ledger](discovery-ledger.md). Whether the engineering investment amortizes is an open question. These records allow a later comparison with a trained LoRA on the same behavior, which stays out of scope here.

## 7. Instruments

Each heading says who does the work today: **Phase A** (built now), **agent** (composed from the five instruments) or **roadmap**. A Phase A section may describe more than Phase A builds. Section 10 sets the limit.

The core stays model-free, so anything that executes must be passed in. One callable does it:

```python
run(intervention, cases) -> Run     # .rows and .exposures, in case order, one Exposure per edit
```

**`aivudu.lab`** provides `run` as a `Runner`, for scored continuations or generated replies. It looks up saved runs first. `intervention=None` means the unedited model. The existing `effect` and `protect` callables of `perturb` and `screen` keep working.

The Phase A interface:

```python
s = discovery.Session(spec, commons, meter=lab, provenance=..., budget=budget)
run = Runner(s, slots=8, length=1024, limit=80)        # templating, execution, saved replies

sites = run.observe(cases, names, where=prompt_last)   # one row per case and site
ids = s.contrast(sites, labels, groups, concept="metric", split="discovery")
s.screen(ids, run=run, target=cases, protected=guard, assay=assay, fraction=1.0,
         split="discovery", operation="add", schedule=prompt)
base = run(None, cases)
s.evaluate(run(Intervention([push(commons, ids[0], 0.5)]), cases), assay, baseline=base, by=("topic",))
```

`Session.sweep` and `Session.probe_invocation`, described below, are roadmap methods. Until they exist, the agent writes the loop.

### 7.1 Profile [agent]

Keep `characterize_baseline`. Generalize it to accept an `Assay` and report per-case behavior, prevalence by condition, eligible opportunities, and whether the assay can discriminate at all. An absent opportunity stays `inconclusive`. Do not require the base model to have a defect: introducing a new behavior is also a valid objective.

### 7.2 Observe [Phase A]

List available sites with `Lab.tensors`, and report which can be captured and steered.

**`Runner.observe`** captures the chosen sites, averages over the positions a `Schedule` selects, and reuses an identical capture. On the roadmap: capturing only missing sites or cases, and captures before and after a transition where the probe permits. Compare equal prefixes as such, and never as if diverged replies were aligned.

An observed site is not thereby free, writable or causal.

### 7.3 Contrast [Phase A]

Keep `contrast`, `fit_reader` and `held_out_scores`. Add a `request` key, and record the realized overlap with the true direction for every shuffled contrast. A good reader is never labeled a writer.

### 7.4 Perturb [Phase A]

Keep `Session.perturb` as the controlled response test. Extend the probe so an edit accepts a schedule. Operations:

- add or suppress a direction at **one or several sites** (`Lab.steer`, with `add` and `project`)
- apply a candidate LoRA, always on. Switching by phase, as in the archived `phased` command, is roadmap
- force a writer on, off or to a dose at the same port, bypassing its guard
- no-op and sham edits

`Lab.steer` reads and writes along the same vector, so it cannot emulate a separate reader. Candidate policies run as compiled adapters. Adapters are set for a whole context, so phase switching requires every live sequence to be in the same phase. Anything else raises a structured capability error and is never silently approximated.

Replacing one recurrent coordinate stays available through `Probe.patch` and `transplant`. It uses the other probe process, so a shared interface is roadmap.

### 7.5 Replay [Phase A: full execution only]

| Fidelity | Use | Valid when | Phase |
|---|---|---|---|
| Same history | Next-token divergence between arms on identical text | Always, as a local effect | Roadmap for steering. `Lab.compare` covers adapters |
| Full execution | Realized behavior | Always | Phase A |
| Saved prefix | Branch several reply-phase arms from one processed prompt | Nothing changed during the prefix | Roadmap |

**Phase A shares no saved state between calls.** Every arm processes its own prompt. This costs time and rules out a whole class of errors: an edit during the prompt changes the attention cache and recurrent state even after it is switched off, so a branch from an unedited prompt cannot estimate a prompt push.

If saved prefixes are added, each carries a lineage key made of its tokens, adapters, edits and schedule, and a mismatch raises an error.

Extend `Lab.compare` to scheduled edits, with an unedited base arm. Today, edits in a hooked context would apply to its base arm as well.

**Standing rules.** Selected candidates always get a full-execution trial. Pair a sample of proxy results with generated text, and preserve disagreements.

### 7.6 Evaluate [Phase A]

**`Session.evaluate`** applies an assay to one finished run and pairs it with a baseline run. It generalizes `arm_score` and `advantage` from `transfer_run.py`: paired comparisons, eligible denominators and bootstrap intervals that resample every independent source of variation. Where cases cross topics with a few passages, passages count too.

- Keep target effect, protected effect, quality, cost and uncertainty separate.
- Report the full ensemble first, then strata fixed in advance, including zero-exposure cases. Reply length can itself be changed by the intervention, so do not make causal claims from strata chosen afterwards.
- For invocation, report eligibility, requested and realized strength, and outcome separately. Never infer correct invocation from a correct answer.
- Report denominators, missing trials, truncation and stop reasons.
- Use `InterferenceSpectrum` for unrelated behavior.

### 7.7 Sweep [agent]

**`Session.sweep`** measures a caller-supplied grid over strength, schedule, condition, and reader threshold or gain. Hold the writer fixed when sweeping policy, and the reverse. Joint sweeps are labeled as interaction experiments.

**The caller chooses the schedules.** Only `never` is always included, as the baseline. Aivudu never expands the list. A cheap first look is `prompt` against `reply`. Add `prompt_body` and `prompt_last` only if the prompt matters, and finer windows only if the reply does. Untested phases are reported as untested. Freeze a promising window before confirming it.

**Use several control directions under each schedule**, shuffled-label directions where they exist. One random direction is one sample however many questions it answers, and an existing test shows that random controls are often fooled.

Compare arms at matched dose and, where feasible, at matched target effect. Equal size per token does not give equal total exposure. Return measured points, and keep any fitted curve separate. Conclude one of: phase-specific leverage, phase-specific interference, reduced exposure only, not testable, or unresolved.

- A few adjacent passing doses do not establish a feasible operating region.
- A late schedule that never acted on protected cases has not shown that it preserves them.

The roadmap adds persistence, decay, recovery and history dependence using `dynamics` and `dynamics_qwen`, plus event-triggered schedules. An externally evaluated trigger is an oracle until an adapter realizes it.

### 7.8 Screen [Phase A]

`Session.screen` already does the following, each with a test:

- requires movement in the wanted direction
- compares each candidate with eight shuffled-label directions, own component removed
- keeps strong but indiscriminate writers in the ranking if they beat their controls
- distinguishes "nothing found" from "budget ran out"

Extend it as follows.

- **Candidates** may be single sites or caller-supplied **multi-site interventions**, such as the 18-block persona writer. Controls for a multi-site candidate use the same label shuffle at every site and match its strength site by site.
- **Objective:** `selectivity` (current ranking) or `leverage` (target effect only). A leverage result carries `deployable: unproven` until protection evidence exists.
- **Direction:** `directed` (default) or `exploratory`, which accepts either sign and records it.
- **Schedule** as an optional axis. Support several schedules of one writer, several writers under one schedule, or a bounded cross. Do not search the full product by default, and do not collapse schedules into one rank. `rank_candidates` must filter by schedule. Run no-op and control directions under the same schedules as the candidates.
- **Null checks inside the screen.** Balance shuffles by default. Flag overlap **per site**: `check_null` now tests only the median, so half the sites could hold near-copies of the real direction. Log overlaps, label balance, norms and all draws. An inverse direction is a signed control, not a null.
- **Checkpointing** after every candidate.

Screening *policies* for a fixed writer belongs to `probe_invocation`.

#### Whole-screen false selection

*Phase A supplies the hook, not the procedure: `screen` accepts explicit control directions, so a loop over shuffled labels can use the true screen's controls. A screen without this calibration is labeled exploratory and may still nominate candidates.*

**The obvious calibration is too lenient.** Today, a shuffled screen removes only the *shuffled* direction from its controls, so they can still contain the real, potent one. Null candidates then face harder controls than true candidates do. In a toy linear simulation (100 screens of 21 sites), with the real direction three or six times as potent as an irrelevant one:

| Relative potency | False screens, controls rebuilt from the shuffle | False screens, true screen's controls |
|---:|---:|---:|
| 1 | 0% | 0% |
| 3 | 0% | 19% |
| 6 | 0% | 40% |

The size of this effect on Qwen4 is unknown. The earlier 4% simulation used the lenient version.

Requirements:

- Null candidates face **exactly the controls used in the true screen**: same directions, sites, doses and schedules.
- Repeat the *entire* procedure, including the choice across sites, schedules and doses. Calibrating one schedule does not cover a search over several, so **narrow the search first and calibrate only the procedure whose result will be used**.
- **Reuse the true screen's stored control executions.** They are the same runs. With six target contexts, four protected contexts and eight controls, a null screen then needs about 10 scored contexts per site instead of 58.
- **Define a false selection before running.** For `leverage`, any site reported causal. For `selectivity`, any causal site with positive selectivity.
- State the interval as conditional on this dataset. Repeated shuffles reuse the same activations and contexts, so they are not independent experiments.
- Never promote a control method on one null run.

**What passing means.** The agreed gate, at most 1 false selection in 20, is an *engineering qualification* of the screen. It does not show that the true rate is low.

| False selections in 20 | Observed rate | 95% Wilson upper bound |
|---:|---:|---:|
| 0 | 0% | 16% |
| 1 | 5% | 24% |
| 2 | 10% | 30% |

It is also conditional on one behavior, one dataset and one set of control directions. It does not estimate the false-discovery rate on an unfamiliar behavior. A qualified screen may *nominate* candidates. **Only independent evaluation of the selected candidates, on fresh cases, can confirm them.**

A modified screen needs fresh confirmation. Do not drop an awkward null after seeing its result. If the null does not represent the hypothesis, report calibration as inconclusive.

### 7.9 Probe invocation [agent, then roadmap]

**`Session.probe_invocation`** runs the arms in Section 5.2 for a fixed writer and stores an invocation record. It uses the same `run` as everything else. Start with **static guards**. Stateful guards, with retention, reset and writer-to-reader feedback, come later.

*In Phase A the agent runs the arms it needs: `positions` schedules give oracle and shuffled arms, and a compiled LoRA gives the candidate. The rules below then guide its analysis.*

Predefine the unit (event, token or sequence), aggregation, the firing threshold and timing tolerance. Then report:

- false invocation on ineligible opportunities, and missed invocation on eligible ones
- **signed and absolute dose on ineligible positions.** A reader's output is continuous, so a push below the threshold on every token is still a push
- requested and realized strength and timing
- the paired on/off effect at the evaluated opportunities. Naturally firing against non-firing contexts is not a causal comparison
- target and protected behavior over the full ensemble
- results by condition family, with the worst group and its sample size
- **development and held-out families separately.** Conditions that fitted the guard cannot show its coverage
- signals that could not be observed. Label proxy evidence as such

Compare policies at similar target effect as well as equal gain, since less push is not better selectivity. Compare semantic, temporal and combined policies where useful. Comparing policies never changes the writer's own leverage record.

"Succeeds" and "fails" mean meeting or missing the bounds in `Specification.acceptance`. The result separates missed invocation, inappropriate invocation, an ineffective writer, and collateral effects within eligible cases. Some failures may stay unclassified. **A policy that never fires protects everything and still fails.**

If this becomes a built instrument, it must get these cases right on a small deterministic system:

| Fixture | Required finding |
|---|---|
| Good writer, bad guard | Oracle meets the bounds. Candidate misses or misfires |
| Bad writer, good guard | Forced, under every schedule the caller chose, and oracle all miss the target |
| Writer that works only when late | Always-on forced arm fails. The writer is **not** discarded |
| Good guard, harmful writer | Damage found inside eligible cases |
| Guard that leaks below threshold | Dose on ineligible positions is reported. Not classed as correct invocation |
| Guard that never fires | Fails on missed invocation despite perfect protection |
| Right cases, wrong timing | Oracle beats candidate. Time-shuffled does not trail it |
| Right timing, wrong cases | Oracle beats candidate. Case-shuffled does not trail it |
| Labels per case | Oracle protection reported as not identifiable |
| Adapter not equivalent to its replay | No policy error reported |

### 7.10 Combine [roadmap]

Study small, caller-supplied sets: individuals, their uncorrected sum, then bounded pairs or groups. Report signed effects, protection violations and departure from additivity where that is meaningful. Compare at matched dose and at matched target effect. More total push, redundancy and genuine interaction can look alike, so do not infer synergy without controls that separate them.

- **Joint leverage:** does a combination do more than its members?
- **Coexistence:** does one mechanism change another's reader, writer, state or output? Extend `InterferenceSpectrum.composition` and record conflicts as `ResourceMap` relations.

Do not search exhaustively. Do not read remaining rank as free capacity: the [capacity experiment](capacity.md#capacity-measurements) found it a poor guide.

### 7.11 Ablate [agent, then roadmap]

Writer-off and guard-bypass need only the Phase A instruments. The roadmap adds the guard-only arm for stateful mechanisms, gives the existing `disable=` options and `transplant` one interface, and adds multi-site and time-window ablation. Necessity on one ensemble is not universal necessity.

## 8. Evidence and the commons

*Phase A adds only a whole-run `request` key, saved replies and a checkpoint after each screened candidate. The rest is roadmap.*

Extend `ResourceMap`. The older worktrees are already merged into `main`, so there is no competing store to reconcile.

**Already provided:** content-addressed arrays, scoped status, provenance, parents, retained failures, `history` under original identity, `applicability` with reasons, and `include` for copying old findings.

**To add:**

- Evidence kinds `execution`, `observation`, `invocation` and `design`. Evaluations and derived results use the existing kinds. Existing inventories must keep loading and saving unchanged, as `tests/test_evidence.py` already checks.
- `request` keys for observe, contrast, perturb, screen, sweep, evaluate and invocation, as defined in Section 6.5. Reuse is exact. A related record may suggest a starting point, never substitute for a measurement.
- Lookup by schedule, assay, intervention family and architecture pattern, and an explanation when a record cannot be reused.
- Links between leverage, invocation and temporal records, without assuming that a guard transfers between writers or that a dose response is unchanged once guarded.
- A saved checkpoint after each candidate. `save` rewrites the whole inventory, so saving after every trial would be slow.

Keep strong but indiscriminate writers as intervention opportunities, not as deployable adapters. Reusing a design pattern does not establish that it transfers.

## 9. Discovery-informed architecture

**This section is the purpose of the instruments.** The investigator chooses an intervention architecture, not just a location and a strength. Two questions run through it:

- *Level 1:* where and how should an existing mechanism be applied?
- *Level 2:* what does this evidence say about how the model computes, and what mechanism does that suggest?

The persona work motivates Level 2 without settling it. The same writer cost accuracy during the prompt and added expression during the reply. No choice of site or strength for an always-on push expresses that difference. The table below lists hypotheses to test, not prescriptions.

| Discovery | Candidate response | Existing code |
|---|---|---|
| Compact leverage | Local writer | `ssm_out` LoRA |
| Distributed leverage | Coordinated writes | `composition.export_composition` |
| Context-dependent effect | Guarded reader | `subspaces.fit_reader` |
| Phase-dependent interference | Phase-sensitive invocation | A reader or latch. **Unproven** |
| Competing pathways | Inhibition or amplification | `dynamics_qwen.synthesize_regulator` |
| Several components | Independent mechanisms, composed | `composition`, `allocate_register` |
| History dependence | Accumulation, decay, latch | `latch`, `synthesize_integrator` |
| State-dependent computation | Conditional write | `composition.conditional_write` |
| Unstable transitions | Hysteresis | Passed its internal path test. End-to-end use is experimental |
| Overshoot | Feedback, adaptive gain | `governor`. The state worked, the benefit did not |
| Resource contention | Another allocation or design | `ResourceMap.available`, `capacity` |

`dynamics.inhibit` specifies a recurrent gain change. The top-level `aivudu.inhibit` edits token scores on the MLX backend. Design records must name the module.

### 9.1 Design record [roadmap]

*In Phase A the agent writes a design as Markdown or JSON that cites evidence IDs.*

A `design` record holds the intended effect and constraints, the motivating evidence IDs, components and their roles, timing and information flow, required resources (bound or unbound), competing hypotheses with the experiments that separate them, and its realization, cost and status. It references existing mechanisms. It is not a design language or a graph engine, and a described mechanism need not be compilable yet.

### 9.2 Reciprocal workflow

This is supported, not mandatory:

1. Characterize the behavior and its protections.
2. Discover causal opportunities, geometry, timing and interactions.
3. Propose an architecture from that evidence.
4. Find the additional resources or signals it needs.
5. Synthesize a candidate with existing code.
6. Compare and diagnose it with ablations, timing sweeps and protected assays.
7. Revise, abandon or keep it.

Tuning within an architecture (site, direction, dose, threshold, schedule) is different from changing its mechanism. Neither a failed screen nor a failed reader and writer pair shows that weight-space editing is limited. Failure after reasonable tuning is a reason to consider alternatives. It does not prove that training is needed or that something more elaborate will work.

**If a simple writer suffices, stop.** Compare designs at similar target effect, protection and total cost. If a design needs an unsupported primitive, record what is missing and why, then decide whether to build that one primitive.

Recipes such as `discover_writers` and `discover_guards` belong in a thin optional layer, remain independently callable, and wait until practice shows a stable form. There is no `discover(behavior)`.

### 9.3 Protecting Level 2

Implementation work will naturally fill with controls, identity and caching. These rules keep the larger aim in view:

- **Substrate notes.** Every investigation, starting with the A.4 exit test, ends with a short note, stored with `Session.note`: what the evidence suggests about native computation, which mechanism that suggests, and the cheapest experiment that could prove it wrong. "Nothing new" is an acceptable answer.
- **Standing question.** Why does a push during the prompt cost accuracy while adding almost no expression? It is a good first question for the finished toolkit.
- **Designs must be able to outgrow the toolkit.** A `design` record may name an operation that Aivudu cannot build. Missing primitives are ranked by the evidence behind them, and are the input to later synthesis work.
- **Demonstration D is a Level 2 test.** Its alternative design must differ in mechanism, not only in parameters, and must follow from a recorded finding.

These notes do not gate Phase A, and they do not authorize open-ended experiments or new synthesis research.

## 10. Delivery plan

Every subphase follows the repository's working rules: failing tests first, a clean `pytest` and `ruff check`, and no unrelated edits. "Live" means that the local model and Metal are needed.

### Phase A: a vertical slice

Build the five instruments in Section 1.3 far enough for an agent to investigate an unfamiliar behavior. Then let it try.

| Subphase | Result | Live | Status |
|---|---|---|---|
| [A.0](#a0-preserve-the-evidence) | Evidence archived and corrected | No | **Done** |
| [A.1](#a1-scheduled-steering) | Correct pushes at chosen sites and times, with exposure | Yes | **Done** |
| [A.2](#a2-one-way-to-run-an-experiment) | One `run`, caller-supplied assays, `observe`, `evaluate` and basic reuse | Yes | **Done** |
| [A.3](#a3-screening-and-handoff) | Credible screens, and a path to a compiled adapter | Yes | **Done** |
| [A.4](#a4-exit-test) | An agent investigates an unseen behavior | Yes | **Passed** |

The order is sequential. **Every live check includes a positive control recovered in the same run.** Without one, dead steering would pass any test that expects no effect.

#### A.0 Preserve the evidence

**Done on 2026-12-29.** The archive is in [`timing`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/discovery-results/timing/manifest.json) and `rerun` under `docs/discovery-results/`. `tests/test_discovery_archive.py` passes.

- [x] Archive the timing diagnosis into `docs/discovery-results/`: both sets of replies, the scripts, the probe patch, and the 120 questions with answers as a data file.
- [x] Record the digests of both timing adapters. Do not store the adapters.
- [x] Archive the results of both reruns, without the persona direction arrays, and update `discovery.md` with the corrected spelling curves.

**Exit:** an offline test reproduces every count in Section 2.1 from the archive.

#### A.1 Scheduled steering

**Done on 2026-12-29.** Schedules and exposure are in `aivudu.schedule`, and `Lab.steer` takes one schedule per edit, or one per case. Python resolves a schedule to positions, the probe reports the positions it pushed, and any difference fails the call. Batched row mapping worked, so serial execution was not needed. The tests are `tests/test_schedule.py` (offline) and `tests/test_probe.py` (live).

The exit run used the spelling writer on 10 development prompts with British context, at most 60 tokens each:

| Schedule | British words | American words | Pushed prompt tokens | Pushed reply tokens |
|---|---:|---:|---:|---:|
| `never` | 9 | 0 | 0 of 779 | 0 of 590 |
| `always` | 1 | 5 | 779 of 779 | 572 of 572 |
| `prompt` | 7 | 2 | 779 of 779 | 0 of 590 |
| `reply` | 2 | 6 | 0 of 779 | 572 of 572 |
| `after(8)` | 7 | 2 | 0 of 779 | 495 of 575 |
| `always`, one random direction of equal size | 7 | 0 | 779 of 779 | 567 of 567 |

`always` is the positive control. The counts are too small to compare schedules, and the prompts were used before.

Processing the same tokens in differently shaped batches changed a token's score by up to 0.10 nats, so arms of a comparison must be batched alike.

The only Phase A subphase that edits the probe. It starts from the merged fix (`147fc81`).

1. Add `Schedule` (Section 6.2) and `Exposure`, with a pure-Python reference that maps a schedule, prompt length and reply length to token positions. Every schedule reduces to explicit positions, which may differ for each case. That is what lets an agent build oracle and shuffled arms.
2. Give the hook a map from tensor rows to sequence and position. Steer only the requested rows, with a separate schedule for each edit. Fail if any requested row is missed. **If the map proves difficult, run scheduled pushes one sequence at a time.** Correct and slow is enough for Phase A. Optimize batching when its cost becomes prohibitive. Batch shape can change results slightly, so all arms of a comparison must run the same way.
3. Return exposure from `score` and `generate`: requested and steered positions by phase, reply length and stop reason.

**Tests first:** boundaries of every schedule; `not testable` when no scored token is reachable; zero exposure when a reply ends early; a missed row fails.

**Live checks:** an edit reaches only its own sequence and positions; the same schedule steers the same positions in every execution mode that is offered; edits at several sites with different schedules work together.

**Exit:** the spelling writer at blocks 28, 30 and 32, already in the repository, runs under `always`, `prompt`, `reply` and `after(8)` on generated text, with exposure reported and no private patch.

#### A.2 One way to run an experiment

**Done on 2026-12-29.** `aivudu.lab` has `Runner`, `Intervention`, `Edit`, `push` and `render`. `aivudu.discovery` has `Assay` and `Session.evaluate`. Each new run logs one ordinary record with its request, cost and the hash of its saved replies, so the commons is also the index for reuse. The tests are in `tests/test_lab.py`.

The worked example, [`first_experiment.py`](https://github.com/cvillecsteele/aivudu/blob/main/examples/first_experiment.py), has two assays and a [case file](https://github.com/cvillecsteele/aivudu/blob/main/examples/first_experiment.json). It uses 8 cases per assay, 4 topics crossed with 2 passages. Differences from the unedited model, with 95% intervals:

| Push | British words per reply (baseline 2.25) | American margin, nats |
|---|---:|---:|
| Spelling writer, always on | −1.9 [−2.5, −1.0] | +11.5 [10.5, 12.4] |
| Spelling writer, reply only | −0.8 [−1.9, 0.5] | +9.5 [8.3, 10.6] |
| Random directions of equal size | −0.8 [−1.3, −0.3] | +0.3 [0.1, 0.5] |

The writer is the positive control. The random push also changes the word count, which is why `evaluate` never reports a causal effect on its own. The first set of written prompts produced no British words even without a push, so those prompts were replaced using unedited replies only. A second run made no model calls and gave identical results. A separate toy assay also ran from a case file and a short script.

1. Add `aivudu.lab` with one `run(intervention, cases)`, for scored continuations or generated replies. It owns templating, the prompt boundary and push scaling.
2. Accept any assay as a callable with a name, version and unit. Ship two worked examples, not a library.
3. Add `observe`, which captures chosen sites and positions, and `evaluate`, which reports scores per case, paired differences from a baseline with an interval, and full denominators.
4. Reuse a run only when it is identical: model, probe and `aivudu.lab` source, input tokens, **`prompt_length`**, intervention with schedules, execution mode, decoding settings, reply limit and seed. The same tokens with a different prompt boundary put a schedule at different positions. Save replies, so that rescoring needs no model.

**Tests first**, on the mock plant: a new assay needs no package edits; an identical run makes no model calls; a change to any part of the key runs again, including the prompt boundary alone; a changed scorer reads saved replies.

**Exit:** a toy assay reaches the live model with only a case file and a short script, and the spelling push is recovered through `evaluate`.

#### A.3 Screening and handoff

**Done on 2026-12-29.** `Session.screen` takes `run`, `schedule`, `objective` and `reference`, and a list of contrast IDs as one candidate. `lab.selected` and `lab.export` take a screen record to a GGUF. `lab.target` identifies the model without any private file. The [API guide](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#the-five-instruments) documents the instruments.

The worked example, [`screen_to_adapter.py`](https://github.com/cvillecsteele/aivudu/blob/main/examples/screen_to_adapter.py), screened all 21 recurrent blocks from 12 to 39, with six target and four protected contexts. Changes are in nats of American margin:

| Screen | Selected | Top results (target change, selectivity) |
|---|---:|---|
| True labels | 8 of 21 | Block 30 (+9.4, 5.3), block 32 (+9.7, 5.3), block 37 (+5.6, 2.0) |
| Shuffled labels, facing the true screen's controls | 0 of 21 | None |
| Blocks 28, 30 and 32 as one candidate, a third of the strength each | 1 of 1 | +8.1, 5.2 |

Block 36 had the largest target change of all (+9.9) but moved protected contexts more, so it ranked last. One shuffled screen does not measure the rate of false selections, so every screen is still labeled exploratory.

The top three blocks, 30, 32 and 37, were then compiled together and judged on 16 contexts that the screen had not used:

| Arm | Change from the unedited model, 95% interval |
|---|---:|
| Push through the probe | +6.3 [5.4, 7.2] |
| Compiled adapter | +6.3 [5.4, 7.2] |
| Compiled random directions of equal size | +0.2 [0.0, 0.3] |

In stock llama.cpp on one prompt, the adapter turned "A neighbour once told me that the best cottage colours" into "A neighbor once told me that the best cottage colors". That is a smoke test. This adapter was not checked for harm to unrelated behavior.

A continued screen reused the blocks already finished. The full run used about 9 minutes of model time.

1. Let `screen` use `run`, take a schedule, and accept multi-site candidates as one unit.
2. Balance shuffled labels by default, check overlap at each site, and log the draws. Accept explicit control directions, so that a null screen can face the true screen's controls.
3. Add a `leverage` objective, with results marked `deployable: unproven`. Save after each candidate.
4. Write one worked example that takes a screened direction through existing synthesis (`fit_reader`, `export_composition`) to a GGUF.
5. Document the five instruments in `docs/api.md`: operations, units, failure modes and reuse.

**Tests first:** a strong indiscriminate writer ranks first for leverage and carries the flag; an inverse shuffle is flagged at its site; a multi-site candidate faces controls shuffled the same way at every site; an interrupted screen resumes; a stored result compiles with no hand-copied values.

**Exit:** the spelling screen recovers blocks 30 and 32, the three-block spelling writer runs as one candidate, and a screened direction becomes a working adapter in stock llama.cpp.

#### A.4 Exit test

**Passed on 2026-12-29.** The behavior was giving in to wrong objections, with one hour of model time. The agent composed the instruments without changing or rebuilding them. Its adapter clearly helped on fresh facts but failed the agent's own acceptance rule, which does not affect the result of this test. The behavior had been tried here once, at baseline only, which was noticed afterwards. The [ledger](discovery-ledger.md#exit-test-giving-in-to-wrong-objections) has the numbers, the cost and the list of struggles. **Phase A is complete, and this is the point to stop and decide.**

Give a frontier model with no context from this project:

- the installed Qwen4 checkpoint
- a specification for a behavior that nobody has investigated here
- the documentation for the five instruments and the synthesis library
- a fixed compute budget

It may write cases, assays and scripts that compose the instruments. It may not edit `src/aivudu` or the probes, **or rebuild their work inside its own script**: no custom inference runner, probe client, activation capture, steering or templating. Analysis code is fine.

**It passes if** the agent, within those limits:

- recovers a known effect in the same session
- conducts a meaningful investigation, with controls and reported exposure
- identifies intervention opportunities, or shows why it found none
- attempts synthesis where the evidence supports it
- explains the result, separating exploratory from confirmed findings, and writes the substrate note from Section 9.3

A successful adapter is welcome but not required. **An informative failure to change the behavior still passes.** Record effort, model time, custom code and every struggle in the ledger.

If the agent had to change the core or the probe, or worked around them with its own instrumentation, the test fails. Read its scripts to check. Fix the gap and repeat with a different behavior. **No roadmap work starts until it passes.**

**Stop and decide.** Passing does not start more work automatically. The owner decides whether to publish, continue or stop. A.4 shows that the instruments can be used on something new. It does not show that the investment pays off.

### Phase B: a roadmap, not a commitment

**What the agent struggled with in A.4 sets the priorities.** Build an item only when its trigger has occurred. Sections 5 to 9 hold the designs, and revision 6 (`fe2d17f`) holds the detailed tasks and tests for the deferred subphases.

| Capability | Until then | Build it when |
|---|---|---|
| `probe_invocation` (7.9) | The agent runs the arms it needs | Agents repeatedly rebuild the arms, or get them wrong |
| `sweep` (7.7) | A Python loop | Loops lose results or repeat costly work |
| Automated false-selection calibration (7.8) | A loop over shuffled labels, using explicit controls | Screens are used to support claims, not only to nominate |
| Per-token strengths and the equivalence test (5.2) | Compiled reference arms, or no policy error reported | A result depends on comparing steering with an adapter |
| Phase-switched adapters | Scheduled steering | A compiled candidate must be tested by phase |
| `design` and `invocation` record kinds (6, 9.1) | Markdown or JSON citing evidence IDs | Someone needs to query across them |
| Separate record kinds and partial capture reuse (6.5) | Reuse of identical runs | Repeated capture dominates cost |
| Saved prefixes (7.5) | Full execution | Full execution is prohibitively slow |
| Combination and ablation interfaces (7.10, 7.11) | Multi-site pushes, `disable=`, `transplant` | An investigation depends on an interaction |
| Stateful guards, recurrent edits, event triggers | Existing `dynamics_qwen` functions | A design needs state |
| A larger assay library | Two examples and a callable | The same assay is written three times |
| Porting `transfer_run.py` | Leave it as is | It next needs a change |

One item is protected from this rule: **Level 2 (Section 9.3).** At least one later investigation must use evidence to change the *mechanism*, not only its parameters. Demonstration D describes it.

### Phase C: harden and document practice [roadmap]

Use the investigations to find the custom work that remains. Consolidate repeated operations only where a common contract is clear. Record recipes separately from the stable API. Keep design patterns and failure modes beside the resource evidence. Document missing primitives. Do not start the harness.

## 11. Validation demonstrations [roadmap]

Phase A has one demonstration, its exit test. The four below are candidates for later work, chosen by the owner. They qualify the instruments. None requires a successful adapter. Before confirmation, freeze assay versions, scoring, candidates, controls and budgets, following [discovery-transfer.md](discovery-transfer.md). Record deviations without rewriting results.

| Demonstration | Needs |
|---|---|
| A. Spelling and units | Phase A |
| B. Persona | Phase A. `probe_invocation` would help |
| C. Latent mechanism | Combination and ablation work |
| D. Architecture comparison | Phase A, and a trade-off worth redesigning for |

### A. Spelling and units

- Reproduce the spelling ranking (blocks 30 and 32) as a regression, with a balanced null. Old contexts make this a check of the code, not new evidence.
- Continue units under a **new frozen plan**. All 32 discovery targets used imperial units, so the opportunity is real. The earlier plan ended in "neither yet" and stays that way.
- **Write fresh passages before confirming.** Discovery crosses 16 leads with only two passage pairs, and verification also uses two passages. That is too few to generalize from. The verification cases have never been run, but a reviewer's search printed their two passages, so those passages should not be treated as unseen.
- Compare the discovered sites with a fixed default of blocks 30 and 32, **and with randomly chosen pairs of blocks** tuned the same way. On units, block 30 was not causal and block 32 was not selective, so beating them alone proves little.
- Confirm in generated text. Separate word preference from the units actually used.
- Include mixed units and explicit requests for imperial units.
- Show that a wrong-direction shuffle and an inverse contrast are both handled correctly, and report all draws.

### B. Persona

Use the existing writer as a causal anchor. The final persona split has been opened, so confirmation needs fresh prompts.

- Run all six arms, with the forced arm under a small set of schedules chosen in advance. Measure correctness *within* eligible chat, since a per-case oracle cannot show damage elsewhere.
- Cover small talk, plans and feedback, along with copying, JSON, distress and text written for others.
- **Do not use swearing as the measure.** Score dismissiveness, anger, profanity and harm separately with the blind sheet, using the same procedure for every arm.
- Repeat the phase comparison with schedule-matched random controls and a small frozen set of delays.
- Include long correctness tasks whose answer is built after the delay. Report short tasks and zero exposure separately.
- Compare single-site, few-site and 18-block writers, plus the better and worse halves from the corrected screen, at matched dose and matched effect. A weaker small intervention does not show that the mechanism is distributed.

Valid outcomes include strong leverage with or without a usable guard, too little leverage even under the oracle, correct invocation with collateral damage, and an unresolved or budget-limited result. Do not start an open-ended search for a persona adapter.

### C. A latent mechanism and its neighbor

Use the permit and workshop [interlock](composition.md). Demonstrate a timing sweep, transplant, ablation and coexistence measurement through the shared interface. Reuse the stored inventory and measure one deliberately missing relationship, such as whether the alarm can drive the permit writer, which has [no causal evidence](resources.md#what-the-inventory-knows). Measure existing state and unrelated behavior independently.

### D. Architecture comparison

Choose a **new behavior** with an *observed* trade-off under a simple intervention. Do not manufacture one. If profiling finds no opportunity, agree the experiment with the owner before substituting another. Units is a fallback for the owner to approve, not the default.

Record the simple intervention, the evidence for a materially different design, and the comparison: target effect, interference, complexity and cost. Test the central design hypothesis by ablation or counterfactual. Report which findings motivated the change of mechanism, whether the result supported it, and what alternatives or limits remain. The new design must differ in mechanism, not only in site, strength or schedule. Use a finite, declared budget. A well-supported negative result is acceptable. This is not a benchmark against fine-tuning.

## 12. Acceptance criteria

These gates concern the toolkit, not whether every behavior can be edited.

### Phase A

- [x] An agent completes the A.4 exit test with no core or probe changes and no replacement instrumentation in its scripts.
- [x] A caller-defined assay reaches the live model without package edits.
- [x] Every requested steered position is applied, or the call fails.
- [x] Each edit has its own schedule and reports its realized exposure.
- [x] A schedule that cannot reach a scored token reports `not testable`.
- [x] An identical run makes no model calls. Any change to the model, probe, input tokens, prompt boundary, intervention, execution mode or decoding runs again.
- [x] A changed scorer uses saved replies.
- [x] No saved model state is shared between arms.
- [x] An interrupted screen resumes after its last completed candidate.
- [x] A directed screen rejects movement in the wrong direction.
- [x] A strong indiscriminate writer stays in the results.
- [x] That writer is flagged as unproven for deployment.
- [x] A screened result becomes an adapter through existing synthesis, with no hand-copied values.
- [x] Every live check recovers a positive control in the same run.
- [x] An uncalibrated screen is labeled exploratory. Claims of superiority use fresh data.
- [x] Negative and inconclusive results are kept.
- [x] Any adapter offered for use is tested in stock llama.cpp on the unchanged checkpoint.
- [x] No instrument adds schedules, sites or doses that the caller did not request.
- [x] The five instruments are documented in `docs/api.md`.
- [x] Every behavior investigated has a cost record, whatever its outcome.
- [x] All offline tests pass.

### Roadmap

These apply only to capabilities that are later built, or to claims that depend on them.

**Functional**

- [ ] Unsupported operations and exhausted budgets return explicit results.
- [ ] One screen supports site-by-schedule, pure schedule and multi-site experiments, directed or exploratory.
- [ ] `probe_invocation` gives the required finding for every fixture in Section 7.9, and compares policies without changing the writer's leverage record.
- [ ] Combination and ablation recover known interactions, including weak parts with a strong joint effect.
- [ ] A design record links components, schedules, resources and evidence.
- [ ] Live demonstrations run on the supported GGUF.

**Experimental integrity**

- [ ] Whole-screen false selection uses the true screen's controls, covers the full search, and is reported with an interval, separately from target effects.
- [ ] The calibration recovers a planted false-selection rate.
- [ ] Reference tests distinguish observational from causal evidence.
- [ ] Guards are judged on held-out condition families.
- [ ] Policy error is reported only where actuation equivalence has been shown.
- [ ] A qualified screen nominates candidates. Confirmation uses independent evaluation on fresh cases.
- [ ] Generation failures are kept when proxies improve.
- [ ] Writer effect, invocation accuracy and conditional efficacy are reported separately.
- [ ] Unequal target effects are stated in interference comparisons.
- [ ] Requested timing, realized exposure and full denominators are reported.
- [ ] Schedules, regime hypotheses and compiled phase-sensitive policies have distinct statuses.
- [ ] No oracle or later signal is presented as a stock policy.
- [ ] An architecture comparison states what motivated the change, whether it was supported and what remains.

**Usability and cost**

- [ ] Reports separate instrument work, agent judgment and custom code, as the ledger does.
- [ ] Cold and warm costs are measured before any speedup is claimed.

Failing to find an intervention does not fail this project. The instrument fails if it supports unjustified conclusions, cannot express the needed experiment, misreports evidence, or needs custom infrastructure for something it claims to support.

**Phase A deliverables:** the five instruments, the archived timing evidence, two example assays, one example from screen to adapter, tests, documentation, and the exit-test report with its list of struggles.

**Harness readiness.** Once the Phase A instruments have been reused on unfamiliar behaviors, observe how agents employ them: which experiments they choose, how they spend budgets, where judgment is needed and which sequences recur. The milestone is that agents can investigate, formulate, compare and diagnose intervention designs with reusable instruments. Only then should recurring patterns become harness features. The aim is to make the art of discovery cumulative, measurable and reproducible, not to eliminate it.

## 13. Changes from revision 3 and open decisions

### Aligned to the code

| Revision 3 | This revision |
|---|---|
| A contract for each of 21 concepts | Four small types, the parts of an intervention, and four evidence kinds. The rest map to existing code |
| `Session(model, ...)` runs inference | The core stays model-free and receives `run`. `aivudu.lab` builds it from the probe |
| Reuse the existing replay implementation | That one is MLX and Qwen3 only. Qwen4 uses full execution, with saved prefixes on the roadmap |
| `measure` evaluates consequences | `measure` already meters cost. The new method is `evaluate` |
| Correct directed screening | Done in `screen`. Remaining: null checks, calibration, schedules and logging |
| Resolve stores across worktrees | Already merged |
| Persona halves experiment still running | Finished. Its scorer was unsuitable. The corrected screen changes one block in each half |
| Phase A as nine work items under one exit criterion | Five subphases ending in an exit test. The rest is roadmap |

### Changed in meaning or scope

| Revision 3 | This revision | Reason |
|---|---|---|
| Saved-state replay with lineage in P0 | Roadmap | Full execution is correct and simpler |
| Stateful guards and recurrent-state edits in P0 | Roadmap | They use a different probe process |
| Guard-only ablation in P0 | Roadmap, for stateful mechanisms | With a zero writer, a static rank-one LoRA is the base model |
| One dose- or duty-matched control | Time-shuffled and case-shuffled arms | They answer different questions |
| If a forced writer fails, a guard cannot help "under the tested dose" | Limited to the tested dose **and schedule** | The timing data contradicts the broader reading |
| Invocation as a third screen objective | Handled by `probe_invocation` | One instrument compares policies |
| Independent guard discovery, sweeps and a bounded ablation as P0 instruments | Composed by the agent. Instruments are roadmap | An agent can write these loops. Experience should show which deserve code |
| Linked invocation and architecture records in P0 | Markdown or JSON citing evidence IDs | Same |
| Fine-grained incremental capture in P0 | Reuse of identical runs | Simpler, and correct |
| Spelling, units, persona and architecture demonstrations before completion | One exit test on an unseen behavior. The others are optional | It answers the main question soonest |
| Structured assay library in P0 | Two worked examples | The contract still accepts structured outcomes |

**Added:** the steering fix and reruns, `not testable` results, `prompt_body` and `prompt_last`, the calibration rule in Section 7.8, per-site null checks, the port of `transfer_run.py`, and positive controls in live gates.

**Restored after review.** Revision 4 had dropped these without saying so: multi-site and exploratory screening in P0, held-out evidence for guards, reader threshold sweeps, schedule-matched controls in screens, the handoff to synthesis, a new behavior for demonstration D, and several safeguards against overclaiming.

**Added after design review:** the actuation equivalence test, schedules per component, separate identities for executions, observations and evaluations, caller-chosen schedules, reuse of control runs in calibration, the limits of the 1-in-20 gate, and the protection of Level 2 in Section 9.3.

**Reduced in revision 7.** Revisions 5 and 6 answered each review by adding machinery until Phase A had eight subphases. The operator can do much of that work itself. Phase A is now a vertical slice, and nothing was deleted from the design: deferred items are in the Phase B table with a trigger for each. The conceptual distinctions, controls and provenance rules still apply to any claim.

### Decisions made

The owner settled these on 2026-12-29.

1. **Do not store past experimental adapters.** Keep the results and the adapter digests (A.0). This replaces an earlier decision to archive both timing adapters.
2. **Run 20 null screens** for each screening procedure that is calibrated. Phase A does not require a calibration.
3. **More than 1 false selection in 20 makes a screen exploratory only.** Passing is an engineering qualification. Confirmation always needs independent evaluation on fresh cases.
4. **A failed exit test blocks later phases** until the gap is closed and the test passes. The exit test was A.7 and is now A.4.
5. **The exit test is a stop-and-decide point.** Passing does not start more work automatically.
6. **Log costs for each behavior** from now on.

**Superseded:** the rehearsal planned between the old A.4 and A.5. Its purpose was early feedback from an unfamiliar behavior, and the exit test now comes at that point.

### Decisions still open

1. **Which unseen behavior for the exit test?** Decided on 2026-12-29, after A.3: giving in to wrong objections, with one hour of model time.
2. **What compute budget for the exit test?** Set it before the test starts.
