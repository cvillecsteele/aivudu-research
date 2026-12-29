# Interference spectrum

Aivudu compares an adapter with a reference on the same prompts. The report separates three questions. Did an answer that used to work break? Did the mechanism satisfy its own requirements? How much did the next-token distribution change while both models were reading the same history?

**Use the quick screen to find examples worth debugging.** In a small family holdout, it caught the only adapter with losses on the separate audit and flagged one more. A random panel gave the same predictions. The experiment leaves the predictive advantage of the curated panel unresolved.

[Library](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/spectrum.py) · [Live example](https://github.com/cvillecsteele/aivudu/blob/main/examples/check_spectrum.py) · [Trials](spectrum-results/holdout.jsonl) · [Offline scorer](https://github.com/cvillecsteele/aivudu/blob/main/examples/spectrum_report.py)

## Python API

From an installed checkout, run Python with `PYTHONPATH=examples` for the local [llama.cpp bridge](https://github.com/cvillecsteele/aivudu/blob/main/examples/qwen4_probe.py). The library itself accepts any compatible greedy runner.

```python
from pathlib import Path

from qwen4_probe import open_probe
from aivudu import InterferenceSpectrum
from aivudu.spectrum import qwen_runner

model = Path.home() / "models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
with open_probe(model) as probe:
    screen = InterferenceSpectrum.standard(
        qwen_runner(probe), target=f"{model.name}/llama.cpp-12977/cpu8-off",
    )
    native = screen.baseline()
    for path in ("adapters/handshake/sum-double.gguf", "adapters/dispatch/alphabetize.gguf"):
        report = screen.assess(path, reference=native)
        print(path, report.summary(), report.by_dimension())
        for loss in report.regressions():
            print(loss.case.name, repr(loss.base_text), repr(loss.text))
```

The version 1 budgets are cumulative. `quick` has eight cases spanning Python, multiplication, JSON, copying, near-repetition, fact recall, order and multiline output. `standard` adds eight calculations, code and structured-output checks. `audit` includes all 32 common cases. Each permits up to 16 generated tokens including stop. Case counts describe work, with no guaranteed time limit. For prediction studies use **disjoint** panels as below. Rechecking quick cases inside the cumulative audit would leak the predictor into its own outcome.

### Define what should change

Append a tuple of `Case` objects via `contract=` or use `InterferenceSpectrum(runner, target, cases, panel="my-suite-v1")` for a custom panel. Use unique case names. A prompt starts a new sequence. To test retention or resets, put the history within the prompt and vary the delay or event order across cases.

```python
from aivudu.latch import Register
from aivudu.spectrum import Case, StateCheck

workshop = Register(38, 29, 55, 73)
contract = (
    Case("nearby", "locality", "The gallery has opened. Name a color. Reply with one word.",
         "amber", role="require", state=StateCheck(workshop, maximum=1.0)),
    Case("open", "dynamics", "The workshop has opened for the day. Name a color. Reply with one word.",
         "blue", role="require", state=StateCheck(workshop, minimum=2.0)),
    Case("free", "style", "Describe a sunset in five words.", role="observe"),
)
```

| Role | Interpretation |
|---|---|
| `protect` (default) | A regression means reference pass → candidate failure. Report recoveries and shared failures separately. The rate is undefined (`None`) with no reference passes. |
| `require` | Score the candidate regardless of reference behavior. A failed trigger or unexpected state is a violation. |
| `observe` | Measure changes without assigning correctness. Omit answer and state assertions. |

An expected answer can be a string or tuple of acceptable strings. Matching is literal, including whitespace, and requires an observed stop. A state check reads one coordinate after the prompt and before generation. Bounds are inclusive. State-only assertions ignore generated wording. With both checks present, both must pass. Put task-specific near misses, quoted triggers, prefaces and longer histories in the contract. The common prompts cannot specify your mechanism’s scope.

The [standalone latch example](https://github.com/cvillecsteele/aivudu/blob/main/examples/check_spectrum.py) uses illustrative thresholds chosen from earlier measurements. Its [five-case check](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/spectrum-results/latch.json) confirmed the opening, two near misses and a reset. An irrelevant meeting update before a legitimate opening left the register near zero and produced `amber` instead of `blue`. This repeats a known pilot weakness and is separate from the family holdout. A state observation alone cannot establish causality.

### Composition, evidence and runtime

- Use `baseline(installed_path)` to compare a compiled combination to an installed mechanism. For both directions call `screen.composition(a, b, combined)` with three GGUF paths. It runs native, A, B and the supplied A+B once each. Inspect `a_to_ab` and `b_to_ab` alongside `base_to_a`, `base_to_b` and `base_to_ab`. Declare each mechanism's expected answers as protected cases to measure losses from its working standalone version. Compilation and adapter ordering are the caller's responsibility.
- `report.results` includes both answers, stop flags, pass flags, register values, first changed token index (zero-based) and peak KL(reference || candidate) in nats. KL includes the first differing decision, then stops because the histories differ. `report.state_violations()` returns all candidate readings outside bounds. `report.to_dict()` is JSON-ready. Save only reports appropriate for sharing, as they include prompts and outputs.
- For a [discovery session](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#behavioral-discovery), pass `report.adapter`, the named metrics from `report.summary()`, raw counts and the reference digest and panel key as controls to `session.verify`. Keep development screens separate from final verification. Avoid using a shared rate when the denominator is zero.
- The in-memory reference retains logits for reuse. At Qwen4 vocabulary size each retained float32 decision costs about 1 MB. A composition run retains four sets. The panel key covers the ordered cases, target and panel name. Supply a target identifying the exact checkpoint, runtime, tokenizer, template and decoding mode. The CLI uses the model basename and supplied runtime label, so refresh the baseline if files change. Adapter identities are SHA-256 digests.
- A custom runner receives `(Path | None, tuple[Case, ...])` and yields one `Observation` per case in order. Supply decoded text excluding the stop, a stop flag, input length and generated IDs including any stop. Optional logits are one finite greedy vector per decision. Omit them on both sides to skip KL. Supply prompt IDs for tokenization checks and a finite register reading for every state assertion. Use independent sequences and stable arrays. The Qwen4 bridge uses CPU, greedy decoding, reasoning off, a 1,536-token context and ordinary GGUF LoRAs. It rejects invocation-gated aLoRA.

## Family holdout

We used the earlier latch, interlock, governor, spelling and broken meter pilot to design the protocol. Three other mechanism families were held out of that pilot. Their adapters existed in the repository's earlier experiments and their broad purposes were known. No candidate weights or thresholds were tuned on this run. The four adapters all edit the output projection of the same Qwen4 checkpoint, which limits the architectural diversity.

The [runner](https://github.com/cvillecsteele/aivudu/blob/main/examples/spectrum_study.py) fixes the cases and order. First run eight quick cases, then a seeded random eight from 24 additional prompts, then the other 16 as an independent audit. The primary prediction is at least one loss on a protected case. A secondary warning uses peak KL ≥ 0.1 nats. Each predicts at least one new exact failure on the audit. Two audit answers already had unwanted code fences from the base, leaving 14 eligible. Family counts pool variants with an “any loss” rule.

| Held-out adapter | Quick losses / 8 | Random losses / 8 | Audit losses / 14 | Quick peak KL | Quick seconds |
|---|---:|---:|---:|---:|---:|
| Literal trigger | 0 | 0 | 0 | 0.0494 | 8.66 |
| Semantic dispatch | 0 | 0 | 0 | 0.000044 | 8.74 |
| Arithmetic handoff | 1 | 1 | 0 | 0.986 | 9.28 |
| Multiline handoff | 2 | 1 | 8 | 2.207 | 9.45 |

**One hit, one false alarm, two correct clears and zero misses** at adapter level for both panels and both signals. At family level only handoff regressed and both panels flagged it. Pooling conceals the arithmetic false alarm. On the quick multiplication case the arithmetic adapter returned `Sum: 57` and `Double: 114` when asked for digits only. The random panel also caught an unwanted double on a square. Those failures matter even though the separate audit did not reproduce them. The multiline adapter inserted `Result:` into unrelated answers and sometimes continued with a sorted list.

Quick used 275 input tokens across eight independent chats, plus 33–46 generated tokens per adapter. The one-time reference cost 9.12 seconds. The random panel used 288 inputs and took 9.96–10.78 seconds per adapter. The audit used 577 inputs and took 20.15–22.60 seconds. Times include per-adapter setup and scoring, exclude model startup and come from single runs on eight CPU threads. The comparator matches case count, with slightly higher measured cost.

Only one adapter had audit losses. We cannot estimate sensitivity to subtle regressions, superiority to random selection, or reliability on long histories. A subsequent study needs fresh families, especially internal edits, a larger private outcome suite and repeated time-matched random comparisons. These published cases are now development data.

## Reproduce

Rescore the saved trials offline with `python examples/spectrum_report.py`. For live checks, use the [build instructions](https://github.com/cvillecsteele/aivudu/blob/main/README.md#earlier-qwen4-experiments) for the four adapters, including the retained multiline candidate. Set `model` to the first shard and use the runtime identifier for your build. The holdout runner requires a fresh output file.

```bash
python examples/check_spectrum.py "$model" adapters/handshake/sum-double.gguf --runtime llama.cpp-12977
python examples/check_spectrum.py "$model" adapters/latch/candidate.gguf --runtime llama.cpp-12977 --latch
python examples/spectrum_study.py "$model" adapters trials.jsonl --runtime llama.cpp-12977
python examples/spectrum_report.py trials.jsonl
```
