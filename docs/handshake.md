# Handing control back after a native answer

The [Qwen4 example](https://github.com/cvillecsteele/aivudu/blob/main/examples/gguf_handshake.py) lets the model add two numbers, then asks it to double the result. The user supplies only the addition problem. The rank-six GGUF adapter writes the labels and controls termination. Its writers have zero weight on all digits. One greedy generation performs both operations.

## Run it

Use the [Qwen4 setup](gguf.md) with both shards in the same directory. From the project root, build and verify the adapter if you do not already have it.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
adapter=adapters/handshake/sum-double.gguf
.venv/bin/python examples/gguf_handshake.py "$model" adapters/handshake
```

For a single stock llama.cpp generation, run

```bash
AIVUDU_MAX_TOKENS=24 examples/try_gguf.sh "$model" \
  'Add 12 and 18. Reply with digits only, no working.' "$adapter"
```

The base model answered `30`. The adapted model answered

```text
Sum: 30
Double: 60
```

[The intervention check](https://github.com/cvillecsteele/aivudu/blob/main/examples/check_handshake.py) uses the same question and pre-fills a deliberately incorrect assistant prefix, `Sum: 31`. In the local check the model continued with `Double: 62`. This provides evidence that the next operation used the intermediate value. It also demonstrates that an error can propagate. A fourth run used a paraphrase, “What is 37 plus 26? Give only the digits.” and produced 63 followed by 126.

```bash
.venv/bin/python examples/check_handshake.py "$model" "$adapter"
```

## The mechanism

[`compile_handshake`](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/handshake.py) takes a frozen-model observer, tokenized instructions and prompts, protected prompts, a stop ID and optional alternate boundary IDs. It uses no answer key. During construction, it inserts each instruction and follows the model's own greedy choices until the model prefers a boundary. An empty span or a missing boundary at the horizon raises `SynthesisError`. The example accepts chat stop and the single newline token. Choose boundaries that cannot legitimately occur inside the intended body.

The compiler projects each reader away from the native token decisions, other writes and protected trajectories. At the first return, the reader boosts the newline starting the second instruction. Two more channels write `Double` and `:`. The last return boosts chat stop, including cases where the model wanted to continue with another line. The first instruction costs two channels. The exported file contains only LoRA factors on `output.weight`. At inference the decoder performs no boundary checks or substitutions.

For another task supply your own markers and representative prompts. The observer's `step(ids, start=True)` resets model history, consumes IDs and returns the final hidden row and logits. Later steps extend that history. The local bridge is in [qwen4_probe.py](https://github.com/cvillecsteele/aivudu/blob/main/examples/qwen4_probe.py).

```python
from aivudu.handshake import compile_handshake

plan = compile_handshake(
    observer, markers, prompts, protect=controls, stop=eos, breaks=(newline,), max_native=20
)
full = plan.gguf("qwen4exp")
ablated = plan.gguf("qwen4exp", disable_return=0)
```

- `plan.calls` records each calibration span and the native token that would have ended it.
- `plan.scores(rows)` reads the continuous strength of each return from final hidden rows. The construction target is one at the corresponding boundary and zero elsewhere. These scores are not probabilities.
- `disable_return=0` removes only the writer initiating the second instruction. The rest of the adapter stays intact.

## Local evidence and limits

Ten example additions and eight control prompts supplied the construction states. Six new additions with one- through four-digit sums were checked independently. In all six, the model produced both correct numbers and stopped. Removing the first return made all six stop immediately after the sum. Four fresh control prompts matched their base continuations exactly.

Replaying the edited prefixes through the frozen model confirmed that it preferred chat stop at each first return and that every digit and intervening space in the two values matched the native next-token choice (43 decisions). The first return reader scored 0.85–1.06 at those boundaries. Its largest absolute score elsewhere in those six trajectories was 0.104 rounded up. Two final returns redirected a native newline to chat stop.

The local files `adapters/handshake/report.json` and `stock-llama.json` record the generation checks and separate stock CLI checks, respectively. Compare their SHA-256 fields to the adapter when rebuilding. The builder exports only after passing its own checks and writes a separate failure report on a failed comparison.

These results cover short, single-turn arithmetic on one checkpoint, with reasoning off and greedy decoding. A model can intend to stop with a wrong or incomplete answer. A line break can occur halfway through a longer operation. The soft readers can miss a boundary or activate on an unrelated input. New operations, sampling modes and longer contexts need their own tests.

## Multiline handoffs on unseen inputs

For explicit activation and isolation of unrelated requests, see [selective invocation](invocation.md). That experiment uses a separate GGUF file with runtime gating.

[The multiline example](https://github.com/cvillecsteele/aivudu/blob/main/examples/gguf_multiline.py) uses one rank-eight output-layer adapter. It supplies `Result:\n` and `\n\nSorted:\n`. Qwen4 generates both lists. Construction uses six examples of translation or domain extraction and five protected prompts. No sorting answer key enters synthesis. All prompts in the evaluation set differ from the construction prompts.

Leave `breaks=()` to wait for chat stop. Every internal newline is then an ordinary native decision. The compiler still rejects a span that reaches the horizon without a boundary. The example allows 32 native tokens per call and 72 total tokens at verification. The first decision proved sensitive to phrasing on development probes, so this example uses `entry_margin=20` instead of the shared margin of 10. This changes the first writer's gain alone. The adapter uses a soft start condition. The word “Batch” has no special enforcement.

### Audit a new call

Run free generation with the adapter first. Then switch the observer to the frozen model and pass it the original prompt IDs and the actual free generation IDs, including stop.

```python
audit = plan.audit(observer, prompt_ids, generated_ids)
print(audit.passed, audit.first_difference)
for span in audit.calls:
    print(span.call.tokens, span.call.boundary, span.strength, span.peak_inside)
```

The observer independently generates a reference by inserting each marker when the base prefers a boundary. The edited tokens never steer that reference. A passing audit means the whole edited sequence matches the reference, including its native choices, marker positions and terminal stop. On failure, `first_difference` is the zero-based index of the first mismatch. The per-call measurements come from the reference even on a failed run. They give the return score at the boundary and its largest absolute value inside the native span. Check content separately.

### Local test on the split Qwen4 model

| Fresh operation | Lines per list | Exact handoff audit | Correct lists |
|---|---:|---|---|
| Translate into Spanish | 2 | Yes | Yes |
| Translate into Spanish | 5 | Yes | No. Native sort put fuego before flor. |
| Extract email domains | 3 | Yes | Yes |
| Retrieve capitals | 4 | Yes | Yes |
| Pluralize nouns | 3 | No. The first token skipped the marker. | No sorted list |

The four passing handoffs preserved 72 native tokens including 20 internal newlines. Reader strengths at their eight boundaries ranged from 0.899 to 1.163 rounded outward, and peak absolute strength inside those spans stayed below 0.338. Disabling the first return left the five-line translation intact and removed sorting. The pluralization case skipped entry with either version, so its ablation gives no evidence about the return.

Two of three unrelated controls matched. On “Translate good night into Spanish.” the adapter stopped after the greeting while the base continued with an explanation. Removing the final stop writer alone did not fix it. The first return writer also lowered the base model's preferred double newline. The result is a **research candidate** that failed the full verification policy.

Separate stock llama.cpp checks showed that supplying the opening marker allowed pluralization and sorting to finish. Fresh translation and first-name extraction both worked without prefilling. Replacing `estrella` with `zapato` in the intermediate translation changed the second list to `blanco, noche, zapato` in that order. The two lists can depend on each other even when the first is wrong. These short lists share a prompt format. Longer prose, nested formats and arbitrary completion criteria remain open.

### Reproduce

The local directory `adapters/multiline/` contains `list-sort-candidate.gguf`, `failed-report.json` and `stock-llama.json`. The SHA-256 fields identify the same adapter. With the model path defined as above, try it with

```bash
candidate=adapters/multiline/list-sort-candidate.gguf
AIVUDU_MAX_TOKENS=72 examples/try_gguf.sh "$model" \
  $'Batch: Extract each first name, one per line in lowercase. No bullets or commentary.\nVera Bell, Ian Lane, Ada Brown' \
  "$candidate"
.venv/bin/python examples/check_handshake.py --multiline "$model" "$candidate"
```

To rebuild the experiment run `.venv/bin/python examples/gguf_multiline.py "$model" adapters/multiline --keep-candidate`. A failed check returns a nonzero exit code even when retaining a candidate. Without the flag a failure writes only the failure report.
