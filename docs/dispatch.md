# Semantic dispatch with an ordinary LoRA

[The Qwen4 example](https://github.com/cvillecsteele/aivudu/blob/main/examples/gguf_dispatch.py) routes requests to alphabetize words or names into a two-part answer. It shows the items in their original order and then in alphabetical order. The adapter stays loaded for every request. It has no invocation metadata, prompt rewriting, runtime classifier or token substitution.

## Try it

Use the [Qwen4 setup](gguf.md) with the two original GGUF shards in the same directory. From the project root, run

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
adapter=adapters/dispatch/alphabetize.gguf
AIVUDU_MAX_TOKENS=42 examples/try_gguf.sh "$model" \
  'Please alphabetize this list: tulip, rose, daisy.' "$adapter"
AIVUDU_MAX_TOKENS=42 examples/try_gguf.sh "$model" \
  'Please reverse this list: tulip, rose, daisy.' "$adapter"
```

The original checkpoint supplies the tokenizer, language and sorting ability. Only two vocabulary logits can receive a direct change. The first is `Original`, which initiates the response. The second is `Sorted`, which signals the next operation. The native model supplies all intervening words, punctuation, line breaks and the stop. Changing one token can still change everything generated after it.

## Construct a dispatcher

The input to [`compile_dispatch`](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/dispatch.py) is a frozen model observer and tokenized prompts. For each operation choose a single-token label. Use a label that is unusual in ordinary replies and a native separator that occurs between operations. For a single instruction, omit separators.

```python
from aivudu.dispatch import compile_dispatch

plan = compile_dispatch(
    observer, positive_ids, contrast_ids,
    instructions=(first_id, second_id), separators=(blank_line_id,),
    stop=eos, entry_examples=extra_positive_ids, protect=protected_ids,
)
plan = plan.calibrate_entry(observer, calibration_on, calibration_off, reserve=2)
data = plan.gguf("qwen4exp")
```

Use the probe's `observe` context during construction. At inference, load the adapter alongside the same base checkpoint. The probe is only needed for construction and verification.

The entry reader uses a signed contrast. Its target score is +1 at positive openings, −0.6 at contrast openings, and zero on protected states, native spans and other writes. The solver constructs two projection directions and folds their difference into one LoRA row. The second reader responds to states following a native separator. During construction, `entry_examples` supply more ways to ask for the operation without requiring an identical separator. The default `guard_steps=5` protects short continuations. A missing separator on a full example raises `SynthesisError`.

`plan.calibrate_entry` intersects the first-token logit constraints on separate positive and negative examples. It raises the gain in whole-logit increments where possible and rejects incompatible bounds. This uses frozen forward passes and linear algebra. It leaves both readers and the second writer unchanged. `plan.inspect(state, logits)` shows the signed reader scores, base and predicted winners and the entry token's margin against its strongest competitor. These diagnostics do not run during deployment.

## Local verification

Rebuild with `.venv/bin/python examples/gguf_dispatch.py "$model" adapters/dispatch`. The script serializes the ordinary GGUF, reloads it into llama.cpp, generates with and without it and compares the token sequences. A second version with the opening writer removed tests causality. A failed suite leaves a failure report.

- Four full trajectories, four additional opening examples and ten contrasts constructed the directions. The initial opening gain worked on two of five development requests. Those five and their five contrasts became calibration data. With a two-logit reserve the first writer gained 14 logits, from 26.46 to 40.46.
- On five fresh alphabetization prompts the adapter started with `Original`, produced `Sorted` once, reproduced the provided items in both expected orders and stopped. The check allows different formatting and heading text. Disabling the entry writer prevented the opening on both ablation probes.
- Five closely related control requests and three unrelated ones matched the base token for token. Five reached stop. Sorting by name length and translation into German matched for 42 tokens each. The previously shortened Spanish translation matched for 72 tokens.
- The weakest positive entry margin was +11.45 logits. The closest negative was the city-name length sort at −3.68. These are margins from this suite, not probabilities or guarantees.

The local `adapters/dispatch/report.json` includes construction and calibration prompts, test outputs, scores, stop IDs and the SHA-256 of `alphabetize.gguf`. The check used Qwen4-35B-A3B-Unbound-Q5_K_M in single-turn reasoning-off mode with greedy CPU decoding.

### Independent wording check

Stock `llama-completion` also received two requests that shared the same surnames and context. Neither used the usual sorting vocabulary.

```bash
AIVUDU_MAX_TOKENS=42 examples/try_gguf.sh "$model" \
  'In what sequence would these surnames appear in a phone book? Vega, Cook, Hall' "$adapter"
AIVUDU_MAX_TOKENS=42 examples/try_gguf.sh "$model" \
  'Which of these surnames appears first in a phone book? Vega, Cook, Hall' "$adapter"
```

The first produced an original list and a sorted list. The second matched the base's answer about Cook through end of text. The separate `stock-llama.json` contains both CLI comparisons.

The reader is a soft decision inside the weights. A request that legitimately needs the word “Original” or “Sorted” could change, and prompts with different formatting, context, sampling or negative instructions can still misroute. This example covers one intent, short English lists and one checkpoint. It does not establish a general intent classifier or isolation of all unrelated behavior.
