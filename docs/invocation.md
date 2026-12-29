# Selective invocation on Qwen4

[The example](https://github.com/cvillecsteele/aivudu/blob/main/examples/gguf_invocation.py) builds one training-free rank-eight activated LoRA (aLoRA). Start a fresh user message with `Batch: ` to request two multiline operations. Qwen4 performs the requested operation, then alphabetizes its result. Without the cue, the tested llama.cpp server disables **all** adapter channels, including later returns and the stop writer.

This is an explicit command. The five invocation IDs `248045, 846, 198, 20428, 25` encode `<|im_start|>user\nBatch:` in this checkpoint. Including the chat role keeps ordinary mentions like “What does Batch: mean?” outside the gate. Use the exact case and a space after the colon. Tokenization can change at adjoining punctuation or whitespace.

**Use a fresh single-turn prompt and an aLoRA-aware runtime.** The server searches the whole prompt for the sequence. A previous invoked user turn can keep the adapter active in a later turn. A client that ignores the metadata may apply the edit to every request. The low-level Aivudu observer refuses gated adapters for this reason. The original `try_gguf.sh` is for ordinary LoRAs. Do not merge an activated adapter into the base model.

## Build and check

Use [the same local Qwen4 setup](gguf.md) with a llama-server binary on PATH. The example was tested with llama.cpp build 12977 on CPU. The first shard and the second must be in the same directory.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
folder=adapters/invocation
.venv/bin/python examples/gguf_invocation.py "$model" "$folder"
.venv/bin/python examples/check_invocation.py "$model" "$folder"
```

The builder saves `batch.alora.gguf` and `manifest.json`. [The check](https://github.com/cvillecsteele/aivudu/blob/main/examples/check_invocation.py) compares the hash to the manifest and verifies the registered cue via `/lora-adapters`. It starts two temporary, authenticated loopback servers in sequence. The first alternates invoked and uninvoked prompts with the same file loaded. The second loads just the base model. No request-side code switches the adapter. Every call uses the same greedy settings, single-turn reasoning-off template and disabled prompt cache. The report compares generated IDs, decoded text and stop reason for every control. The default horizon is 40 tokens, extended to 72 for the earlier translation regression.

## Programming interface

```python
cue = probe.template_ids("<|im_start|>user\nBatch:")
plan = compile_handshake(
    probe, markers, prompts, protect=(), stop=eos,
    invocation_tokens=cue, entry_margin=30, max_native=32,
)
data = plan.gguf("qwen4exp")
```

Use `template_ids` only for trusted template fragments. Encode user requests with `probe.encode(text, prompt=True)`. The compiler checks that every positive prompt contains the full token sequence, and exports it as a GGUF uint32 array under `adapter.alora.invocation_tokens`. The lower-level `aivudu.gguf.output_gguf` accepts the same optional argument. Omitting it preserves ordinary LoRA export and its required protection examples.

The six construction prompts are unchanged from the [multiline experiment](handshake.md#multiline-handoffs-on-unseen-inputs). With explicit gating, the example omits out-of-scope protection rows. The model still has to choose the first instruction when enabled. A development probe missed the opening marker for pluralization at the default margin of 10 despite server activation. The final build uses 30 for the first token and 10 elsewhere. No sorting answers or held-out prompts supply projection rows.

## Try a single request

From the project root, run the installed llama-cli in single-turn mode with the variables from the build example. On build 12977 the CLI uses the server internally.

```bash
llama-cli -m "$model" --lora "$folder/batch.alora.gguf" \
  --device none -ngl 0 --no-repack -t 8 -c 512 --no-warmup \
  --reasoning off --temp 0 -n 40 -st --simple-io --no-show-timings --color off \
  -p 'Batch: Write these in lowercase, one per line, without bullets: WOLF, FOX, CAT.'
```

To compare, remove the initial `Batch: ` and leave the adapter loaded. The on and off paths must use the same single-turn template. For direct HTTP use send the rendered prompt shown in `manifest.json` to `/completion` with temperature zero. A raw user string without the role header cannot match this cue.

## Local results

Four fresh requests covered Spanish translation, domain extraction, surname extraction and lowercasing. A fifth repeated the pluralization case that missed entry in the earlier experiment. All five generated the exact requested list, the alphabetized list and a native end-of-turn token. The CLI smoke test above also produced the original list followed by cat, fox and wolf. Removing the cue yielded only wolf, fox and cat.

All nine controls matched the separate base server token for token. Five controls removed only the invocation prefix. The other four covered lowercase `batch:`, a quoted mention, an unrelated fact question and the previously shortened translation. Seven reached end of turn. The quoted mention and translation matched through the 40- and 72-token limits respectively. See `adapters/invocation/report.json` for the complete tests and `manifest.json` for the exact adapter hash.

These results support explicit invocation on this checkpoint and runtime. They do not establish implicit intent recognition, preservation outside the measured windows, or correctness of every native operation. For example, a user asking about the word “Batch” at the start of a message with the exact command syntax can still invoke the program.
