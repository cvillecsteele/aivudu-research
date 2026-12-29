# Model and evidence provenance

## Qwen4 checkpoint

The experiments used [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), v1.3, split GGUF Q5_K_M. The base model is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Alibaba Cloud. The full checkpoints are external.

Both local files match the byte counts and SHA-256 digests in the publisher's [GGUF manifest](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/blob/9d7d7a9d4d913c358be99a4e760ad3e44bdc8c09/MANIFEST.tsv) at revision `9d7d7a9d4d913c358be99a4e760ad3e44bdc8c09`. See also the [v1.3 manifest commit](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/commit/b1ad34fb59ec493f73b0d304d7f6aee5fd4a8c42) and an [independent checksum listing](https://www.zxo.com/gguf/nokeepai/qwen4-35b-a3b-unbound-gguf/).

The common path prefix is `Q5_K_M/Qwen4-35B-A3B-Unbound-Q5_K_M-`.

| Shard | Bytes | SHA-256 |
|---|---:|---|
| 00001-of-00002.gguf | 27,789,173,440 | `ad4292a82aa217773d8794601fc0622777ccbb4be1b0743da7fee3e65eab7ee4` |
| 00002-of-00002.gguf | 15,360,344,256 | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |

The download used the publisher's moving `main` branch. This revision identifies matching files. The [later v2.0 first shard](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/blob/b2ee9424ddd4a7fba9860d5cf76ce3efad6fba6a/Q5_K_M/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf) uses the same filename with a different digest. Verify both files before claiming exact reproduction.

## Terms and release status

The [Qwen base license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE) and [matching GGUF revision](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/9d7d7a9d4d913c358be99a4e760ad3e44bdc8c09) specify Apache-2.0. The publisher's [v1.3 methodology](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/blob/v1.3/docs/METHODOLOGY.md) calls for retaining its NOTICE and crediting both nokeep and Qwen. For redistributed weights and derivatives, include the [Apache license](LICENSE), preserve applicable upstream notices and identify changes to modified files. See [sections 2 and 4](https://www.apache.org/licenses/LICENSE-2.0).

The [upstream notice](LICENSES/Qwen4-Unbound-NOTICE.txt) is included unchanged from the supplied copy of the [v1.3 GGUF NOTICE](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/blob/9d7d7a9d4d913c358be99a4e760ad3e44bdc8c09/NOTICE). Its SHA-256 is `e85133e224f3cb3acdde39cbaecc2f4855cebbc4d08c6a52a2d50fb2cdbfea7c`. Keep it with the Apache license and the project NOTICE when redistributing the checkpoint extracts or derivatives, including standalone adapters containing native rows.

For a hosted service, API or product offering the model or a derivative, nokeep requires the linked credit [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) wherever the model is listed or described. This term concerns nokeep’s modifications. It leaves the original Qwen license unchanged.

## What the artifacts contain

| Artifact | Origin and handling |
|---|---|
| Toolkit `src/aivudu/_workshop.npz` | Research `examples/pack_workshop.py` combines fitted data with six native convolution taps from blocks 37 and 38. Both the wheel and source distribution carry the file. Treat as a checkpoint extract. |
| Toolkit and archive `docs/governor-results/calibration.npz` | Research `examples/governor_pack.py` combines fitted data with 4,101 native values from block 34, head 0. These comprise two 2,048-value gate rows, three taps, a slope and a bias. The toolkit source distribution includes this file. |
| Rebuilt governor GGUF | Toolkit `examples/governor_rebuild.py` embeds both native rows in each of two LoRA factors. Retain model notices with this adapter if distributed separately. |
| Toolkit and archive `docs/{capacity,discovery}-results/calibration.npz` | These files store fitted readers and intervention directions. The code derives them from observations. Carry model provenance and notices with these factors. |
| Archive `docs/discovery-results/exit-test/*.gguf` | `always`, `gated`, `gated-random` and `gated-shuffled` each contain a rank-one update for block 24. The study fitted the factors from activations, contrasts and controls. No base tensor is bundled. Carry model provenance and notices with these adapters. |
| Records under `docs/*-results/` | Separate numerical measurements from model traces, prompts, reversible tokens and replies. Inspect mixed records for private or third-party content before release. |

The CC0 dedication covers Aivudu's original measurements and evidence metadata. It excludes checkpoint parameters, adapters, model traces, generated text, tokenized inputs and outputs, and third-party material. The software license covers the tools that produce these artifacts. It cannot establish permission to redistribute their contents.

## Other inputs

- The toolkit's `fetch_model.sh` downloads [the pinned Qwen3 MLX conversion](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/blob/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b/README.md) separately. Its model card identifies Apache-2.0. The alternative Qwen4 MLX build in the runtime guide is also external.
- The governor study used [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) from the [PRM800K split](https://github.com/openai/prm800k/tree/main/prm800k/math_splits). The records include benchmark identifiers, scores and short model answers. The full benchmark is supplied separately. Its questions and reference solutions are outside Aivudu's grants. Keep the runner's local copy of `source.jsonl` and raw benchmark generations out of releases.
