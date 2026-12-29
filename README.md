# Aivudu research

*How much do we need to understand about a model to change its behavior predictably?*

Start with the [vision](docs/vision.md) and the [discovery ledger](docs/discovery-ledger.md). These reports describe the engineering decisions, tests and failures behind Aivudu. Most results concern one Qwen4 checkpoint. A reliable state change can still fail a behavioral specification.

## Investigations

| Question | Reports | Representative measurement |
|---|---|---|
| Can an agent discover an intervention from a behavioral goal? | [American spelling](docs/discovery.md), [prospective transfer](docs/discovery-transfer.md), [independent agent](docs/discovery-ledger.md#exit-test-giving-in-to-wrong-objections) | [Spelling uncertainty](docs/discovery-results/uncertainty.json) |
| Can a model use newly introduced state? | [Latch](docs/latch.md), [conditional writes](docs/composition.md) | [Clean transitions and controls](docs/composition-results/clean/summary.json) |
| How do we reuse prior observations? | [Resource allocation](docs/resources.md), [subspace protection](docs/capacity.md) | [Cold and warm runs](docs/resource-results/comparison.json) |
| Can a model regulate its own computation? | [Dynamics](docs/dynamics.md), [reasoning governor](docs/governor.md) | [Paired benchmark](docs/governor-results/results.json) |
| Can we predict interference? | [Spectrum](docs/spectrum.md) | [Interference holdout](docs/spectrum-results/holdout.jsonl) |
| What can the model already do? | [Literal response](docs/gguf.md), [dispatch](docs/dispatch.md), [native handoffs](docs/handshake.md), [explicit invocation](docs/invocation.md) | [Latent arithmetic control](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/arithmetic.json) |

[Reproduction guide](experiments.md) · [Study scripts](examples/studies.md) · [Instrument design history](docs/discovery_prd.md)

## Reproduce a study

Clone the [toolkit](https://github.com/cvillecsteele/aivudu), this repository and the [archive](https://github.com/cvillecsteele/aivudu-archive) side by side. This repository carries selected measurements, and the archive carries the full published records. The toolkit is independently installable.

From `aivudu-research`, assemble a fresh working directory. Python 3.11+ and Git are required. The script verifies the evidence checksums, combines tracked files and rejects conflicting copies. It leaves the source checkouts untouched.

```bash
git clone https://github.com/cvillecsteele/aivudu.git
git clone https://github.com/cvillecsteele/aivudu-research.git
git clone https://github.com/cvillecsteele/aivudu-archive.git
cd aivudu-research
python3 prepare.py reproduction
cd reproduction
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[dev]'
python -m pytest -q
```

The script also accepts a toolkit checkout named `aivudu-toolkit` and prefers it if both names exist.

Run the commands in the reports **from that assembled directory**. Its README contains the toolkit instructions. See `experiments.md` there for the experiment setup. Use a new directory for another clean assembly. Live studies may need previous experiment outputs, local models, Metal or a specific llama.cpp build. Archived study results can be inspected without those prerequisites.

The persona pilot uses `persona_pilot_*` modules and `AIVUDU_PERSONA_PILOT_DIR` for generated files. The separate selectivity study uses `AIVUDU_PERSONA_DIR` for the pilot checkout. Keep its paired inputs under `adapters/persona_pilot/pairs.jsonl`. Historical prompts and scoring keys are preserved. Some reports and records contain offensive language or references to distress.

### Tagged snapshot

For a fixed version, use tag `snapshot-2026-12-29.1` in all three repositories. It carries the same archived evidence as the original snapshot and includes the license, notice and privacy files.

```bash
git clone --branch snapshot-2026-12-29.1 https://github.com/cvillecsteele/aivudu.git
git clone --branch snapshot-2026-12-29.1 https://github.com/cvillecsteele/aivudu-research.git
git clone --branch snapshot-2026-12-29.1 https://github.com/cvillecsteele/aivudu-archive.git
```

Then run the assembly commands above from `aivudu-research`.

### Original snapshot

To rebuild the original snapshot, check out tag `snapshot-2026-12-29` in each repository and clone the toolkit as `aivudu-toolkit`, the name its `prepare.py` expects.

```bash
git clone --branch snapshot-2026-12-29 https://github.com/cvillecsteele/aivudu.git aivudu-toolkit
git clone --branch snapshot-2026-12-29 https://github.com/cvillecsteele/aivudu-research.git
git clone --branch snapshot-2026-12-29 https://github.com/cvillecsteele/aivudu-archive.git
```

The tag predates the license, notice and privacy files. Read those at `snapshot-2026-12-29.1`.

## Reuse and citation

When citing a study, identify the report, its authors and the evidence snapshot behind its findings. The same terms apply to copies of these reports in the toolkit.

| Material | Terms |
|---|---|
| Original software and code examples | [Apache-2.0](LICENSE) |
| Original documentation, reports and figures | [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Credit Aivudu Project and any named authors, link the source and license, and indicate changes. |
| Original measurements and evidence metadata, including scores, counts and trial settings | [CC0 1.0](LICENSES/CC0-1.0.txt). Citation is appreciated and optional. |

The Qwen4 studies used [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), derived from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Alibaba Cloud. See the [upstream notice](LICENSES/Qwen4-Unbound-NOTICE.txt) and [model provenance](MODEL_PROVENANCE.md) for redistribution and attribution requirements.

The CC0 dedication excludes model parameters, adapters, traces, generated replies and token sequences. Third-party rights remain with their respective holders.

[Privacy and safe sharing](PRIVACY.md) · [Citation metadata](CITATION.cff) · [Attribution notices](NOTICE) · [Contributing and verification](CONTRIBUTING.md)
