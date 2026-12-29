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
| What can the model already do? | [Literal response](docs/gguf.md), [dispatch](docs/dispatch.md), [native handoffs](docs/handshake.md), [explicit invocation](docs/invocation.md) | [Latent arithmetic control](../aivudu-archive/docs/latch-results/arithmetic.json) |

[Reproduction guide](experiments.md) · [Study scripts](examples/studies.md) · [Instrument design history](docs/discovery_prd.md)

## Reproduce a study

Place the three checkouts side by side as `aivudu-toolkit`, `aivudu-research` and `aivudu-archive`. Use tag `snapshot-2026-12-29` in each to reproduce this release. Cross-repository links in the reports use this local layout. This repository carries selected measurements, and the archive carries the full published records. The toolkit is independently installable.

From this repository, assemble a fresh working directory. Python 3.11+ and Git are required. The script verifies the evidence checksums, combines tracked files and rejects conflicting copies. It leaves the source checkouts untouched.

```bash
python3 prepare.py reproduction
cd reproduction
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[dev]'
python -m pytest -q
```

Run the commands in the reports **from that assembled directory**. Its README contains the toolkit instructions. See `experiments.md` there for the experiment setup. Use a new directory for another clean assembly. Live studies may need previous experiment outputs, local models, Metal or a specific llama.cpp build. Archived study results can be inspected without those prerequisites.

The persona pilot uses `persona_pilot_*` modules and `AIVUDU_PERSONA_PILOT_DIR` for generated files. The separate selectivity study uses `AIVUDU_PERSONA_DIR` for the pilot checkout. Keep its paired inputs under `adapters/persona_pilot/pairs.jsonl`. Historical prompts and scoring keys are preserved. Some reports and records contain offensive language or references to distress.
