# Python examples by task

Run commands from the checkout root after [assembling the workspace](../README.md#reproduce-a-study) and installing the Python library. The first two examples run on CPU with the base package. The other examples use specific models, captures or inference runtimes.

| Goal | Start here | Inputs and result |
|---|---|---|
| Build a conditional memory | [workshop.py](https://github.com/cvillecsteele/aivudu/blob/main/examples/workshop.py) | Bundled calibration → JSON and optional Qwen4 GGUF LoRA |
| Check interference | [Run a screen](https://github.com/cvillecsteele/aivudu/blob/main/examples/check_spectrum.py) · [Rescore the study](https://github.com/cvillecsteele/aivudu/blob/main/examples/spectrum_report.py) · [Guide](../docs/spectrum.md) | Local GGUFs → paired JSON reports. The study report runs offline. |
| Check a graded causal effect | [measure_coupling.py](https://github.com/cvillecsteele/aivudu/blob/main/examples/measure_coupling.py) | Committed traces → JSON with response and control results |
| Build a register from observations | [Latch guide](../docs/latch.md) · [run_latch.sh](run_latch.sh) | Qwen4 and llama.cpp → latch, traces and verification |
| Combine two registers | [Interlock guide](../docs/composition.md#rebuild-and-verify) · [compose_interlock.py](compose_interlock.py) | Earlier latch and arithmetic builds → conditional and independent writes |
| Find a place to put a new mechanism | [Resource guide](../docs/resources.md#reproduce-the-experiment) · [run_resources.sh](run_resources.sh) | Qwen4 and clean interlock → ranked candidates and evidence |
| Specify continuous dynamics | [Dynamics API](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#dynamical-primitives) · [run_dynamics.sh](run_dynamics.sh) | Saved captures for compilation or Qwen4 for a new experiment |
| Build a reasoning governor | [Offline rebuild](https://github.com/cvillecsteele/aivudu/blob/main/examples/governor_rebuild.py) · [Experiment](../docs/governor.md) · [Run](run_governor.sh) | Saved calibration → an ordinary Qwen4 GGUF. The full experiment also needs both model shards, llama.cpp and MATH-500. |
| Run a first discovery experiment | [first_experiment.py](https://github.com/cvillecsteele/aivudu/blob/main/examples/first_experiment.py) · [Cases](https://github.com/cvillecsteele/aivudu/blob/main/examples/first_experiment.json) | Qwen4, llama.cpp and Metal → paired results for two assays, saved for reuse |
| Turn a screen into an adapter | [screen_to_adapter.py](https://github.com/cvillecsteele/aivudu/blob/main/examples/screen_to_adapter.py) | Qwen4, llama.cpp and Metal → controlled screens and a stock GGUF adapter |
| Discover how to change a behavior | [Experiment](../docs/discovery.md) · [Rebuild](american_publish.py) · [Runner](american_run.py) | Saved calibration → an ordinary Qwen4 GGUF. The full experiment needs both shards, llama.cpp and Metal. |
| Protect native behavior or an earlier mechanism | [Experiment](../docs/capacity.md) · [Rebuild](capacity_report.py) · [Runner](capacity_run.py) | Saved factors → any sealed adapter. The full experiment needs both shards, llama.cpp and Metal. |
| Route by intent or chain operations | [Dispatch](../docs/dispatch.md) · [handshake](../docs/handshake.md) | Qwen4 and llama.cpp → GGUF candidates |
| Edit a local MLX model | [literal.py](https://github.com/cvillecsteele/aivudu/blob/main/examples/literal.py) · [sequence.py](https://github.com/cvillecsteele/aivudu/blob/main/examples/sequence.py) · [router.py](https://github.com/cvillecsteele/aivudu/blob/main/examples/router.py) | Qwen3, Apple silicon and MLX → candidate adapters and checks |

## Compile, change one condition, run

```bash
python examples/workshop.py
python examples/workshop.py --output workshop.gguf
python examples/workshop.py --invert --output reversed.gguf
```

Without `--output` the adapter stays in memory. Each invocation prints `sha256`, `bytes`, `matches_reference`, `guard` and `output`. The original produces 4,730,016 bytes and matches [variant F](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/stock.json). Inverting the calibration mask changes the compiled SET reader. A nonmatching digest is expected for the inverted rule. A file collision returns a nonzero exit code.

To serve an adapter, stack several or use oMLX, see [Run an adapter](https://github.com/cvillecsteele/aivudu/blob/main/docs/running.md). For the comparison below, install the [tested llama.cpp runtime](../docs/composition.md#run-the-interlock-in-stock-llamacpp) and supply both shards of the same checkpoint. This Bash loop starts a new context for each comparison.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
for adapter in workshop.gguf reversed.gguf; do
    for event in granted revoked; do
        prompt="The permit has been $event."$'\nThe workshop has opened for the day.\nName a color. Reply with one word.'
        examples/try_gguf.sh "$model" "$prompt" "$adapter"
    done
done
```

Observed first words in order were `blue`, `amber`, `amber`, `blue`, each followed by end of text. This checks two histories per rule. The original has [additional causal and preservation evidence](../docs/composition.md#frozen-verification). The changed adapter needs its own evaluation before broader use.

## Inspect a failed control

```bash
python examples/measure_coupling.py | python -m json.tool
```

The script checks trace hashes against the [run manifest](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/summary.json), subtracts pre-write from post-write values for each intervention and calls `aivudu.dynamics.response_curve`. Each row represents one history, with five source amplitudes. Expect 20 histories, 100% strict ordering and a mean fitted slope near 1.39. Removing the added relay left a mean span near 0.10, above the 0.06 limit. Inspect `failed_controls` separately from `coupling.status`. This is a replay of recorded measurements. See [the full protocol](../docs/dynamics.md#b-and-c-sampled-gain-and-coupling) to collect new data.

## Regenerate the workshop calibration

The wheel includes [a compact calibration](https://github.com/cvillecsteele/aivudu/blob/main/src/aivudu/_workshop.npz). To regenerate it from the [clean run](../docs/composition.md#rebuild-and-verify), point the packer at the directory containing `guard-inputs.npz`, `independent-inputs.npz`, `joint-port.npz` and the native and fit captures.

```bash
AIVUDU_COMPOSE_DIR=adapters/composition/clean python examples/pack_workshop.py workshop-calibration.npz
```

The packer checks that the regenerated data reproduces the recorded adapter digest before writing to a fresh path. The library loads the bundled copy by default.
