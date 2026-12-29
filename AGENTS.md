# Working on Aivudu research

Read [the vision](docs/vision.md), [the discovery ledger](docs/discovery-ledger.md) and the [reproduction setup](README.md#reproduce-a-study). The [toolkit](https://github.com/cvillecsteele/aivudu) owns reusable instruments and the public API. This repository owns investigation design, study-specific cases, runners, tests and interpretation. The [archive](https://github.com/cvillecsteele/aivudu-archive) owns the complete versioned evidence.

Use `python3 prepare.py reproduction` to assemble a fresh disposable workspace. Edit the tracked sources in their owning repository. Changes made only inside the workspace will disappear on a fresh assembly. Run the suite and study commands from that workspace. Treat local checkpoint and runtime requirements in each report as part of the protocol.

Before spending model time, define the target, protected cases, controls, budget and decision rule. Check the base behavior. Record predictions before using held-out cases. Distinguish measured state, replay and actual replies. Test invocation, causal leverage and interference separately, including after composing edits.

Preserve negative results and uncertainty alongside the exact checkpoint, runtime, method and adapter hashes. Keep frozen evidence in its original version. Publish new measurements with a fresh archive version and verify the copies referenced by the toolkit and reports.

Follow the [privacy checklist](PRIVACY.md#before-sharing) before sharing evidence or staging changes. Keep raw runs in ignored directories. Review generated text, token IDs, paths and metadata before including them in a report or patch.
