# Contributing to Aivudu

Choose the repository that owns the change. Send reusable Python instruments, focused examples and package tests to [**aivudu**](https://github.com/cvillecsteele/aivudu). Send study design, reproduction scripts and interpretation to [**aivudu-research**](https://github.com/cvillecsteele/aivudu-research). Send versioned measurements, controls and their manifests to [**aivudu-archive**](https://github.com/cvillecsteele/aivudu-archive). Open issues for all three in the [main repository](https://github.com/cvillecsteele/aivudu/issues).

## Sign off your work

Read the [Developer Certificate of Origin 1.1](https://developercertificate.org/). If you can certify the contribution, use `git commit -s` for each commit. Git adds a `Signed-off-by` line using your configured identity. Check the name and email first. Both the commit and the sign-off become part of the public record. A project-compatible no-reply address can help protect your personal email.

Submit original work under the terms for its category in the [README](README.md#reuse-and-citation). For evidence, confirm in the pull request that you can dedicate your original measurements and metadata under CC0. Identify third-party sources, permissions, modifications and any required notices separately. If an agent helped, the submitting person reviews the contribution and signs off. A sign-off cannot grant rights you do not hold.

## Make the change reviewable

- **Toolkit** — Include a focused test. Run `python -m pytest -q` in the installed checkout and report any integrations you skipped.
- **Research** — State the hypothesis, baseline, controls, held-out cases and decision rule. Give the command, checkpoint and runtime. Distinguish simulation, internal state and generated behavior. Record failed and inconclusive runs.
- **Archive** — Identify the matching code revision, inputs and artifact digests. Preserve existing snapshots. Document corrections in a new version and run `python verify.py` against the manifest. A checksum establishes file integrity. A behavioral claim needs a separate experimental check.

Review [model provenance](MODEL_PROVENANCE.md) before proposing an adapter, trace or calibration. Follow the [privacy checklist](PRIVACY.md#before-sharing) before staging files or posting logs. Keep private material out of issues and pull requests.

## Stewardship and verification

The Aivudu maintainers curate the canonical repositories, decide which evidence enters the commons and publish official releases. They mark a result as experimentally verified only after reviewing the protocol, matching the artifacts to their provenance and checking the recorded outcome against the stated criteria and controls. The designation applies to the documented configuration and claim. Archive inclusion alone carries no such designation.

Independent reproductions and forks are welcome. Identify their source and report any changes. The Aivudu name and logo identify the project. The licenses grant no right to present an independent release or result as endorsed by Aivudu. See [Apache-2.0 section 6](https://www.apache.org/licenses/LICENSE-2.0#trademarks).
