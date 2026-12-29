# Privacy when running and sharing Aivudu

Use synthetic cases or inputs you have permission to share. For private work, choose a restricted directory outside the checkout. In a checkout, put disposable experiments under `adapters/`, `runs/` or `outputs/`. Use `reproduction/` for the assembled research workspace. Choose a fresh directory for a new study so cached replies from an earlier run stay separate.

## What a run can save

| File or output | What to check |
|---|---|
| `digests.json`, `model_settings.json`, logs and tracebacks | Absolute paths can expose account names, checkout locations and model directories. Share model hashes and relative paths instead. |
| `program.json` and adapter folders | Exports can include the literal trigger, intended response, labels and token IDs. Review the files alongside the weights. |
| Trial JSONL, inventory JSON and NPZ arrays | Replies can repeat prompts. Token IDs can be decoded. A digest as a filename identifies the contents without concealing them. Inspect provenance fields, array names, stored strings and the cases behind each trace. |
| Governor runs | `source.jsonl` copies the benchmark, `frozen.json` includes questions and answers, and `eval/` holds raw generations. Share reviewed IDs, metrics and controls separately. |

Custom output paths and shell redirection can put these files elsewhere. Avoid putting sensitive prompts or credentials in command arguments, shell history, notebooks, screenshots, agent conversations or issue reports.

## Before sharing

1. Copy only the files needed for the claim into a separate review directory. Replace personal examples with synthetic ones and rerun affected measurements. Preserve frozen evidence. For a redacted release, record the changes and compute new checksums without publishing the removed text.
2. Review the actual contents, including binary metadata, decoded tokens and generated replies. Check [model and data rights](MODEL_PROVENANCE.md) separately. A passing checksum verifies file integrity only.
3. Check the paths and identity Git will publish. Run these commands locally from the repository root. Substitute your intended output path in the first command.

```sh
git check-ignore -v --no-index -- runs/trial/digests.json
git status --short --ignored
git diff --cached --name-status
git diff --cached
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
```

Keep this output private. Review binary files separately. Check sign-offs and use a public or no-reply email you are comfortable sharing. Inspect built packages and archives before uploading. Distribute reviewed files without the local `.git/` directory or its reflogs.

[Git ignore rules](https://git-scm.com/docs/gitignore) help prevent accidental staging of untracked files. They do not protect already tracked files, erase history, or control what other tools upload. If a credential was exposed, [revoke or rotate it promptly](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository). Notify the maintainer privately about any disclosure and identify affected commits or releases without reposting the sensitive values.
