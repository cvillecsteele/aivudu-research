"""Publish scores, prefixes as numerical time series, and a portable calibration."""

import json
from pathlib import Path

from governor_benchmark import frozen, report
from governor_dev import root
from governor_metrics import score, summarize
from governor_pack import pack
from governor_rebuild import rebuild
from resource_inventory import read, rows, write

from aivudu.resources import digest


def dump(path, records):
    with path.open("x") as f:
        for r in records:
            print(json.dumps(r, allow_nan=False), file=f)


def prepare(folder):
    folder.mkdir(exist_ok=True, parents=True)
    spec = frozen()
    tasks = spec.pop("tasks")
    spec["membership"] = [
        {k: v for k, v in d.items() if k not in ("prompt", "answer")} if isinstance(d["category"], int) else d
        for d in tasks
    ]
    spec["seal"] = read(root / "seal.json")
    spec["adapter_hashes"] = {p.name: digest(p) for p in sorted(root.glob("*.gguf"))}
    spec["allocation"] = [
        {k: r[k] for k in ["chosen", "resource", "status"]} for r in read(root / "allocation.json")
    ]
    spec["start"] = int((root / "start").read_text())
    write(folder / "manifest.json", spec)
    if not (folder / "calibration.npz").exists():
        pack(folder)
    if rebuild(folder) != (root / "D.gguf").read_bytes():
        raise ValueError("calibration rebuild mismatch")
    for k in ["dev-plan", "selection", "discovery", "dynamics", "curves", "horizon", "verification"]:
        write(folder / f"{k}.json", read(root / f"{k}.json"))
    dump(folder / "trajectories.jsonl", read(root / "trajectories.json"))
    dump(folder / "checkpoints.jsonl", read(root / "checkpoints.json"))
    records = []
    for arm in ["dev", "high"]:
        for d in rows(root / f"{arm}.jsonl"):
            records.append(
                dict(
                    arm=arm,
                    **score(d),
                    **{k: v for k, v in read(root / arm / (d["id"] + ".json")).items() if k == "checks"},
                )
            )
    dump(folder / "development.jsonl", records)
    trials = []
    for path in sorted((root / "screen").glob("*.jsonl")):
        trials.extend(dict(arm=path.stem, **score(r)) for r in rows(path))
    dump(folder / "screen.jsonl", trials)
    write(
        folder / "screen.json",
        {
            arm: summarize([r for r in trials if r["arm"] == arm])
            for arm in sorted({r["arm"] for r in trials})
        },
    )


def publish(folder):
    groups, results = report()
    if not (folder / "manifest.json").exists():
        prepare(folder)
    if read(folder / "manifest.json")["seal"] != read(root / "seal.json"):
        raise ValueError("different experiment")
    write(folder / "results.json", results)
    forced = {r["id"]: r["matched_budget"] for r in rows(root / "eval/F.jsonl")}
    dump(
        folder / "trials.jsonl",
        (
            dict(arm=k, **r, matched_budget=forced.get(r["id"]) if k == "F" else None)
            for k, v in groups.items()
            for r in v
        ),
    )
    write(folder / "interference.json", read(root / "interference.json"))
    checked = root / "stock-rechecked.json"
    write(folder / "stock.json", read(checked if checked.exists() else root / "stock.json"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    (prepare if args.prepare else publish)(args.output)
