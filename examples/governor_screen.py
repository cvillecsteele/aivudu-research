"""Development-only greedy behavior screen. Never open benchmark generations here."""

import sys

from governor_benchmark import PROMPTS
from governor_dev import SUFFIX, model, open_probe, record, root, sample
from governor_metrics import score, summarize
from resource_inventory import rows

# Short, repeated, verification, long enumeration, and exhausted original histories.
KEYS = ["multiply0", "sum0", "seq0", "check1", "digits0", "power0", "div1", "coins0"]
LIMIT = 384


def run(arms):
    ds = rows(root / "dev.jsonl")
    cases = [next(t for t in ds if t["id"] == key) for key in KEYS]
    folder = root / "screen"
    folder.mkdir(exist_ok=True)
    with open_probe(model) as q:
        for arm in arms:
            prompt = arm in ("prompt0", "prompt1")
            q.context("generate", None if prompt else root / f"{arm}.gguf")
            extra = PROMPTS[int(arm[-1])] if prompt else ""
            path = folder / f"{arm}.jsonl"
            done = {r["id"] for r in rows(path)} if path.exists() else set()
            for d in cases:
                if d["id"] in done:
                    continue
                row = sample(q, d["prompt"] + SUFFIX + extra, LIMIT)
                record(path, dict(d, **row))
            print(arm, summarize(list(map(score, rows(path)))), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
