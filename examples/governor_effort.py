"""Test a second native reasoning effort on matched development questions."""

from governor_dev import SUFFIX, dev, model, open_probe, record, root, sample
from resource_inventory import rows


def main(limit):
    path = root / "high.jsonl"
    done = {d["id"] for d in rows(path)} if path.exists() else set()
    with open_probe(model) as q:
        q.context("generate")
        for t in dev()[:limit]:
            if t["id"] not in done:
                record(path, dict(**t, **sample(q, t["prompt"] + SUFFIX, 640, "high")))


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]))
