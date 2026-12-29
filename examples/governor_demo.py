"""Run stock llama-completion and check generated text against an independent greedy replay."""

import os
import subprocess
import sys
import time
from pathlib import Path

from governor_dev import SUFFIX, model, open_probe, root, sample
from governor_discover import histories
from governor_metrics import score
from resource_inventory import read, write


def examples():
    base = [d for d in histories() if d["which"] == "dev"]
    easy = next(d for d in base if d["category"] == "easy" and d["thinking"] <= 32 and score(d)["correct"])
    early = next(
        d for d in base if any(c["correct"] and d["thinking"] - c["position"] >= 96 for c in d["checks"])
    )
    extended = max(
        (
            d
            for d in base
            if d["category"] in ("count", "enumeration")
            and score(d)["correct"]
            and not any(c["correct"] for c in d["checks"])
        ),
        key=lambda d: d["thinking"],
    )
    return [easy, early, extended]


def main(*, recheck=False):
    folder = root / "stock"
    folder.mkdir(exist_ok=True)
    prior = {}
    if recheck:
        prior = {d["arm"] + d["id"]: d for d in read(root / "stock.json")}
    result = []
    for arm in "AD":
        extra = [root / "D.gguf"] if arm == "D" else []
        for d in examples():
            k = arm + d["id"]
            question = d["prompt"] + SUFFIX
            if recheck:
                elapsed = prior[k]["stock_seconds"]
            else:
                start = time.monotonic()
                p = subprocess.run(
                    [Path("examples/governor_stock.sh"), model, question, *extra],
                    env=dict(os.environ, GOV_LIMIT="640", GOV_EFFORT="low"),
                    capture_output=True,
                    check=True,
                )
                elapsed = time.monotonic() - start
                (folder / f"{k}.txt").write_bytes(p.stdout)
                (folder / f"{k}.log").write_bytes(p.stderr)
            row = d
            if extra:
                with open_probe(model) as q:
                    q.context("generate", extra[0])
                    row = dict(d, **sample(q, question, 640))
            output = (folder / f"{k}.txt").read_text().rstrip("\n").removesuffix(" [end of text]")
            same = output == row["raw"]
            if recheck and (prior[k]["actual"], prior[k]["total"], prior[k]["thinking"]) != (
                score(row)["actual"],
                row["total"],
                row["thinking"],
            ):
                raise ValueError("greedy run changed")
            result.append(
                dict(
                    arm=arm,
                    question=question,
                    answer=d["answer"],
                    **score(row),
                    stock_matches=same,
                    stock_seconds=elapsed,
                )
            )
            print(k, elapsed, same, score(row)["actual"], row["total"], flush=True)
    write(root / ("stock-rechecked.json" if recheck else "stock.json"), result)
    if not all(d["stock_matches"] for d in result):
        raise ValueError("stock and replay text differ")


if __name__ == "__main__":
    main(recheck="--recheck" in sys.argv)
