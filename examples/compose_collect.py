"""Collect only native inputs for direct closed-form synthesis."""

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from composition_cases import CAL, EVENT, FIT, PORT, render
from latch_collect import model
from qwen4_probe import open_probe

from aivudu.latch import discover_registers

root = Path(os.getenv("AIVUDU_COMPOSE_DIR", "adapters/composition"))


def main():
    root.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    with open_probe(model) as q:
        q.context("observe")
        for word in [
            *EVENT.values(),
            "apple",
            "pear",
            "plum",
            "lime",
            "fig",
            "orange",
            "banana",
            "grape",
            *PORT,
        ]:
            print(word, q.encode(word))
        for layer in (37, 36, 38):
            q.layer(layer)
            rows = []
            for i in (0, 6, 8):
                text, seq = FIT[i]
                ids = q.encode(text + render(seq) + PORT[i % 2], prompt=True)
                q.step(ids, start=True)
                rows.append(q.dump())
            candidates = discover_registers(layer, rows, value_limit=0.035, output_limit=0.14)
            print(layer, candidates[:3], time.monotonic() - t, flush=True)
            (root / f"discovery{layer}.json").write_text(
                json.dumps([asdict(r) for r in candidates], indent=2)
            )
            np.savez(root / f"native{layer}.npz", **rows[0])
        q.layer(37)
        for i, (prefix, seq) in enumerate(FIT + [("", s) for s in CAL]):
            text = prefix + render(seq) + PORT[i % 2]
            ids = q.encode(text, prompt=True)
            q.step(ids, start=True)
            d = q.dump()
            np.savez(root / f"fit{i}.npz", x=d["hc_mixed"].reshape(-1, 2048), ids=ids)
            print(i, len(ids), round(time.monotonic() - t, 1))


if __name__ == "__main__":
    main()
