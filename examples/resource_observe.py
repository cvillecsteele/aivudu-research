"""Fresh native observations for reconstruction or the cold allocation arm."""

import json
import os
import time
from pathlib import Path

import numpy as np
from composition_cases import FIT, PORT, render
from latch_collect import model
from qwen4_probe import open_probe

from aivudu.resource_discovery import observe_registers

ROOT = Path(os.getenv("AIVUDU_RESOURCES_DIR", "adapters/resources"))
LAYERS = (33, 34, 36, 37, 38)
PROMPTS = [FIT[i][0] + render(FIT[i][1]) + PORT[i % 2] for i in (0, 6, 8)]


def collect(folder):
    folder.mkdir()
    start = time.monotonic()
    with open_probe(model) as q:
        prompts = [q.encode(text, prompt=True) for text in PROMPTS]
        print(
            "words", [(w, q.encode(w)) for w in ("iron", "gold", "winter", "spring", " armed", " disarmed")]
        )
        for layer in LAYERS:
            for i, row in enumerate(observe_registers(q, layer, prompts)):
                np.savez(folder / f"{layer}-{i}.npz", **row)
            print("observed", layer, round(time.monotonic() - start, 2), flush=True)
    result = dict(
        prompts=PROMPTS,
        layers=LAYERS,
        passes=len(LAYERS) * len(prompts),
        tokens=sum(map(len, prompts)) * len(LAYERS),
        seconds=time.monotonic() - start,
    )
    (folder / "collection.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    collect(ROOT / "observations")
