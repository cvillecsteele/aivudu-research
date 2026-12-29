"""Matched construction sweeps. Only the source bank is patched, never at deployment."""

import numpy as np
from compose_dev import split
from dynamics_data import locate, render, root
from dynamics_run import setup, tank
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics_qwen import transplant

FIT = [
    "An early start.",
    "The bridge.",
    "She made tea.",
    "",
    "Friday night.",
    "An orange.",
    "The clock ticked.",
    "Shop notes.",
]
SMALL = [-0.1, -0.05, 0.0, 0.05, 0.1]


def collect():
    rows = []
    inputs = []
    with open_probe(model) as q:
        setup(q, root / "source.gguf")
        for i, t in enumerate(FIT):
            text = t + "\n" + render(["", "U", "D", "UD"][i % 4] + "?")
            ids = split(q, text)
            k = np.flatnonzero(locate(q, ids) == "?")[-1]
            q.step(ids[:k], start=True)
            q.save()
            snap = q.dump()["new_state"]
            for value in [-0.5, *SMALL, 0.5]:
                q.restore()
                before = transplant(q, tank(0), value, snap)
                q.step(ids[k : k + 1])
                d = q.dump()
                if not np.array_equal(before, d["state_predelta"]):
                    raise ValueError("patch")
                inputs.append(q.dump(second=True)["hc_mixed"].reshape(2048))
                rows.append(dict(text=text, value=value, after=tank(0).read(d["new_state"])))
            print(i, flush=True)
    write(root / "small-fit.json", rows)
    np.savez(root / "small.npz", x=np.vstack(inputs), value=[r["value"] for r in rows])


if __name__ == "__main__":
    collect()
