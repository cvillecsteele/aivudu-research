"""Calibrated writer and graded edge, with matched and sham interventions."""

from functools import lru_cache

import numpy as np
from dynamics_data import render, root
from dynamics_gain import DEV, branch, changes, link
from dynamics_pilot import save
from dynamics_run import setup
from dynamics_small import SMALL
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics import amplify, couple, inhibit
from aivudu.dynamics_qwen import calibrate_link


@lru_cache
def calibrated(reset=False):
    f = np.load(root / "small.npz")
    return calibrate_link(link(), f["x"], f["value"], limit=0.1, reset_drive=reset)


def specs():
    a = link().source.accumulator.target
    b = link().target.accumulator.target
    return [
        inhibit(a, b, amplitude=0.1),
        amplify(a, b, amplitude=0.1),
        couple(a, b, gain=1.25, max_error=0.45),
    ]


def adapter(name):
    if name == "AB":
        return root / "AB.gguf"
    return save(
        name,
        calibrated(name not in ("pulse", "linked")).factors(
            specs()[2],
            independent=not name.startswith("pulse"),
            disable={"ablated": "writer", "constant": "drive", "silent": "relay"}.get(name),
        ),
    )


def measure(q, name, names, mode="source", grid=SMALL):
    setup(q, adapter(name))
    results = []
    for i, text in enumerate(names):
        r = branch(
            q,
            text + "\n" + render(["", "U", "D", "UD"][i % 4]),
            mode,
            grid,
            calibrated(name not in ("pulse", "linked")),
        )
        results.append(r)
        print(name, mode, i, np.round(changes(r), 4), flush=True)
    return results


def pilot(reset=False):
    with open_probe(model) as q:
        for name in ("pulse2", "linked2") if reset else ("pulse", "linked"):
            write(root / (name + "-dev.json"), measure(q, name, DEV, grid=[-0.5, *SMALL, 0.5]))


if __name__ == "__main__":
    import sys

    pilot("--reset" in sys.argv)
