"""Calibrate ordinary repeated sampling words, including off-event positions."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from compose_dev import split
from dynamics_bc import calibrated
from dynamics_data import locate, render, root
from dynamics_run import setup
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.latch import _ridge


def collect():
    prompts = [
        "A tale.",
        "Newspaper.",
        "Stars.",
        "The lake.",
        "Two birds.",
        "Late summer.",
        "",
        "Tuesday morning.",
    ]
    x = [[], []]
    masks = []
    with open_probe(model) as q:
        setup(q, None)
        for i, prefix in enumerate(prompts):
            text = prefix + "\n" + render(["", "++", "--", "+", "-", "UD", "", ""][i] + "?" * 7)
            ids = split(q, text)
            q.step(ids, start=True)
            for j in (0, 1):
                x[j].append(q.dump(second=bool(j))["hc_mixed"].reshape(-1, 2048))
            masks.extend(locate(q, ids) == "?")
            print(prefix, flush=True)
    write(root / "sample-fit.json", prompts)
    np.savez(root / "sample.npz", x=np.vstack(x[0]), y=np.vstack(x[1]), mask=masks)


@lru_cache
def repeated():
    link = calibrated(True)
    d = np.load(root / "sample.npz")
    x, y, m = d["x"], d["y"], d["mask"].astype(float)
    a = link.source.readers.copy()
    a[3] += _ridge(x, m - x @ a[3], 10)
    b = link.readers.copy()
    z = np.load(root / "small.npz")["x"]
    rows = np.vstack([y, z])
    b[0] += _ridge(rows, np.r_[m, np.ones(len(z))] - rows @ b[0], 10)
    return replace(link, source=replace(link.source, readers=a), readers=b)


if __name__ == "__main__":
    collect()
