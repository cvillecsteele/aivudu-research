"""Frozen leaky integrator calibration, evaluation and direct composition."""

from functools import lru_cache

import numpy as np
from compose_dev import split
from dynamics_data import allocate, locate, render, root
from dynamics_integrate import measure
from dynamics_pilot import save
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics import accumulate, decay
from aivudu.dynamics_qwen import synthesize_integrator


@lru_cache
def corpus(j):
    files = [np.load(root / name) for name in ["fit.npz", "more.npz", "context.npz"]]
    return tuple(np.concatenate([f[k] for f in files]) for k in (f"x{j}", "e", "read"))


@lru_cache
def tank(j):
    slot = allocate()[j + 1]
    x, e, ask = corpus(j)
    pos, neg = ("+-", "UD")[j]
    return synthesize_integrator(
        slot,
        accumulate(pos + neg, slot.chosen, operating_range=(-0.65, 0.65)),
        decay(slot.chosen, half_life_tokens=128),
        native=np.load(root / f"base{j}.npz"),
        inputs=x,
        signal=(e == pos).astype(int) - (e == neg),
        query=(e == "?") | ask,
        penalty=115,
        event_weight=12,
    )


def capture(q, text, indices):
    ids = split(q, text)
    q.step(ids, start=True)
    return dict(
        text=text,
        ids=ids,
        e="".join(locate(q, ids)),
        **{str(j): measure(q, tank(j), ids, i > 0) for i, j in enumerate(indices)},
    )


def setup(q, path, indices=(0, 1)):
    q.context("observe", path)
    q.layer(tank(indices[0]).positive.layer)
    q.layer(tank(indices[1]).positive.layer if len(indices) > 1 else -1, second=True)


def dev():
    with open_probe(model) as q:
        for j in (0, 1):
            setup(q, save("A" + str(j), tank(j).factors()), [j])
            rows = []
            for n, seq in enumerate(["++?--?", "--?++?", "++", "--", "+-+--+", "+" * 12]):
                if j:
                    seq = seq.translate(str.maketrans("+-", "UD"))
                text = (
                    [
                        "A long journey.",
                        "Another day.",
                        "A picnic.",
                        "A car arrived.",
                        "It rained.",
                        "The report.",
                    ][n]
                    + "\n"
                    + render(seq)
                )
                if n in (2, 3):
                    text += "A man and a dog stood in the shade by the river. " * 4 + "End.\n"
                r = capture(q, text, [j])
                t = r[str(j)]
                print(
                    j,
                    seq,
                    np.round([x for x, c in zip(t["state"], r["e"], strict=True) if c != "."], 3),
                    round(t["state"][-1], 3),
                    flush=True,
                )
                rows.append(r)
            write(root / f"A{j}-dev.json", rows)


if __name__ == "__main__":
    dev()
