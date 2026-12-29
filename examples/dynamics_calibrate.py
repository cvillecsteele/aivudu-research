"""Inspect detector margins on development histories before choosing a key threshold."""

import numpy as np
from compose_dev import split
from dynamics_data import locate, render, root
from dynamics_integrate import data, reservoir
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.latch import _ridge


def run():
    with open_probe(model) as q:
        q.context("observe")
        q.layer(reservoir(0).positive.layer)
        q.layer(reservoir(1).positive.layer, second=True)
        runs = []
        for seq in ["----++++", "++++----", "--++UDDU", "DDDDUUUU", "UUUUDDDD"]:
            ids = split(q, "Rain overnight.\n" + render(seq))
            q.step(ids, start=True)
            runs.append(
                [locate(q, ids), *[q.dump(second=bool(j))["hc_mixed"].reshape(-1, 2048) for j in [0, 1]]]
            )
    result = []
    for j, (pos, neg) in enumerate(["+-", "UD"]):
        x, e, ask = data(j)
        labels = np.column_stack((np.ones(len(e)), e == pos, e == neg, (e == "?") | ask))
        for penalty in [2, 45, 400, 2000]:
            readers = _ridge(x, labels, penalty)
            m = np.vstack([r[j + 1] for r in runs]) @ readers.T
            v = np.concatenate([r[0] for r in runs])
            sel = (v == pos) | (v == neg)
            key = (m[:, 1] + m[:, 2]) / m[:, 0]
            print(
                j,
                penalty,
                "k",
                key[sel].round(2),
                "max idle",
                key[~sel].max(),
                "signed",
                ((m[:, 1] - m[:, 2])[sel]).round(2),
                "ref",
                m[sel, 0].round(2),
                flush=True,
            )
            result.append(dict(j=j, penalty=penalty, scores=m.tolist(), labels="".join(v)))
    write(root / "margins.json", result)


if __name__ == "__main__":
    run()
