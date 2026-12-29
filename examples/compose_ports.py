"""Separate two competing measurement ports from joint observations."""

import time

import numpy as np
from compose_build import TOKENS, config, history, model, root, save
from compose_dev import coords, extract, query, split
from compose_interlock import program
from composition_cases import CAL, render
from qwen4_probe import VOCAB, open_probe

from aivudu.latch import readout_factors


def main():
    t = time.monotonic()
    groups = [[], [], [], [], []]
    with open_probe(model) as q:
        config(q, root / "E0.gguf")
        for i, seq in enumerate(CAL + ["GOCGRO", "GRGOC", "OCROGCOR", "RGOCCGO"]):
            ids = split(q, render(seq))
            q.step(ids, start=True)
            q.save()
            print(seq, coords(extract(q)), time.monotonic() - t)
            for j, bit in enumerate(history(seq)):
                q.restore()
                h, _ = q.step(query(q, j))
                groups[2 * j + bit].append(h)
                y, _ = q.step((TOKENS[j][bit],))
                groups[4].append(y)
                np.savez(root / f"joint{i}-{j}.npz", h=h, y=y)
        for task in [
            "Name an animal. Reply with one word.",
            "How many minutes are in an hour?",
            "Name a country.",
            "Describe a lighthouse.",
            "Give the opposite of east.",
            "List two mountains.",
        ]:
            h, _ = q.step(q.encode(task, prompt=True), start=True)
            groups[4].append(h)
    a = []
    b = []
    for j in (0, 1):
        aa, bb = readout_factors(
            groups[2 * j],
            groups[2 * j + 1],
            np.vstack([*groups[2 - 2 * j : 4 - 2 * j], groups[4]]),
            TOKENS[j],
            VOCAB,
            (40.0, 34.0),
        )
        a.append(aa[:2])
        b.append(bb[:, :2])
    np.savez(root / "joint-port.npz", a=np.vstack(a), b=np.hstack(b), quiet=np.array(groups[4]))
    for name, link in [("E", False), ("F", True)]:
        save(name, *program(link, correct=True))


if __name__ == "__main__":
    main()
