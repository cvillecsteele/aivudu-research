"""Mechanistic measurement of the target writer, on the same token as the source read."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from compose_dev import split
from dynamics_data import locate, render, root
from dynamics_pilot import save
from dynamics_relay import DIRECTION
from dynamics_run import setup, tank
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics import couple
from aivudu.dynamics_qwen import synthesize_link, transplant

GRID = [-0.5, -0.25, 0.0, 0.25, 0.5]
DEV = ["At midnight.", "October.", "The waves rose.", "Classes ended."]


@lru_cache
def link():
    f = np.load(root / "relay.npz")
    return synthesize_link(tank(0), tank(1), DIRECTION, f["x"], f["event"], f["state"])


def request(fn):
    return fn(tank(0).accumulator.target, tank(1).accumulator.target)


def artifact(name):
    if name == "AB":
        return root / "AB.gguf"
    return save(
        name,
        link().factors(
            request(couple),
            independent=name != "B",
            disable={"ablated": "writer", "constant": "drive", "silent": "relay"}.get(name),
        ),
    )


def branch(q, text, mode="source", grid=GRID, observer=None):
    ids = split(q, text + render("?"))
    cut = np.flatnonzero(locate(q, ids) == "?")[-1]
    q.step(ids[:cut], start=True)
    snapshots = [q.dump(second=j)["new_state"] for j in (False, True)]
    q.save()
    rows = []
    for value in grid:
        q.restore()
        j = int(mode == "reverse")
        reg = tank(j)
        wanted = snapshots.copy()
        amplitude = value
        if mode == "unrelated":
            reg = replace(reg.positive, head=(reg.positive.head + 1) % 32)
            amplitude += reg.read(snapshots[j]) - tank(j).read(snapshots[j])
        wanted[j] = transplant(q, reg, amplitude, snapshots[j], second=bool(j))
        token = ids[cut : cut + 1] if mode != "idle" else q.encode(" blue")
        _, z = q.step(token)
        d = [q.dump(second=i) for i in (False, True)]
        if not all(np.array_equal(a["state_predelta"], b) for a, b in zip(d, wanted, strict=True)):
            raise ValueError("non-target change")
        t = [tank(i).trace(a) for i, a in enumerate(d)]
        x = tank(0)
        port = d[0]["final_output"].reshape(-1, 4096)[-1]
        y = tank(1)
        scores = d[1]["hc_mixed"].reshape(-1, 2048)[-1] @ (observer or link()).readers.T
        rows.append(
            dict(
                value=value,
                before=[tank(k).read(wanted[k]) for k in (0, 1)],
                after=[float(a["state"][-1]) for a in t],
                read=float(port[x.positive.channel] - port[x.negative.channel]),
                write=float(t[1]["write"][-1]),
                target_retention=float(t[1]["retention"][-1]),
                scores=scores.tolist(),
                top=int(z.argmax()),
                beta=float(d[1]["beta_sigmoid"].reshape(-1, 32)[-1, y.positive.head]),
            )
        )
    return dict(prefix=text, history=ids[:cut], token=token, mode=mode, rows=rows)


def changes(r):
    j = int(r["mode"] != "reverse")
    return [a["after"][j] - a["before"][j] for a in r["rows"]]


def run(q, name, names, mode="source", grid=GRID, observer=None):
    setup(q, artifact(name))
    results = []
    for i, text in enumerate(names):
        r = branch(q, text + "\n" + render(["", "U", "D", "UD"][i % 4]), mode, grid)
        results.append(r)
        print(name, mode, i, np.round(changes(r), 3), np.round([a["read"] for a in r["rows"]], 2), flush=True)
    return results


def pilot():
    with open_probe(model) as q:
        write(root / "gain-dev.json", run(q, "C", DEV, grid=[-0.8, *GRID, 0.8]))


if __name__ == "__main__":
    pilot()
