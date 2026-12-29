"""Development measurements for signed reservoirs."""

from functools import lru_cache

import numpy as np
from compose_dev import split
from dynamics_data import allocate, locate, render, root
from dynamics_pilot import save
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics import accumulate, decay
from aivudu.dynamics_qwen import synthesize_integrator


@lru_cache
def data(j):
    files = [np.load(root / name) for name in ["fit.npz", "more.npz"]]
    return tuple(np.concatenate([f[k] for f in files]) for k in (f"x{j}", "e", "read"))


@lru_cache
def reservoir(j):
    slot = allocate()[j + 1]
    x, e, ask = data(j)
    pos, neg = ("+-", "UD")[j]
    return synthesize_integrator(
        slot,
        accumulate(pos + neg, slot.chosen),
        decay(slot.chosen, half_life_tokens=128),
        native=np.load(root / f"base{j}.npz"),
        inputs=x,
        signal=(e == pos).astype(int) - (e == neg),
        query=(e == "?") | ask,
        penalty=45,
    )


def measure(q, p, ids, second=False):
    d = q.dump(second=second)
    t = p.trace(d)
    t["port"] = (
        d["final_output"].reshape(-1, 4096)[:, p.positive.channel]
        - d["final_output"].reshape(-1, 4096)[:, p.negative.channel]
    )
    return {k: v.tolist() for k, v in t.items()}


def dev():
    with open_probe(model) as q:
        for j, name in enumerate(["X", "Y", "original"]):
            p = reservoir(j % 2)
            q.context("observe", save(name, p.factors(native_decay=j == 2)))
            q.layer(p.positive.layer)
            runs = []
            for seq in ["++?--?", "--?++?", "++", "--", "+" * 16, "-" * 14, "+-+-+--++"]:
                if j == 2 and seq not in ("++", "--"):
                    continue
                if j == 1:
                    seq = seq.translate(str.maketrans("+-", "UD"))
                text = "Rain overnight.\n" + render(seq)
                if len(seq) == 2:
                    text += (
                        "Several buildings line the road. We walked past a small store with a blue door. " * 6
                        + "Done.\n"
                    )
                ids = split(q, text)
                q.step(ids, start=True)
                e = locate(q, ids)
                t = measure(q, p, ids)
                ix = e != "."
                print(
                    name,
                    seq,
                    np.round(np.array(t["state"])[ix], 3),
                    round(t["state"][-1], 3),
                    np.round(np.array(t["port"])[e == "?"], 3),
                    flush=True,
                )
                runs.append(dict(text=text, ids=ids, e="".join(e), **t))
            write(root / (name + "-dev.json"), runs)


if __name__ == "__main__":
    dev()
