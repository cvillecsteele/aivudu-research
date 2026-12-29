import numpy as np
from compose_dev import split
from dynamics_data import NEUTRAL, allocate, locate, render, root
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.composition import export_composition
from aivudu.dynamics import accumulate, decay
from aivudu.dynamics_qwen import synthesize_integrator


def plan(index=0, half=128, beta=0.025):
    graph, a, b = allocate()
    slot = (a, b)[index]
    f = np.load(root / "fit.npz")
    e = f["e"]
    pos, neg = ("+-", "UD")[index]
    return synthesize_integrator(
        slot,
        accumulate(pos + neg, slot.chosen),
        decay(slot.chosen, half_life_tokens=half),
        native=np.load(root / f"base{index}.npz"),
        inputs=f[f"x{index}"],
        signal=(e == pos).astype(int) - (e == neg),
        query=(e == "?") | f["read"],
        beta=beta,
    )


def save(name, *parts):
    path = root / (name + ".gguf")
    blob = export_composition(*parts)
    if path.exists() and path.read_bytes() != blob:
        raise ValueError(f"adapter changed {name}")
    if not path.exists():
        path.write_bytes(blob)
    return path


def collect(refined=False):
    with open_probe(model) as q:
        for j in (0, 1):
            p = plan(j)
            print(p.positive, p.negative, p.alpha_offset, flush=True)
            seqs = (
                ["++++++---++--", "---+++--", "++?++?", "++++", "----", "+++++++++++++++"]
                if j == 0
                else ["UUUUDDD", "DDDUUU", "UUUU"]
            )
            for native in [False, True] if not j else [False]:
                name = ("refined" if refined else "pilot") + str(j) + ("native" if native else "")
                path = save(
                    name, p.factors(native_decay=native, compensate=refined, threshold=30 / 110, key_gain=110)
                )
                q.context("observe", path)
                q.layer(p.positive.layer)
                trials = []
                for i, seq in enumerate(seqs):
                    if native and i != 3:
                        continue
                    ids = split(
                        q, "Tuesday.\n" + render(seq) + ((NEUTRAL * 5).rstrip() + "\n" if i in (3, 4) else "")
                    )
                    q.step(ids, start=True)
                    d = q.dump()
                    t = p.trace(d)
                    labels = locate(q, ids)
                    ix = np.flatnonzero(labels != ".")
                    print(
                        name,
                        seq,
                        "state",
                        t["state"][ix].round(3),
                        "end",
                        round(t["state"][-1], 4),
                        "write",
                        t["write"][ix].round(3),
                        "half",
                        round(-0.693 / np.log(t["decay"]).mean(), 1),
                        flush=True,
                    )
                    trials.append(
                        dict(ids=ids, seq=seq, events=ix.tolist(), **{k: v.tolist() for k, v in t.items()})
                    )
                write(root / (name + ".json"), trials)


if __name__ == "__main__":
    import sys

    collect("--refined" in sys.argv)
