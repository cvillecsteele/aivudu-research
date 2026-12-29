"""Construct an independent correction and the guarded workshop writer."""

import time
from dataclasses import replace

import numpy as np
from compose_build import DIRECTION, P, W, config, labels, model, original, permit, root, save
from compose_dev import extract
from composition_cases import CAL, FIT, PORT, render
from qwen4_probe import open_probe

from aivudu.composition import conditional_write, expose_on_event
from aivudu.latch import compile_latch


def source(link):
    p = permit()
    if not link:
        return p
    x = []
    on = []
    for i in range(len(FIT) + len(CAL)):
        d = np.load(root / f"fit{i}.npz")
        x.append(d["x"])
        on.extend(labels(d["ids"]) == "O")
    return expose_on_event(p, np.vstack(x), np.array(on))


def downstream(q, link):
    p = source(link)
    name = "guard" if link else "independent"
    path = save(name, p.factors(direction=DIRECTION))
    config(q, path)
    rows = []
    events = []
    active = []
    ports = []

    def sample(ids, port):
        q.step(ids, start=True)
        d, w = extract(q)
        a = P.trajectory(d)["state"]
        e = labels(ids)
        x = w["hc_mixed"].reshape(-1, 2048)
        rows.append(x)
        events.extend(e)
        active.extend(a > 4)
        reads = np.zeros(len(ids), bool)
        if port == 1:
            reads[-1] = True
        ports.extend(reads)
        ix = e == "O"
        print(
            name,
            "".join(e[e != "-"]),
            np.round(a[ix], 2),
            np.round(d["final_output"].reshape(-1, 4096)[ix, P.channel], 2),
        )

    for i, (prefix, seq) in enumerate(FIT + [("", s) for s in CAL[:10]]):
        sample(q.encode(prefix + render(seq) + PORT[i % 2], prompt=True), i % 2)
    np.savez(root / f"{name}-inputs.npz", x=np.vstack(rows), e=events, on=active, read=ports)


def plans(link):
    p = source(link)
    data = np.load(root / ("guard-inputs.npz" if link else "independent-inputs.npz"))
    if link:
        with np.load(root / "independent-inputs.npz") as natural:
            for field in ("e", "read"):
                if not np.array_equal(data[field], natural[field]):
                    raise ValueError("guard inputs must match the unmodified construction histories")
    x = data["x"]
    e = data["e"]
    y = (e == "O").astype(int) + 2 * (e == "C") + 3 * data["read"]
    w = compile_latch(W, np.load(root / "native38.npz")["kernel"], x, y, penalty=2.0)
    w = replace(w, value_gain=25)
    if link:
        w = conditional_write(p, w, x, e == "O", data["on"])
    return p, w


def program(link, *, disable="", ports=True, correct=False):
    p, w = plans(link)
    if disable == "link":
        p = source(False)

    def disabled(plan, letter):
        a = plan.readers.copy()
        if disable == letter + "-writer":
            a[1:3] = 0
        if disable == letter + "-reader":
            a[3] = 0
        return replace(plan, readers=a)

    pf = disabled(p, "P").factors(direction=DIRECTION)
    wf = disabled(w, "W").factors(boost=0.08)
    if ports:
        if correct:
            d = np.load(root / "joint-port.npz")
            pf["output.weight"] = (d["a"], d["b"])
        else:
            d = np.load(root / "permit-port.npz")
            pf["output.weight"] = (d["a"], d["b"])
            wf["output.weight"] = original()["output.weight"]
    return pf, wf


def main():
    start = time.monotonic()
    with open_probe(model) as q:
        for link in (False, True):
            downstream(q, link)
            save("F0" if link else "E0", *program(link))
            print("saved", link, time.monotonic() - start)


if __name__ == "__main__":
    main()
