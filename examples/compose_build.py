"""Rebuild the original W, construct P in isolation and compose the two."""

import hashlib
import json
import time

import numpy as np
from compose_collect import model, root
from composition_cases import CAL, FIT, PORT, render
from latch_build import build
from latch_dev import output
from qwen4_probe import VOCAB, open_probe

from aivudu.composition import compose_factors, export_composition
from aivudu.latch import Register, compile_latch, readout_factors

P = Register(37, 8, 94, 87)
W = Register(38, 29, 55, 73)
TOKENS = ((7764, 37654), (14778, 11855))
DIRECTION = np.random.default_rng(71).choice([-1, 1], 2048) * 0.09


def save(name, *parts):
    path = root / (name + ".gguf")
    blob = export_composition(*parts)
    if path.exists() and path.read_bytes() != blob:
        raise ValueError(f"refusing to replace {path}")
    path.write_bytes(blob)
    metadata = {}
    for key, (a, b) in compose_factors(*parts).items():
        metadata[key] = dict(
            rank=len(a),
            active=int(np.sum(a.any(1) & b.any(0))),
            nonzero=int(np.count_nonzero(a) + np.count_nonzero(b)),
        )
    (root / (name + ".json")).write_text(
        json.dumps(
            dict(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob), projections=metadata), indent=2
        )
    )
    return path


def labels(ids):
    e = np.full(len(ids), "-")
    for i in range(3, len(ids)):
        if tuple(ids[i - 3 : i]) == (11217, 682, 978):
            e[i] = {11340: "G", 62174: "R"}.get(ids[i], "-")
        if tuple(ids[i - 2 : i]) == (24279, 682):
            e[i] = {8660: "O", 7629: "C"}.get(ids[i], "-")
    return e


def permit():
    x = []
    events = []
    for i in range(len(FIT) + len(CAL)):
        d = np.load(root / f"fit{i}.npz")
        e = labels(d["ids"])
        y = (e == "G").astype(int) + 2 * (e == "R")
        if i % 2 == 0:
            y[-1] = 3
        events.extend(y)
        x.append(d["x"])
    plan = compile_latch(P, np.load(root / "native37.npz")["kernel"], np.vstack(x), events, penalty=2.0)
    plan.key_bias = 80
    plan.key_gain = 230
    return plan


def original():
    plan = build(True)
    w = plan.factors(boost=0.08)
    w["output.weight"] = output()
    assert export_composition(w) == (root / "original/candidate.gguf").read_bytes()
    return w


def config(q, adapter):
    q.context("observe", adapter)
    q.layer(P.layer)
    q.layer(W.layer, second=True)


def history(seq):
    p = w = 0
    for c in seq:
        if c in "GR":
            p = int(c == "G")
        if c in "OC":
            w = int(c == "O")
    return p, w


def main():
    t = time.monotonic()
    plan = permit()
    p = plan.factors(direction=DIRECTION)
    path = save("permit-memory", p)
    groups = [[], [], []]
    with open_probe(model) as q:
        config(q, path)
        for i, seq in enumerate(CAL):
            port = int(i in (6, 7, 11, 12))
            ids = q.encode(render(seq) + PORT[port], prompt=True)
            h, logits = q.step(ids, start=True)
            d = q.dump()
            val = P.read(d["new_state"])
            print(
                seq,
                port,
                history(seq),
                round(val, 4),
                round(float(d["final_output"].reshape(-1, 4096)[-1, P.channel]), 3),
                round(time.monotonic() - t, 1),
            )
            token = TOKENS[0][history(seq)[0]] if not port else int(logits.argmax())
            y, _ = q.step((token,))
            groups[2 if port else history(seq)[0]].append(h)
            groups[2].append(y)
            np.savez(root / f"port{i}.npz", h=h, y=y, ids=ids, l=logits, **P.trajectory(d))
        out = readout_factors(*groups, TOKENS[0], VOCAB)
        p["output.weight"] = out
        np.savez(root / "permit-port.npz", a=out[0], b=out[1])
        save("C", p)
        w = original()
        save("B", w)
        save("D", w, p)
        config(q, root / "D.gguf")
        ids = q.encode(render("GO") + PORT[1], prompt=True)
        q.step(ids[:-16], start=True)
        q.save()
        for _ in range(2):
            q.restore()
            _, logits = q.step(ids[-16:])
            print(
                "restore",
                P.read(q.dump()["new_state"]),
                W.read(q.dump(second=True)["new_state"]),
                logits.argmax(),
            )


if __name__ == "__main__":
    main()
