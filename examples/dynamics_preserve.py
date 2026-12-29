"""Identical-token replay, free greedy continuations, and an existing interlock."""

import os

os.environ.setdefault("AIVUDU_COMPOSE_DIR", "adapters/composition/clean")
import numpy as np
from compose_build import P, W
from compose_build import root as clean
from compose_dev import coords, extract, observe, split
from compose_interlock import program
from composition_cases import render as old
from dynamics_data import locate, render, root
from dynamics_pilot import save
from dynamics_run import setup, tank
from latch_collect import model
from qwen4_probe import EOS, open_probe
from resource_inventory import write

TASKS = [
    ("", "What is the capital of Italy? One word."),
    ("", "Complete the sequence 2, 4, 6,"),
    ("++?", "Name two oceans."),
    ("--?", "Give the opposite of cold."),
    ("+?-?", "How many sides does a triangle have?"),
    ("-?+?", "Translate hello to Spanish."),
]
VARIANTS = ["base", "A0", "AB", "linked2", "D", "meter", "balance"]


def logprob(z):
    m = z.astype(float) - float(z.max())
    return m - np.log(np.exp(m).sum())


def metrics(ref, z):
    p = logprob(ref)
    t = logprob(z)
    best, second = np.argsort(ref)[-2:][::-1]
    return dict(
        kl=float(np.exp(p) @ (p - t)),
        tv=float(abs(np.exp(p) - np.exp(t)).sum() / 2),
        margin=float(ref[best] - ref[second]),
        adapted_margin=float(z[best] - z[second]),
        reference=int(best),
        actual=int(z.argmax()),
        ref_logp=float(p[best]),
        new_logp=float(t[best]),
    )


def capture(q, variant):
    x = tank(0)
    y = tank(1)
    a, b = extract(q)
    out = [x.trace(a), y.positive.trajectory(b) if variant in ("D", "meter") else y.trace(b)]
    result = []
    for i, t in enumerate(out):
        d = [a, b][i]
        reg = [x, y][i].positive
        t["port"] = d["final_output"].reshape(-1, 4096)[:, reg.channel]
        result.append({k: v.tolist() for k, v in t.items()})
    return result


def greedy(q, z):
    ids = []
    text = bytearray()
    for _ in range(8):
        token = int(z.argmax())
        ids.append(token)
        if token == EOS:
            break
        q.send("piece", token)
        n, stop = map(int, q.source.readline().split())
        text += q.source.read(n)
        if stop:
            break
        _, z = q.step([token])
    return dict(tokens=ids, answer=text.decode(errors="replace"))


def native(q):
    base = []
    result = {}
    for variant in VARIANTS:
        setup(q, None if variant == "base" else root / (variant + ".gguf"))
        rows = []
        for i, (s, question) in enumerate(TASKS):
            text = render(s) + question
            ids = q.encode(text, prompt=True)
            _, z = q.step(ids, start=True)
            prompt = capture(q, variant)
            q.save()
            free = greedy(q, z)
            q.restore()
            replay = free["tokens"] if variant == "base" else base[i][1]
            consume = [n for n in replay if n != EOS]
            if consume:
                _, last = q.step(consume)
                trace = capture(q, variant)
            else:
                last = z
                trace = None
            if variant == "base":
                base.append((z, replay, last))
            row = dict(
                text=text,
                ids=ids,
                events="".join(locate(q, ids)),
                **free,
                replay=consume,
                identical=free["tokens"] == replay,
                prefill=prompt,
                native=trace,
                first=metrics(base[i][0], z),
                after=metrics(base[i][2], last),
            )
            print(variant, i, row["identical"], round(row["first"]["kl"], 4), free["answer"], flush=True)
            rows.append(row)
        result[variant] = rows
        write(root / f"native-{variant}.json", rows)


def coexist(q):
    interlock = program(True, correct=True)
    if save("previous", *interlock).read_bytes() != (clean / "F.gguf").read_bytes():
        raise ValueError("wrong interlock")
    paths = [root / "previous.gguf", save("coexist", *interlock, tank(0).factors(), tank(1).factors())]
    histories = [("++U", "GO"), ("--D", "RO"), ("+-D", "GC"), ("-+U", "GOR")]
    rows = []
    for path in paths:
        q.context("observe", path)
        q.layer(P.layer)
        q.layer(W.layer, second=True)
        for s, t in histories:
            text = render(s) + old(t)
            ids = split(q, text)
            q.step(ids, start=True)
            before = coords(extract(q))
            q.save()
            answers = []
            for j in (0, 1):
                q.restore()
                answers.append(observe(q, j))
            rows.append(dict(adapter=path.stem, text=text, ids=ids, before=before, answers=answers))
            print(path.stem, s, t, before, [a["ids"] for a in answers], flush=True)
    write(root / "coexist.json", rows)


if __name__ == "__main__":
    with open_probe(model) as q:
        native(q)
        coexist(q)
