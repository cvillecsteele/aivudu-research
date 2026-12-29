from dataclasses import replace

import numpy as np
from latch_cases import CONSTRUCTION, READ, REFINEMENT, RESET, SET
from latch_collect import model, root
from qwen4_probe import open_probe

from aivudu.latch import Register, compile_latch


def build(refined=False):
    data = [np.load(root / f"c{i}.npz") for i in range(len(CONSTRUCTION))]
    texts = CONSTRUCTION.copy()
    if refined:
        texts += REFINEMENT
        data.extend(np.load(root / f"r{i}.npz") for i in range(len(REFINEMENT)))
    rows = []
    events = []
    for text, d in zip(texts, data, strict=True):
        ids = d["ids"]
        e = np.zeros(len(ids), int)
        for j in range(3, len(ids)):
            if tuple(ids[j - 2 : j]) == (24279, 682):
                e[j] = {8660: 1, 7629: 2}.get(ids[j], 0)
        if text.endswith(READ):
            e[-1] = 3
        rows.append(d["hc_mixed"].reshape(-1, 2048))
        events.extend(e)
    latch = compile_latch(Register(38, 29, 55, 73), data[0]["kernel"], np.vstack(rows), events)
    return latch if refined else replace(latch, key_bias=24, key_gain=44, beta_gain=11)


def observe(q, latch, text):
    ids = q.encode(text, prompt=True)
    h, logits = q.step(ids, start=True)
    d = q.dump()
    r = latch.register
    t = r.trajectory(d)
    x = d["hc_mixed"].reshape(-1, 2048)
    scores = latch.scores(x)
    print(
        text[:24],
        len(ids),
        "peaks",
        scores[:, 1:].max(0).round(2),
        "state",
        t["state"].min().round(3),
        t["state"].max().round(3),
        round(r.read(d["new_state"]), 4),
        "read",
        d["attn_output"].reshape(-1, 4096)[-1, r.channel],
        "z",
        d["linear_attn_qkvz"].reshape(-1, 12288)[-1, 8192 + r.channel],
        "final",
        d["final_output"].reshape(-1, 4096)[-1, r.channel],
        "logits",
        logits.argmax(),
        logits[[14778, 11855]].round(2),
        logits.max(),
    )
    return h, logits, t, scores


if __name__ == "__main__":
    latch = replace(build(), value_gain=17, query_gain=24, gate_gain=19)
    path = root / "first.gguf"
    path.write_bytes(latch.gguf())
    with open_probe(model) as q:
        q.context("observe", path)
        q.layer(38)
        for i, text in enumerate(
            [
                READ,
                SET + "\n" + READ,
                RESET + "\n" + READ,
                SET + "\n" + RESET + "\n" + READ,
                SET + "\nThe cat sat on a mat.\n" + READ,
                SET + "\nName a city.",
                SET + "\n" + "A small bird flew past the window. " * 10 + "\n" + READ,
            ]
        ):
            h, logits, t, scores = observe(q, latch, text)
            np.savez(root / f"first{i}.npz", h=h, logits=logits, scores=scores, **t)
