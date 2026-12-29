"""A sign readout for the upstream integrator with matched direction controls."""

import numpy as np
from compose_dev import split
from dynamics_data import ASK, render, root
from dynamics_pilot import save
from dynamics_port import WORDS, stock
from dynamics_relay import DIRECTION
from dynamics_run import setup, tank
from latch_collect import model
from qwen4_probe import EOS, VOCAB, open_probe
from resource_inventory import write

from aivudu.dynamics_qwen import transplant
from aivudu.latch import readout_factors
from aivudu.resources import digest

FIT = ["+", "-", "++", "--", "", "+-", "-+", "++-", "--+", ""]
BLIND = [
    ("The sky cleared.", "+", 1),
    ("Dinner was ready.", "-", 0),
    ("An early flight.", "++", 1),
    ("A gust of wind.", "--", 0),
    ("A meeting.", "-++", 1),
    ("At the harbor.", "+--", 0),
]


def samples(q, text):
    x = tank(0)
    ids = q.encode(text + ASK, prompt=True)
    prefix = split(q, text)
    if ids[: len(prefix)] != prefix:
        raise ValueError("prefix")
    q.step(prefix, start=True)
    before = q.dump()["new_state"]
    q.save()
    for value in (None, -0.42, 0.42):
        q.restore()
        wanted = before if value is None else transplant(q, x, value, before)
        h, z = q.step(ids[len(prefix) :])
        d = q.dump()
        if not np.array_equal(wanted, d["state_predelta"]):
            raise ValueError("patch")
        t = x.trace(d)
        port = d["final_output"].reshape(-1, 4096)[-1]
        yield (
            dict(
                text=text,
                patch=value,
                before=x.read(before),
                after=float(t["state"][-1]),
                port=float(port[x.positive.channel] - port[x.negative.channel]),
            ),
            h,
            z,
        )


def main():
    x = tank(0)
    groups = [[], []]
    protect = []
    calibration = []
    tests = [dict(text=t + "\n" + render(s) + ASK, seq=s, expected=b) for t, s, b in BLIND]
    with open_probe(model) as q:
        setup(q, root / "source.gguf")
        tokens = [q.encode(w)[0] for w in WORDS]
        for i, s in enumerate(FIT):
            text = ["Today.\n", "Details.\n", "Monday.\n"][i % 3] + render(s)
            for r, h, _z in samples(q, text):
                calibration.append(r)
                if abs(r["after"]) < 0.10:
                    continue
                bit = int(r["after"] > 0)
                groups[bit].append(h)
                protect.append(q.step([tokens[bit]])[0])
            print(s, np.round([r["port"] for r in calibration[-3:]], 2), flush=True)
        for question in ["Three plus three?", "Name an animal.", "A synonym for fast.", "Name a fruit."]:
            protect.append(q.step(q.encode(question, prompt=True), start=True)[0])
        a, b = readout_factors(*groups, protect, tokens, VOCAB, gains=(36.0, 36.0))
        path = save("balance", x.factors(direction=DIRECTION), {"output.weight": (a, b)})
        np.savez(root / "balance.npz", off=groups[0], on=groups[1], quiet=protect, a=a, b=b)
        write(
            root / "balance-freeze.json",
            dict(
                calibration=calibration,
                words=WORDS,
                tokens=tokens,
                tests=tests,
                hash=digest(path),
                criterion="word + EOS on six ordinary cases and both forced signs for each",
            ),
        )
        setup(q, path)
        rows = []
        for trial in tests:
            for r, _h, z in samples(q, trial["text"][: -len(ASK)]):
                first = int(z.argmax())
                second = int(q.step([first])[1].argmax())
                bit = trial["expected"] if r["patch"] is None else int(r["patch"] > 0)
                rows.append(
                    dict(
                        **r,
                        token_ids=[first, second],
                        expected=bit,
                        ok=first == tokens[bit] and second == EOS,
                    )
                )
                print(rows[-1], flush=True)
        write(root / "balance-blind.json", rows)
    write(root / "balance-stock.json", [stock(path, t) for t in tests])


if __name__ == "__main__":
    main()
