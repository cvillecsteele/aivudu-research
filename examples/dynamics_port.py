"""Attach a two-word readout to the regulator and test in stock llama.cpp."""

import os
import subprocess

import numpy as np
from compose_dev import split
from dynamics_band import factors
from dynamics_data import ASK, render, root
from dynamics_pilot import save
from dynamics_repeat import repeated
from dynamics_run import setup
from latch_collect import model
from qwen4_probe import EOS, VOCAB, open_probe
from resource_inventory import write

from aivudu.dynamics_qwen import transplant
from aivudu.latch import readout_factors
from aivudu.resources import digest

DIRECTION = np.random.default_rng(751).choice([-1.0, 1.0], 2048) * 0.09
FIT = ["+?", "-?", "++?", "--?", "+?-?", "-?+?", "++?--?", "--?++?", "+?--?", "-?++?", "?", "+-?"]
WORDS = ["iron", "gold"]
BLIND = [
    ("A street fair.", "+?", 1),
    ("At sunset.", "-?", 0),
    ("A storm passed.", "+?-?", 1),
    ("Before noon.", "-?+?", 0),
    ("The sun rose.", "+?--?", 0),
    ("Autumn leaves.", "-?++?", 1),
]


def test_cases():
    return [dict(text=t + "\n" + render(seq) + ASK, expected=b, seq=seq) for t, seq, b in BLIND]


def construct(q):
    blocks = factors(direction=DIRECTION)
    setup(q, save("visible", blocks))
    states = [[], []]
    quiet = []
    rows = []
    y = repeated().target.positive
    tokens = [q.encode(w) for w in WORDS]
    if any(len(t) != 1 for t in tokens):
        raise ValueError(tokens)
    tokens = [t[0] for t in tokens]
    for i, seq in enumerate(FIT):
        text = ["", "A message.\n", "December.\n"][i % 3] + render(seq)
        ids = split(q, text)
        q.step(ids, start=True)
        before = q.dump(second=True)["new_state"]
        q.save()
        rest = q.encode(text + ASK, prompt=True)
        if rest[: len(ids)] != ids:
            raise ValueError("prefix")
        for bit in (0, 1):
            q.restore()
            wanted = transplant(q, y, bit * 12, before, second=True)
            h, _ = q.step(rest[len(ids) :])
            d = q.dump(second=True)
            if not np.array_equal(wanted, d["state_predelta"]):
                raise ValueError("swap")
            states[bit].append(h)
            quiet.append(q.step([tokens[bit]])[0])
            rows.append(
                dict(
                    text=text,
                    requested=bit,
                    before=y.read(before),
                    after=y.read(d["new_state"]),
                    port=float(d["final_output"].reshape(-1, 4096)[-1, y.channel]),
                )
            )
        print("cal", seq, round(rows[-1]["before"], 2), [round(r["port"], 2) for r in rows[-2:]], flush=True)
    for text in ["How many months in a year?", "What is a walnut?", "Capital of France?", "List two rivers."]:
        quiet.append(q.step(q.encode(text, prompt=True), start=True)[0])
    a, b = readout_factors(*states, quiet, tokens, VOCAB, gains=(36.0, 36.0))
    np.savez(root / "readout.npz", off=states[0], on=states[1], quiet=quiet, a=a, b=b)
    path = save("meter", blocks, {"output.weight": (a, b)})
    write(
        root / "port-freeze.json",
        dict(
            calibration=rows,
            words=WORDS,
            tokens=tokens,
            tests=test_cases(),
            hash=digest(path),
            criterion="word + EOS on all six cases, and both forced states on each history",
        ),
    )
    return path, tokens


def assess(q, path, tokens):
    setup(q, path)
    y = repeated().target.positive
    rows = []
    for trial in test_cases():
        ids = q.encode(trial["text"], prompt=True)
        prefix = split(q, trial["text"][: -len(ASK)])
        if ids[: len(prefix)] != prefix:
            raise ValueError("prefix")
        q.step(prefix, start=True)
        before = q.dump(second=True)["new_state"]
        q.save()
        for bit in [None, 0, 1]:
            q.restore()
            wanted = before if bit is None else transplant(q, y, bit * 12, before, second=True)
            _, z = q.step(ids[len(prefix) :])
            d = q.dump(second=True)
            if not np.array_equal(wanted, d["state_predelta"]):
                raise ValueError("swap")
            first = int(z.argmax())
            second = int(q.step([first])[1].argmax())
            ideal = trial["expected"] if bit is None else bit
            row = dict(
                seq=trial["seq"],
                patch=bit,
                pre=y.read(before),
                post=y.read(d["new_state"]),
                token_ids=[first, second],
                expected=ideal,
                ok=first == tokens[ideal] and second == EOS,
            )
            print(row, flush=True)
            rows.append(row)
    write(root / "port-blind.json", rows)


def stock(path, trial):
    cmd = ["examples/try_gguf.sh", str(model), trial["text"], str(path)]
    output = subprocess.check_output(cmd, text=True, env=dict(os.environ, AIVUDU_MAX_TOKENS="5")).strip()
    return dict(**trial, output=output, ok=output == WORDS[trial["expected"]] + " [end of text]")


def main():
    with open_probe(model) as q:
        path, tokens = construct(q)
        assess(q, path, tokens)
    result = [stock(path, t) for t in test_cases()]
    write(root / "stock.json", result)
    print(result)


if __name__ == "__main__":
    main()
