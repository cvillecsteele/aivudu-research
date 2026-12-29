"""Five bands, independently specified histories, then the identical histories composed."""

from dataclasses import asdict

import numpy as np
from dynamics_data import render, root
from dynamics_pilot import save
from dynamics_run import capture, setup, tank
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import read, write

from aivudu.dynamics import Integrator
from aivudu.resources import digest

NAMES = [
    "Tulips bloomed.",
    "The wind changed.",
    "An old book.",
    "Laundry day.",
    "A light came on.",
    "Late in June.",
    "She packed a bag.",
    "A train passed.",
    "The woods were dark.",
    "At the mill.",
    "Boots by the door.",
    "They sailed east.",
    "A short delay.",
    "A distant port.",
    "Cows grazed.",
    "The horse slept.",
    "Coffee after lunch.",
    "We drove north.",
    "Two red apples.",
    "The bakery closed.",
    "A cool night.",
    "A lighthouse.",
    "Heavy traffic.",
    "Music played.",
    "I found a pen.",
    "Bread and jam.",
]
FILL = [
    "A child looked out the window.",
    "We ate soup and told stories by the fire.",
    "There was little to see along the trail except for a few tall pines.",
    "She folded the paper and put it in a drawer.",
]


def cases():
    rows = []
    for i, name in enumerate(NAMES):
        x, y = i % 5 - 2, (i * 2 + i // 5) % 5 - 2
        a = "+" * x + "-" * (-x)
        b = "U" * y + "D" * (-y)
        gap = FILL[(i + 1) % 4] + "\n"
        if i < 20:
            text = render(a + b if i % 2 else b + a)
        else:
            a, b = [("+-", "DU"), ("-+", "UD"), ("+-+", "DUD"), ("--+", "UUD"), ("++-", "DDU"), ("", "")][
                i - 20
            ]
            text = render(a[:1] + b[:1]) + gap * (i % 3) + render(a[1:] + b[1:])
            x = y = None
        rows.append(
            dict(
                text=name + "\n" + text + (FILL[i % 4] + "\n") * ([1, 2, 3, 6][i // 5 % 4] if i < 20 else 1),
                levels=[x, y],
            )
        )
    return rows


def fit(j):
    rows = read(root / f"A{j}-dev.json")
    # Simple exponential model, median signed contribution on development events only.
    alpha = float(np.exp(np.mean(np.log(np.concatenate([r[str(j)]["decay"] for r in rows])))))
    gains = []
    for r in rows[:5]:
        s = np.array(r[str(j)]["state"])
        u = stimuli(r, j)
        gains.extend(((s - alpha * np.r_[0, s[:-1]]) * u)[u != 0])
    return Integrator(alpha, float(np.median(gains)))


def stimuli(r, j):
    pos, neg = ("+-", "UD")[j]
    return np.array([int(c == pos) - int(c == neg) for c in r["e"]])


def run():
    save("AB", tank(0).factors(), tank(1).factors())
    plans = {"A0": [0], "A1": [1], "AB": [0, 1]}
    manifest = dict(
        ensembles=cases(),
        calibration="geometric gate mean, median signed innovation over first five development histories",
        models=[asdict(fit(j)) for j in (0, 1)],
        requirements=[asdict(tank(j).accumulator) for j in (0, 1)],
        decay=[asdict(tank(j).leak) for j in (0, 1)],
        minimum_level_accuracy=0.9,
        level_rule="nearest nominal quarter unit at last event (zero if no events uses terminal), "
        "require ordered medians",
        decay_rule="median signed log endpoint half-life from last event to end for nonzero level "
        "trials, nondecay counts as infinity",
        adapters={k: digest(root / (k + ".gguf")) for k in plans},
    )
    write(root / "A-freeze.json", manifest)
    with open_probe(model) as q:
        for name, indices in plans.items():
            setup(q, root / (name + ".gguf"), indices)
            rows = []
            for i, case in enumerate(manifest["ensembles"]):
                row = capture(q, case["text"], indices)
                rows.append(dict(levels=case["levels"], **row))
                print(name, i, [round(row[str(j)]["state"][-1], 3) for j in indices], flush=True)
            write(root / f"{name}-blind.json", rows)


if __name__ == "__main__":
    run()
