"""Observe the natural downstream response to an upstream read. No patches in synthesis."""

import numpy as np
from dynamics_data import render, root
from dynamics_pilot import save
from dynamics_run import capture, setup, tank
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

DIRECTION = np.random.default_rng(216).choice([-1.0, 1.0], 2048) * 0.055
FIT = [
    "++?",
    "--?",
    "+?",
    "-?",
    "?",
    "U++?",
    "D--?",
    "U?",
    "D?",
    "++?--?",
    "--?++?",
    "+?-?",
    "-?+?",
    "++?-?-?",
    "--?+?+?",
    "D+?",
    "U-?",
    "D?U?",
    "U+?D-?",
    "++?--?--?",
    "--?++?++?",
    "?+?+?-?-?",
]


def relay():
    with open_probe(model) as q:
        setup(q, save("source", tank(0).factors(direction=DIRECTION)))
        inputs = []
        runs = []
        for i, s in enumerate(FIT):
            prefix = ["", "A work day.\n", "The room was empty.\n", "On a walk.\n"][i // 5 % 4]
            r = capture(q, prefix + render(s), [0])
            runs.append(r)
            inputs.append(q.dump(second=True)["hc_mixed"].reshape(-1, 2048))
            ix = np.array(list(r["e"])) == "?"
            print(
                s, np.array(r["0"]["state"])[ix].round(3), np.array(r["0"]["port"])[ix].round(2), flush=True
            )
        write(root / "relay-fit.json", runs)
        np.savez(
            root / "relay.npz",
            x=np.vstack(inputs),
            state=np.concatenate([r["0"]["state"] for r in runs]),
            event=np.array(list("".join(r["e"] for r in runs))) == "?",
        )


if __name__ == "__main__":
    relay()
