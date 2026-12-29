"""Test an internal relay from the accumulator to native retention preactivations."""

import time

import numpy as np
from governor_build import calibration, export, make, readouts, slots
from governor_capture import configure, observe
from governor_dev import model, open_probe, root
from resource_inventory import rows, write

from aivudu.governor import horizon_shift
from aivudu.latch import _ridge


def run():
    start = time.monotonic()
    regs = [s.resource for s in slots()]
    heads = calibration()["heads"]
    g = make()
    direction = np.random.default_rng(218).choice([-1.0, 1.0], 2048) * 0.2
    link = g.factors(direction)
    path = export("relay", link)
    ds = {d["id"]: d for d in rows(root / "dev.jsonl")}
    x, y = [], []

    def forward(q, key, n):
        d = ds[key]
        a, _, z = observe(q, regs, d["ids"] + d["out"][:n], True)
        return a, readouts(a, z, d["close"])

    with open_probe(model) as q:
        for arm in [None, path]:
            configure(q, regs, arm)
            for key in ["multiply0", "div0", "mod0", "sum0", "seq0", "power0"]:
                a, _ = forward(q, key, 140)
                x.extend(a["downstream"])
                value = a["output"][:, regs[0].channel]
                y.extend(np.zeros_like(value) if arm is None else value)
        read = _ridge(x, np.array(y), 5.0)
        control = horizon_shift(regs[1].layer, heads, read, 20.0)
        dynamic = export("horizonDynamic", link, control)
        trials = []
        for arm in [path, dynamic]:
            configure(q, regs, arm)
            for key in ["sum3", "check2", "digits3", "seq3", "div1", "power1"]:
                a, item = forward(q, key, 120)
                pick = a["output"][:, regs[0].channel]
                pred = a["downstream"] @ read
                trials.append(
                    dict(
                        id=key,
                        arm=arm.stem,
                        **item,
                        actual=pick.tolist(),
                        prediction=pred.tolist(),
                        retention=np.exp(a["log_retention"][:, heads]).mean(1).tolist(),
                    )
                )
                print(
                    arm.stem,
                    key,
                    round(float(np.corrcoef(pick, pred)[0, 1]), 3),
                    trials[-1]["persistence"],
                    flush=True,
                )
    write(root / "horizon.json", dict(seconds=time.monotonic() - start, trials=trials))


if __name__ == "__main__":
    run()
