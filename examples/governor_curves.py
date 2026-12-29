"""Measure isolated static actuators and read-channel range on common prefixes."""

import time

import numpy as np
from governor_build import calibration, diff, export, make, readouts, slots, static
from governor_capture import configure, observe
from governor_dev import model, open_probe, root
from resource_inventory import rows, write


def main():
    start = time.monotonic()
    regs = [a.resource for a in slots()]
    cases = {d["id"]: d for d in rows(root / "dev.jsonl")}
    tests = [("multiply0", 8), ("sum0", 48), ("seq0", 88), ("power0", 138), ("div1", 144), ("check1", 63)]
    programs = {"base": None, "carrier": make().factors()}
    for k, levels in {"horizon": [3, 6, 9], "downstream": [2, 6, 15], "residual_out": [2, 6, 15]}.items():
        for strength in levels:
            programs[k + str(strength)] = static(k, strength)
    trials = []
    refs = {}
    c = calibration()
    with open_probe(model) as q:
        for name, factors in programs.items():
            path = export(name, factors) if factors else None
            configure(q, regs, path)
            for key, n in tests:
                d = cases[key]
                a, _, z = observe(q, regs, d["ids"] + d["out"][:n], True)
                vals = readouts(a, z, d["close"])
                if name == "base":
                    refs[key] = (z, vals)
                p, ref = refs[key]
                r = regs[0]
                section = slice(len(d["ids"]), None)
                obs = dict(
                    name=name,
                    id=key,
                    n=n,
                    **vals,
                    **diff(p, z, ref, vals),
                    pick_q=np.quantile(a["output"][section, r.channel], [0.1, 0.5, 0.9]).tolist(),
                    state_q=np.quantile(a["state"][section], [0.1, 0.5, 0.9]).tolist(),
                    shift_q=np.quantile(a["output"][section] @ c["constant"], [0.1, 0.5, 0.9]).tolist(),
                    retention=float(np.exp(a["log_retention"][section][:, c["heads"]]).mean()),
                )
                trials.append(obs)
                print(name, key, round(obs["delta_margin"], 3), round(obs["kl"], 4), flush=True)
    write(root / "curves.json", dict(trials=trials, seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
