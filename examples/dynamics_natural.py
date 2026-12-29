"""Transfer from controlled source sweeps to fresh, unpatched ordinary histories."""

import numpy as np
from dynamics_data import model, render, root
from dynamics_run import capture, setup
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.resources import digest


def main():
    names = [
        "Tuesday evening.",
        "The town hall.",
        "A parcel arrived.",
        "A kettle whistled.",
        "A clear morning.",
        "Cards on a table.",
        "A black cat.",
        "The roof leaked.",
        "Visitors came early.",
        "Another train.",
        "On a ferry.",
        "The hotel.",
        "The door closed.",
        "An expedition.",
        "It was sunny.",
        "At the pier.",
        "Across the lawn.",
        "The tide went out.",
        "A new notebook.",
        "The sofa was green.",
    ]
    cases = [
        dict(prefix=t, seq=["+?", "-?", "+?-?", "-?+?", "+?--?", "-?++?"][i % 6]) for i, t in enumerate(names)
    ]
    variants = ["linked2", "D"]
    write(
        root / "natural-freeze.json",
        dict(
            cases=cases,
            hashes={v: digest(root / (v + ".gguf")) for v in variants},
            rule="descriptive extrapolation only. Compare pulses with 0.25 and "
            "stored bit with ideal event history",
        ),
    )
    with open_probe(model) as q:
        for v in variants:
            setup(q, root / (v + ".gguf"))
            rows = []
            for i, c in enumerate(cases):
                r = capture(q, c["prefix"] + "\n" + render(c["seq"]), [0, 1])
                ix = np.flatnonzero(np.array(list(r["e"])) == "?")
                x = np.array(r["0"]["state"])[ix]
                y = np.array(r["1"]["positive" if v == "D" else "state"])
                pulses = y[ix] - y[ix - 1]
                bit = int(c["seq"][0] == "+") ^ int(len(c["seq"]) == 5)
                r.update(
                    inputs=x.tolist(),
                    pulses=pulses.tolist(),
                    expected=bit,
                    ok=bool(y[-1] >= 5) == bool(bit)
                    if v == "D"
                    else bool((pulses[0] > 0.25) == (c["seq"][0] == "+")),
                )
                rows.append(r)
                print(v, i, r["ok"], x.round(2), pulses.round(2), round(y[-1], 2), flush=True)
            write(root / f"natural-{v}.json", rows)


if __name__ == "__main__":
    main()
