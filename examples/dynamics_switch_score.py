"""Path reliability at the matched zero, reversal latency, and empirical crossing brackets."""

import numpy as np
from dynamics_data import root
from resource_inventory import read, write

from aivudu.dynamics import Primitive, switching, verify


def summarize(rows, spec, boundary):
    success = zero = stable = reversed_paths = spurious = 0
    crossings = [[], []]
    trials = []
    for row in rows:
        valid = matched = True
        for i, path in enumerate(row["paths"]):
            desired = switching(spec, [r["input"] for r in path])
            actual = np.array([r["state"][0] >= boundary for r in path])
            end = np.array([r["state"][-1] >= boundary for r in path])
            valid &= bool((actual[:4] == desired[:4]).all() and (end[:4] == desired[:4]).all())
            matched &= bool(actual[3] == desired[3] and end[3] == desired[3])
            spurious += int(np.sum(actual[1:4] != actual[:3]))
            stable += int(np.all(actual[:4] == actual[0]))
            reversed_paths += int(actual[-1] == desired[-1] and end[-1] == desired[-1])
            idx = next((k for k in range(4, 6) if actual[k] != desired[0]), None)
            if idx and actual[3] == desired[0]:
                crossings[i].append([path[idx - 1]["input"], path[idx]["input"]])
            trials.append(
                dict(
                    desired=desired.astype(int).tolist(),
                    sample=actual.astype(int).tolist(),
                    terminal=end.astype(int).tolist(),
                )
            )
        success += int(valid)
        zero += int(matched)
    thresholds = [float(np.median(np.mean(c, axis=1))) if c else None for c in crossings]
    return dict(
        histories=len(rows),
        path=success / len(rows),
        both_paths=success,
        zero=zero,
        stable=stable,
        reversals=reversed_paths,
        flips=spurious,
        brackets=crossings,
        midpoints=thresholds,
        band=thresholds[1] - thresholds[0] if None not in thresholds else None,
        trials=trials,
    )


def main():
    m = read(root / "D-freeze.json")
    spec = Primitive(**m["spec"])
    a, b = [summarize(read(root / f"{name}-blind.json"), spec, m["boundary"]) for name in ("D", "one")]
    a["improved"] = int(a["flips"] < b["flips"])
    write(root / "D-report.json", dict(hysteresis=verify(spec, a), comparison=b))
    for v in [a, b]:
        print({k: n for k, n in v.items() if k not in ("brackets", "trials")})


if __name__ == "__main__":
    main()
