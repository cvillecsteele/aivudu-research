"""Evaluate blind, unpatched token trajectories and retain free-rollout residuals."""

import numpy as np
from dynamics_a import stimuli
from dynamics_data import root
from resource_inventory import read, write

from aivudu.dynamics import Integrator, Primitive, characterize_integrator, verify


def score(rows, j, m):
    acc = Primitive(**m["requirements"][j])
    leak = Primitive(**m["decay"][j])
    model = Integrator(**m["models"][j])
    traces = []
    half = []
    levels = {i: [] for i in range(-2, 3)}
    correct = 0
    for row in rows:
        u = stimuli(row, j)
        t = row[str(j)]
        x = np.array(t["state"])
        r = characterize_integrator(model, x, u, acc.parameters["operating_range"])
        # Published per-history files store counts. Only the aggregate uses a fraction.
        r["direction"] = r.pop("correct")
        level = row["levels"][j]
        last = max([i for i, c in enumerate(row["e"]) if c != "."], default=len(x) - 1)
        if level is not None:
            levels[level].append(float(x[last]))
            correct += int(round(x[last] / acc.parameters["gain"]) == level)
            if level != 0:
                ratio = x[-1] / x[last] if x[last] != 0 else -1
                h = (len(x) - 1 - last) * np.log(0.5) / np.log(ratio) if 0 < ratio < 1 else np.inf
                half.append(h)
                r.update(half=float(h) if np.isfinite(h) else None, tail_steps=len(x) - 1 - last)
        traces.append(r)
    events = sum(r["events"] for r in traces)
    gains = np.concatenate([r["contribution"] for r in traces])
    accuracy = correct / sum(map(len, levels.values()))
    medians = [float(np.median(v)) for v in levels.values()]
    metrics = dict(
        trials=len(rows),
        events=events,
        direction=sum(r["direction"] for r in traces) / events,
        nrmse=float(np.sqrt(np.mean([r["nrmse"] ** 2 for r in traces]))),
        max_history_nrmse=max(r["nrmse"] for r in traces),
        excursions=sum(r["outside"] > 0 for r in traces),
        level_accuracy=accuracy,
        medians=medians,
        levels=levels,
        ordered=int(np.all(np.diff(medians) > 0)),
        contribution_mean=float(gains.mean()),
        contribution_sd=float(gains.std()),
        event_rmse=float(np.sqrt(np.mean((gains - model.gain) ** 2))),
        idle_peak=max(r["peak_idle"] for r in traces),
        peak_unintended_port=max(abs(v) for row in rows for v in row[str(j)]["port"]),
        idle_rmse=float(np.sqrt(np.mean([r["idle_rmse"] ** 2 for r in traces]))),
    )
    acc.tolerances.update(min_level_accuracy=m["minimum_level_accuracy"], min_ordered=1)
    h = float(np.median(half))
    dt = dict(
        median_half=h if np.isfinite(h) else None,
        relative_error=abs(h / leak.parameters["half_life_tokens"] - 1) if np.isfinite(h) else None,
        n=len(half),
        invalid=int((~np.isfinite(half)).sum()),
        within=int(sum(abs(z / 128 - 1) <= 0.25 for z in half)),
        gate_half=float(np.log(0.5) / np.mean(np.log(np.concatenate([r[str(j)]["decay"] for r in rows])))),
        equilibrium_drift=max(map(abs, levels[0])),
    )
    return dict(accumulate=verify(acc, metrics), decay=verify(leak, dt)), traces


def main():
    m = read(root / "A-freeze.json")
    for name, indices in [("A0", [0]), ("A1", [1]), ("AB", [0, 1])]:
        path = root / f"{name}-blind.json"
        if not path.exists():
            continue
        rows = read(path)
        for j in indices:
            report, traces = score(rows, j, m)
            print(name, j, report)
            if not (root / f"{name}-{j}-report.json").exists():
                write(root / f"{name}-{j}-report.json", report)
                write(root / f"{name}-{j}-predictions.json", traces)


if __name__ == "__main__":
    main()
