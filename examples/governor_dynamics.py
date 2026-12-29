"""Fit a two-parameter scalar model. Test free rollouts on other development histories."""

import time

import numpy as np
from governor_build import readouts, slots
from governor_capture import configure, observe
from governor_dev import model, open_probe, root
from governor_discover import features, histories
from resource_inventory import write

from aivudu.dynamics import Integrator
from aivudu.governor import pair_auc


def quantiles(x):
    return np.quantile(x, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist()


def reduced(traces):
    rows = []
    for t in traces:
        if t["fit"]:
            x, b = t["state"], t["predicted_beta"]
            rows.append(np.column_stack((np.r_[0, x[:-1]] * (1 - b), b, x)))
    design = np.vstack(rows)
    rho, gain = np.linalg.lstsq(design[:, :2], design[:, 2], rcond=None)[0]
    return Integrator(float(rho), float(gain), 1.0)


def evaluate(traces):
    law = reduced(traces)
    checks = []
    for t in traces:
        t["prediction"] = law.simulate(t["predicted_beta"])
        t["error"] = t["state"] - t["prediction"]
        t["innovation"] = law.residual(t["state"], t["predicted_beta"])
        if not t["fit"]:
            for c in t["checks"]:
                i = t["offset"] + c["position"] - 1
                checks.append(
                    dict(
                        id=t["id"],
                        position=c["position"],
                        correct=c["correct"],
                        state=float(t["state"][i]),
                        pick=float(t["pick"][i]),
                    )
                )

    def pool(k, fit=False):
        return np.concatenate([t[k][t["offset"] :] for t in traces if t["fit"] == fit])

    thresholds = {k: float(np.quantile(pool(k, True), 0.9)) for k in ["state", "pick"]}
    result = {}
    for k, th in thresholds.items():
        good = [c[k] for c in checks if c["correct"]]
        bad = [c[k] for c in checks if not c["correct"]]
        pairs = [
            g[k] > b[k]
            for g in checks
            for b in checks
            if g["correct"]
            and not b["correct"]
            and abs(g["position"] - b["position"]) <= 24
            and g["id"] != b["id"]
        ]
        result[k] = dict(
            threshold=th,
            active=float(np.mean(pool(k) > th)),
            true_rate=float(np.mean(np.asarray(good) > th)),
            false_rate=float(np.mean(np.asarray(bad) > th)),
            auc=pair_auc(good, bad),
            matched=float(np.mean(pairs)),
        )
    return dict(
        retention=law.retention,
        gain=law.gain,
        half_life=law.half_life,
        rmse=float(np.sqrt(np.mean(pool("error") ** 2))),
        sd=float(np.std(pool("state"))),
        correlation=float(np.corrcoef(pool("state"), pool("prediction"))[0, 1]),
        quantiles={
            k: quantiles(pool(k))
            for k in ["state", "pick", "beta", "retention", "residual", "innovation", "error"]
        },
        activation=result,
        checks=checks,
    )


def run(g, arm="D"):
    regs = [a.resource for a in slots()]
    start = time.monotonic()
    traces = []
    with open_probe(model) as q:
        configure(q, regs, root / f"{arm}.gguf")
        for d in histories():
            if d["which"] != "dev" or (d["fit"] and not d["id"].endswith("0")):
                continue
            ids = d["ids"] + d["out"][: d["thinking"]]
            a, _, z = observe(q, regs, ids, True)
            b = features(d)
            trace = dict(
                id=d["id"],
                fit=d["fit"],
                offset=len(d["ids"]),
                checks=d["checks"],
                predicted_beta=g.drive(b["x"]),
                signal=g.signal(b["x"]),
                pick=a["output"][:, regs[0].channel],
                native_state=b["state"],
                terminal=readouts(a, z, d["close"]),
                **{k: a[k] for k in ["state", "retention", "write", "residual", "beta"]},
            )
            traces.append(trace)
            print(d["id"], len(ids), round(trace["pick"].mean(), 4), flush=True)
    report = evaluate(traces)
    write(root / "dynamics.json", dict(seconds=time.monotonic() - start, **report))
    write(
        root / "trajectories.json",
        [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in t.items()} for t in traces],
    )


if __name__ == "__main__":
    from governor_select import build

    run(build())
