"""Discover a prefix-sufficiency signal and compare to cheap external indicators."""

import time

import numpy as np
from governor_capture import allocation
from governor_dev import root
from governor_metrics import score, summarize
from resource_inventory import read, rows, write

from aivudu.governor import Signal, discover_signal, pair_auc, reference, repeated_windows


def histories():
    for which, n in [("high", 30), ("dev", 100)]:
        cases = rows(root / f"{which}.jsonl")
        if len(cases) != n:
            raise ValueError("development set incomplete")
        for d in cases:
            key = d["id"]
            info = read(root / which / f"{key}.json")
            yield dict(
                d,
                **{
                    "checks": info["checks"],
                    "replay_seconds": info["seconds"],
                    "which": which,
                    "fit": int(key[-1]) < 6,
                },
            )


def features(d):
    with np.load(root / d["which"] / (d["id"] + ".npz")) as data:
        return {k: data[k] for k in data.files}


def describe(ds):
    scored = list(map(score, ds))
    probes = [c for d in ds for c in d["checks"]]
    return dict(
        **summarize(scored),
        cuts=len(probes),
        ready=sum(c["correct"] for c in probes),
        early=sum(any(c["correct"] for c in d["checks"]) for d in ds),
        reconfirmed=sum(sum(c["correct"] for c in d["checks"]) >= 2 for d in ds),
        improved=sum(
            bool(d["checks"]) and not d["checks"][-1]["correct"] and s["correct"]
            for d, s in zip(ds, scored, strict=True)
        ),
        capture_seconds=sum(d["replay_seconds"] for d in ds),
    )


def train(ds):
    xs, outs, down, decays = [], [], [], []
    early, ends, truth = [], [], []
    for d in ds:
        if not d["fit"]:
            continue
        a = features(d)
        xs.append(a["x"])
        outs.append(a["output"])
        down.append(a["downstream"])
        decays.append(a["log_retention"])
        for c in d["checks"]:
            t = len(d["ids"]) + c["position"]
            early.append(a["x"][t - 16 : t].mean(0))
            truth.append(c["correct"])
        if d["thinking"] >= 24 and score(d)["correct"]:
            ends.append({k: a[k][-1] - a[k][-24:-8].mean(0) for k in ["x", "downstream", "residual_out"]})
    ref = reference(np.vstack(xs)[::3], penalty=1.0)
    # Standardize on the unpooled calibration distribution for deployment.
    signal = discover_signal(early, truth, penalty=100.0)
    full = np.vstack(xs)
    a = signal.direction
    a = a - ref * np.mean(full @ a) / np.mean(full @ ref)
    a /= np.std(full @ a)
    rates = np.vstack(decays).mean(0)
    heads = np.argsort(-rates)[:4]
    return dict(
        ref=ref,
        reader=a,
        constant=reference(np.vstack(outs)[::4], penalty=0.01),
        downref=reference(np.vstack(down)[::3], penalty=1.0),
        rates=rates,
        heads=heads,
        **{k: np.mean([item[k] for item in ends], 0) for k in ends[0]},
    )


def checkpoints(ds, cal):
    signal = Signal(cal["ref"], cal["reader"])
    for d in ds:
        a = features(d)
        u = signal(a["x"])
        offset = len(d["ids"])
        rep = repeated_windows(d["out"][: d["thinking"]])
        for c in d["checks"]:
            pos = c["position"]
            t = offset + pos
            x = a["x"][t - 16 : t]
            yield dict(
                id=d["id"],
                fit=d["fit"],
                which=d["which"],
                category=d["category"],
                **c,
                remaining=d["thinking"] - pos,
                verified=score(d)["correct"],
                signal=float(u[t - 16 : t].mean()),
                instant=float(u[t - 1]),
                previous=float(u[t - 32 : t - 16].mean()),
                repeat=float((rep[:pos] > 0).mean()),
                persistence=float(a["log_retention"][t - 16 : t, cal["heads"]].mean()),
                activity=float(abs(np.diff(a["state"][t - 16 : t])).mean()),
                native_end=float(x[-1] @ cal["x"]),
            )


def compare(checks):
    good = [r for r in checks if r["correct"]]
    bad = [r for r in checks if not r["correct"]]
    pairs = [
        (g, b) for g in good for b in bad if abs(g["position"] - b["position"]) <= 24 and g["id"] != b["id"]
    ]

    def matched(k):
        return float(np.mean([0.5 + 0.5 * np.sign(g[k] - b[k]) for g, b in pairs])) if pairs else None

    return dict(
        positive=len(good),
        negative=len(bad),
        matched_pairs=len(pairs),
        **{
            k: dict(auc=pair_auc([r[k] for r in good], [r[k] for r in bad]), within24=matched(k))
            for k in (
                "position",
                "repeat",
                "margin",
                "native_end",
                "persistence",
                "activity",
                "instant",
                "signal",
                "previous",
            )
        },
    )


def main():
    start = time.monotonic()
    ds = list(histories())
    cal = train(ds)
    np.savez(root / "readers.npz", **cal)
    checks = list(checkpoints(ds, cal))
    write(root / "checkpoints.json", checks)
    rates = cal["rates"]
    result = dict(
        native={k: describe([d for d in ds if d["which"] == k]) for k in ("dev", "high")},
        fit=compare([r for r in checks if r["fit"]]),
        unseen=compare([r for r in checks if not r["fit"]]),
        horizon_block=allocation()[1].resource.layer,
        heads=cal["heads"].tolist(),
        log_rates=rates.tolist(),
        seconds=time.monotonic() - start,
    )
    write(root / "discovery.json", result)
    print(result["native"], result["unseen"])


if __name__ == "__main__":
    main()
