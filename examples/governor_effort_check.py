"""Secondary paired effort check. Seal independently before inspecting primary scores."""

import sys
import time
from pathlib import Path

import numpy as np
from governor_benchmark import ARMS, collect, frozen
from governor_build import slots
from governor_capture import configure, observe
from governor_dev import model, open_probe, record, root, sample, template
from governor_metrics import paired, score, summarize
from governor_results import dump
from resource_inventory import read, rows, write

from aivudu.resources import digest

folder = root / "effort"
plan = folder / "plan.json"


def settings():
    spec = frozen()
    strata = [[d["id"] for d in spec["tasks"][: spec["n"]] if d["category"] == i][:12] for i in range(1, 6)]
    keys = [k for group in zip(*strata, strict=True) for k in group]
    return dict(
        primary=read(root / "seal.json"),
        keys=keys,
        code=digest(Path(__file__)),
        template=template("{user}", "high"),
        budget=spec["budget"],
        block=20,
        analysis="Same 60 items at both efforts. Secondary only. First 20 for D trajectory replay.",
        stop="Complete blocks through the primary deadline. No candidate changes or pooled inference.",
    )


def load(arm, where=folder):
    p = where / f"{arm}.jsonl"
    return {d["id"]: d for d in rows(p)} if p.exists() else {}


def checked():
    info = read(plan)
    if any(info[k] != v for k, v in settings().items()):
        raise ValueError("effort check changed")
    return info["keys"]


def run():
    keys = checked()
    spec = frozen()
    cases = {t["id"]: t for t in spec["tasks"]}
    with open_probe(model) as q:
        for j in range(0, len(keys), 20):
            batch = [cases[k] for k in keys[j : j + 20]]
            turn = j // 20
            for arm in ARMS[turn:] + ARMS[:turn]:
                done = load(arm)
                q.context("generate", root / f"{arm}.gguf" if arm in "CD" else None)
                for t in batch:
                    if t["id"] in done:
                        continue
                    if time.time() > spec["deadline"]:
                        return
                    prompt = t["prompt"] + (spec["prompt"] if arm == "B" else "")
                    row = dict(t, **sample(q, prompt, spec["budget"], "high"))
                    record(folder / f"{arm}.jsonl", row)
            if not collect(q, "F", batch, spec, load, folder):
                return


def replay():
    keys = checked()
    start = time.monotonic()
    d = read(root / "dynamics.json")["activation"]
    regs = [s.resource for s in slots()]
    traces = []
    with open_probe(model) as q:
        configure(q, regs, root / "D.gguf")
        for effort, where in [("low", root / "eval"), ("high", folder)]:
            trials = load("D", where)
            for key in keys[:20]:
                if key not in trials:
                    continue
                if time.time() > frozen()["deadline"]:
                    break
                t = trials[key]
                offset = len(t["ids"])
                a, _, _ = observe(q, regs, t["ids"] + t["out"][: t["thinking"]], True)
                for k, x in [("state", a["state"]), ("pick", a["output"][:, regs[0].channel])]:
                    x = x[offset:]
                    active = np.flatnonzero(x > d[k]["threshold"])
                    traces.append(
                        dict(
                            effort=effort,
                            id=key,
                            metric=k,
                            n=len(x),
                            active=len(active),
                            first=int(active[0]) if len(active) else None,
                            trace=x.tolist(),
                        )
                    )
    write(folder / "usage.json", dict(seconds=time.monotonic() - start, trials=traces))


def publish(output):
    keys = checked()
    high = {arm: load(arm) for arm in ARMS + "F"}
    n = 20 * (sum(all(k in v for v in high.values()) for k in keys) // 20)
    if not n:
        raise ValueError("no complete effort block")
    data = {}
    for arm, v in high.items():
        data["high" + arm] = [score(v[k]) for k in keys[:n]]
        base = load(arm, root / "eval")
        data["low" + arm] = [score(base[k]) for k in keys[:n]]
    result = dict(
        plan=read(plan),
        n=n,
        overall={k: summarize(v) for k, v in data.items()},
        contrasts={
            a + "_to_" + b: paired(data[a], data[b])
            for a, b in [("high" + k, "highD") for k in "ABCF"] + [("low" + k, "high" + k) for k in ARMS]
        },
        usage=read(folder / "usage.json"),
    )
    write(output / "effort.json", result)
    dump(
        output / "effort.jsonl",
        (dict(arm=k, **r) for k, v in data.items() for r in v if k.startswith("high")),
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        folder.mkdir(exist_ok=True)
        write(plan, dict(created=time.time(), **settings()))
    elif sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "replay":
        replay()
    elif sys.argv[1] == "publish":
        publish(Path(sys.argv[2]))
    else:
        raise SystemExit("seal | run | replay | publish OUTPUT")
