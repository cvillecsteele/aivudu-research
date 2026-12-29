"""Gather development evidence. Force a diagnostic answer only on a disposable branch."""

import time
from dataclasses import asdict

import numpy as np
from dynamics_data import inventory, native_gates
from governor_dev import EOS, model, open_probe, root
from governor_metrics import score
from resource_inventory import read, rows, target, write

from aivudu.dynamics_qwen import allocate_pair
from aivudu.resources import RegisterRequirements, ResourceMap


def allocation():
    graph = ResourceMap.load(inventory / "inventory", target=target(root))
    req = read(inventory / "request.json")
    return allocate_pair(graph, RegisterRequirements(**req["requirements"]), req["existing"])


def diagnostic(q, d, n, limit):
    """Close at a supplied prefix already in context, then greedily generate the answer."""
    if n > d["thinking"] or limit < 1:
        raise ValueError("invalid termination budget")
    close = d["close"]
    out = d["out"][:n] + [close]
    raw = bytearray()
    for _ in range(limit - 1):
        _, z = q.step([out[-1]])
        token = int(z.argmax())
        out.append(token)
        q.send("piece", token)
        size, stop = map(int, q.source.readline().split())
        raw += q.source.read(size)
        if stop:
            break
    return dict(
        d,
        out=out,
        raw="</think>" + raw.decode(errors="replace"),
        thinking=n,
        total=len(out),
        completed=out[-1] == EOS,
        forced=True,
    )


def inspect_block(q, r, second=False):
    a = q.dump(second=second)
    trace = r.trajectory(a)
    err = abs(r.read(a["new_state"]) - trace["state"][-1])
    if err > 0.001 or not np.isfinite(err):
        raise ValueError("GDN state replay mismatch")
    x = a["hc_mixed"].reshape(-1, 2048)
    if len(x) != len(trace["state"]):
        raise ValueError("unaligned block")
    return dict(
        **trace,
        x=x,
        alpha=a["gate"].reshape(-1, 32),
        output=a["final_output"].reshape(-1, 4096),
        residual_out=a["linear_attn_out"].reshape(-1, 2048),
        beta=a["beta_sigmoid"].reshape(-1, 32)[:, r.head],
    ), a


def observe(q, regs, ids, start):
    _, z = q.step(ids, start=start)
    a, block = inspect_block(q, regs[0])
    b, _ = inspect_block(q, regs[1], True)
    a.update(downstream=b["x"], log_retention=b["alpha"], downstream_state=b["state"])
    if len(a["x"]) != len(ids):
        raise ValueError("partial capture")
    return a, block, z


def cuts(d):
    # Fixed cadence independent of correctness, plus one near the end for coverage.
    n = d["thinking"]
    positions = list(range(48, n - 39, 96))
    if n >= 80 and (not positions or n - 40 - positions[-1] >= 40):
        positions.append(n - 40)
    return positions


def capture(q, d, regs):
    start = time.monotonic()
    pieces = []
    checks = []
    ids = d["ids"] + d["out"][: d["thinking"]]
    pos = 0
    for n in cuts(d) + [d["thinking"]]:
        end = len(d["ids"]) + n
        a, block, z = observe(q, regs, ids[pos:end], pos == 0)
        pieces.append(a)
        pos = end
        if not (root / "native.npz").exists():
            np.savez(root / "native.npz", **native_gates(regs[0].layer), kernel=block["kernel"])
        if n != d["thinking"]:
            q.save()
            ans = score(diagnostic(q, d, n, 48))
            q.restore()
            checks.append(
                dict(
                    position=n,
                    correct=ans["correct"],
                    actual=ans["actual"],
                    completed=ans["completed"],
                    extra=ans["total"] - n,
                    margin=float(z[d["close"]] - z.max()),
                )
            )
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}, dict(
        id=d["id"], checks=checks, seconds=time.monotonic() - start
    )


def configure(q, regs, adapter=None):
    q.context("observe", adapter)
    q.layer(regs[0].layer)
    q.layer(regs[1].layer, second=True)


def collect(which):
    slots = allocation()
    if not (root / "allocation.json").exists():
        write(root / "allocation.json", [asdict(s) for s in slots])
    regs = [s.resource for s in slots]
    folder = root / which
    folder.mkdir(exist_ok=True)
    with open_probe(model) as q:
        configure(q, regs)
        for d in rows(root / f"{which}.jsonl"):
            name = folder / d["id"]
            if name.with_suffix(".json").exists():
                continue
            a, j = capture(q, d, regs)
            np.savez(name, **a)
            write(name.with_suffix(".json"), j)
            print(
                which,
                d["id"],
                d["thinking"],
                [int(c["correct"]) for c in j["checks"]],
                round(j["seconds"], 2),
                flush=True,
            )


if __name__ == "__main__":
    import sys

    for which in sys.argv[1:]:
        collect(which)
