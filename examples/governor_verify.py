"""Intervention checks on identical token histories, separately from deployment."""

import time
from dataclasses import replace

import numpy as np
from governor_build import diff, make, readouts, slots
from governor_capture import configure, observe
from governor_dev import model, open_probe, root
from resource_inventory import rows, write

from aivudu.dynamics_qwen import transplant


def transplant_curve(q, regs, ids, key, close, levels):
    r = regs[0]
    q.step(ids[:-1], start=True)
    q.save()
    bank = q.dump()["new_state"]
    downstream = q.dump(second=True)["new_state"]
    native = r.read(bank)
    # Unrelated value in the same head, same key and perturbation magnitude.
    control = replace(r, value=(r.value + 1) % 128)
    out = []
    for which, coord in [("state", r), ("control", control)]:
        for i, amp in enumerate(levels):
            q.restore()
            value = amp if which == "state" else control.read(bank) + (amp - native)
            # Round once to the physical register precision before crossing the text bridge.
            before = transplant(q, coord, float(np.float32(value)), bank)
            a, block, z = observe(q, regs, ids[-1:], False)
            if not np.array_equal(before, block["state_predelta"]) or not np.array_equal(
                downstream, q.dump(second=True)["state_predelta"]
            ):
                raise ValueError("other recurrent state changed")
            item = readouts(a, z, close)
            if i == 0:
                p, ref = z, item
            out.append(dict(id=key, which=which, original=native, level=amp, **item, **diff(p, z, ref, item)))
    return out


def verify(levels, arms):
    start = time.monotonic()
    regs = [s.resource for s in slots()]
    ds = {d["id"]: d for d in rows(root / "dev.jsonl")}
    probes = [
        ("multiply8", 5),
        ("sum9", 48),
        ("seq9", 240),
        ("power8", 240),
        ("digits9", 144),
        ("coins9", 144),
    ]
    trials, causal = [], []
    refs = {}
    with open_probe(model) as q:
        for arm in arms:
            configure(q, regs, None if arm == "A" else root / f"{arm}.gguf")
            for key, n in probes:
                d = ds[key]
                n = min(n, d["thinking"])
                ids = d["ids"] + d["out"][:n]
                a, _, z = observe(q, regs, ids, True)
                item = readouts(a, z, d["close"])
                if arm == "A":
                    refs[key] = z, item
                p, ref = refs[key]
                trials.append(
                    dict(
                        arm=arm,
                        id=key,
                        n=n,
                        **item,
                        **diff(p, z, ref, item),
                        state_mean=float(a["state"][len(d["ids"]) :].mean()),
                    )
                )
                if arm == "D":
                    causal.extend(transplant_curve(q, regs, ids, key, d["close"], levels))
                print(arm, key, round(item["z"], 5), round(item["pick"], 4), flush=True)
    write(root / "verification.json", dict(seconds=time.monotonic() - start, ablations=trials, causal=causal))


def interference():
    """Replay one base history per preservation category and replicate, including visible tokens."""
    regs = [s.resource for s in slots()]
    ds = [d for d in rows(root / "eval/A.jsonl") if isinstance(d["category"], str)]
    events = []
    controller = make()
    refs = {}
    r = regs[0]
    start = time.monotonic()
    with open_probe(model) as q:
        for arm in ("A", "C", "actuator", "D"):
            configure(q, regs, None if arm == "A" else root / f"{arm}.gguf")
            for d in ds:
                k = d["id"]
                # Include some visible answer text when available, never EOG.
                n = min(len(d["out"]) - 1, d["thinking"] + 24, 192)
                ids = d["ids"] + d["out"][:n]
                a, _, z = observe(q, regs, ids, True)
                item = readouts(a, z, d["close"])
                if arm == "A":
                    refs[k] = z, item, a["residual_out"]
                p, ref, residual = refs[k]
                sl = slice(len(d["ids"]) - 1, None)
                events.append(
                    dict(
                        arm=arm,
                        id=k,
                        n=n,
                        **item,
                        **diff(p, z, ref, item),
                        state=a["state"][sl].tolist(),
                        evidence=controller.signal(a["x"][sl]).tolist(),
                        beta=a["beta"][sl].tolist(),
                        pick_trace=a["output"][sl, r.channel].tolist(),
                        delta_residual=float(
                            np.mean(np.linalg.norm((a["residual_out"] - residual)[sl], axis=1))
                        ),
                    )
                )
    write(root / "interference.json", dict(seconds=time.monotonic() - start, trials=events))


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "verify":
        verify(
            [0.0, 0.004, 0.01, 0.02, 0.04],
            ["A", "D", "C", "accumulator", "decay", "blind", "coupling", "actuator"],
        )
    elif sys.argv[1] == "interference":
        interference()
    else:
        raise SystemExit("verify | interference")
