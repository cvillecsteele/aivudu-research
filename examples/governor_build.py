"""Compile alternatives for a single fixed Qwen4 allocation."""

from functools import cache

import numpy as np
from governor_capture import allocation
from governor_dev import root

from aivudu import dynamics as dyn
from aivudu.composition import export_composition
from aivudu.governor import Signal, horizon_shift, synthesize_governor


@cache
def calibration():
    with np.load(root / "readers.npz") as a:
        return dict(a)


@cache
def slots():
    return allocation()


def make(*, half=12.0, sensitivity=1.35, intercept=-6.0, gain=0.12, exposure=2.0, query=24.0):
    a = slots()[0]
    c = calibration()
    with np.load(root / "native.npz") as native:
        return synthesize_governor(
            a,
            dyn.accumulate("early answer", a.chosen, gain=gain),
            dyn.decay(a.chosen, half_life_tokens=half),
            Signal(c["ref"], c["reader"]),
            native,
            sensitivity=sensitivity,
            intercept=intercept,
            exposure=exposure,
            query=query,
        )


def unit(k):
    v = calibration()[k]
    return v / np.linalg.norm(v)


def static(k, strength):
    c = calibration()
    r, s = [a.resource for a in slots()]
    if k == "horizon":
        return horizon_shift(s.layer, c["heads"], c["downref"], strength)
    return {f"blk.{r.layer}.ssm_out.weight": (c["constant"][None, :], strength * unit(k)[:, None])}


def export(name, *factors):
    path = root / (name + ".gguf")
    data = export_composition(*factors)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"refusing to replace {path}")
    else:
        with path.open("xb") as f:
            f.write(data)
    return path


def kl(p, q):
    p = p.astype(float)
    q = q.astype(float)
    p -= np.logaddexp.reduce(p)
    q -= np.logaddexp.reduce(q)
    return float(np.exp(p) @ (p - q))


def readouts(a, z, close):
    c = calibration()
    r = slots()[0].resource
    return dict(
        z=float(a["state"][-1]),
        pick=float(a["output"][-1, r.channel]),
        closure=float(a["downstream"][-1] @ unit("downstream")),
        margin=float(z[close] - z.max()),
        raw_close=float(z[close]),
        persistence=float(np.exp(a["log_retention"][-1, c["heads"]]).mean()),
        top=int(z.argmax()),
    )


def diff(p, q, ref, item):
    return dict(
        kl=kl(p, q),
        changed=item["top"] != ref["top"],
        **{"delta_" + k: item[k] - ref[k] for k in item if k != "top"},
    )


def alternatives():
    for k in ["downstream", "residual_out"]:
        export(k + "42dyn", make().factors(direction=42 * unit(k)))
    export("residual24", make().factors(direction=24 * unit("residual_out")))
    export("brief24", make(half=6).factors(direction=24 * unit("residual_out")))
    export("briefBlend", make(half=6).factors(direction=20 * unit("residual_out") + 15 * unit("downstream")))


if __name__ == "__main__":
    alternatives()
