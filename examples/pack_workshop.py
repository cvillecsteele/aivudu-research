"""Rebuild the small Python demo from the clean composition experiment."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
from compose_interlock import DIRECTION, plans, root

from aivudu.composition import EventProjection, conditional_write
from aivudu.demos import WORKSHOP_SHA256, _load_workshop


def pack():
    permit, workshop = plans(True)
    with np.load(root / "guard-inputs.npz") as data:
        opening = EventProjection.fit(data["x"], data["e"] == "O")
        fields = dict(
            basis=opening.readers,
            opened=opening.event,
            penalty=opening.penalty,
            active=data["on"],
            relay=DIRECTION,
        )
    with np.load(root / "joint-port.npz") as data:
        writers = data["b"]
        tokens = np.flatnonzero(writers.any(axis=1))
        fields.update(readout=data["a"], writers=writers[tokens], tokens=tokens)
    for name, latch in [("permit", permit), ("workshop", workshop)]:
        r = latch.register
        fields[name + "_address"] = [r.layer, r.head, r.value, r.key]
        fields[name + "_taps"] = latch.kernel.reshape(-1, 4)[
            [r.address, r.address + 2048, r.channel + 4096], 3
        ]
        fields[name + "_gains"] = [
            latch.key_bias,
            latch.key_gain,
            latch.beta_gain,
            latch.value_gain,
            latch.query_gain,
            latch.gate_gain,
        ]
        fields[name + "_readers"] = latch.readers.copy()
    # The caller must synthesize the missing SET row. Never pack the solved interlock.
    fields["workshop_readers"][1] = 0
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **fields)
    buffer.seek(0)
    demo = _load_workshop(buffer)
    guarded = conditional_write(demo.permit, demo.workshop, demo.downstream, demo.opened, demo.permit_active)
    adapter = demo.compile(guarded)
    if hashlib.sha256(adapter).hexdigest() != WORKSHOP_SHA256:
        raise ValueError("calibration did not reproduce the clean interlock")
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .npz file")
    args = parser.parse_args()
    payload = pack()
    with args.output.open("xb") as f:
        f.write(payload)
