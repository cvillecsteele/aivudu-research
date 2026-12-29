"""Compare passive register directions by propagating an impulse on actual frozen GDN drives."""

import json
from dataclasses import asdict

import numpy as np
from compose_collect import root

from aivudu.latch import Register


def compare(reg):
    data = np.load(root / f"native{reg.layer}.npz")
    k = data["k_conv_predelta"].reshape(-1, 16, 128)[:, reg.head % 16]
    a = np.exp(data["gate"].reshape(-1, 32)[:, reg.head].astype(float))
    b = data["beta_sigmoid"].reshape(-1, 32)[:, reg.head]
    unit = np.eye(128)[reg.key]
    impulse = unit.copy()
    overwritten = unit.copy()
    for i, (key, alpha, beta) in enumerate(zip(k, a, b, strict=True)):
        impulse = alpha * (impulse - beta * key * (key @ impulse))
        # One ideal directed W overwrite in place of one native update.
        if i == 32 and reg.layer == 38 and reg.head == 29:
            key = np.eye(128)[73]
            beta = 1.0
        overwritten = alpha * (overwritten - beta * key * (key @ overwritten))
    return dict(
        register=asdict(reg),
        tokens=len(k),
        decay=float(a.prod()),
        native=float(unit @ impulse),
        directed=float(unit @ overwritten),
        native_occupancy=float(np.std(reg.trajectory(data)["state"])),
    )


if __name__ == "__main__":
    locations = [
        Register(38, 29, 65, 73),
        Register(38, 29, 65, 33),
        Register(38, 0, 58, 92),
        Register(37, 8, 94, 87),
        Register(36, 14, 1, 106),
    ]
    results = [compare(r) for r in locations]
    (root / "geometry.json").write_text(json.dumps(results, indent=2) + "\n")
    for row in results:
        print(row)
