"""Freeze calibrated transfer tests before opening withheld prefixes."""

from dataclasses import asdict

import numpy as np
from dynamics_bc import adapter, measure, specs
from dynamics_data import root
from dynamics_gain import changes
from dynamics_small import SMALL
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics import response_curve
from aivudu.resources import digest

NAMES = [
    "Leaves fell.",
    "A carpenter worked.",
    "From the diary.",
    "Roses in bloom.",
    "The clouds cleared.",
    "The boat sank.",
    "A single ticket.",
    "Dust on a shelf.",
    "The carpet was brown.",
    "The phone rang.",
    "An afternoon off.",
    "It was nearly dawn.",
    "The field was muddy.",
    "The gate swung open.",
    "Close to shore.",
    "A jar of jam.",
    "The town square.",
    "A winter scene.",
    "Dogs barked.",
    "The river flooded.",
]


def main():
    tests = [
        ("pulse2", "source", 20),
        ("AB", "source", 20),
        ("linked2", "source", 20),
        ("ablated", "source", 4),
        ("constant", "source", 4),
        ("silent", "source", 4),
        ("linked2", "unrelated", 4),
        ("linked2", "reverse", 4),
        ("linked2", "idle", 4),
    ]
    write(
        root / "BC-freeze.json",
        dict(
            names=NAMES,
            grid=SMALL,
            tests=tests,
            requirements=[asdict(s) for s in specs()],
            rule="paired post minus pre on the same token, pulse2 for ratios, linked2 for slope, "
            "strict monotonicity",
            max_mean_control_span=0.06,
            hashes={name: digest(adapter(name)) for name, _, _ in tests},
        ),
    )
    reports = {}
    with open_probe(model) as q:
        for name, mode, n in tests:
            key = name + "-" + mode
            rows = measure(q, name, NAMES[:n], mode)
            write(root / (key + ".json"), rows)
            y = np.array([changes(r) for r in rows])
            reports[key] = dict(
                span=float(np.ptp(y, axis=1).mean()),
                maximum=float(np.ptp(y, axis=1).max()),
                curves={s.kind: response_curve(s, SMALL, y) for s in specs()},
            )
    write(root / "BC-report.json", reports)


if __name__ == "__main__":
    main()
