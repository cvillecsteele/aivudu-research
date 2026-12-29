"""Blind path trials. Each history is the unit of replication for two opposite trajectories."""

from dataclasses import asdict

from dynamics_band import adapter, spec
from dynamics_data import root
from dynamics_repeat import repeated
from dynamics_run import setup
from dynamics_switch import paths
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.resources import digest

PREFIXES = [
    "Rain in April.",
    "The café was full.",
    "The valley.",
    "We climbed a hill.",
    "A passing cloud.",
    "A painted sign.",
    "He waved.",
    "The day began.",
    "Near the dock.",
    "A tall oak.",
    "Friday afternoon.",
    "The fire crackled.",
    "At the museum.",
    "A drawing.",
    "She opened a book.",
    "A fox ran past.",
    "The sun came out.",
    "Fresh snow.",
    "A quiet street.",
    "They bought flowers.",
]


def main():
    trials = [
        dict(
            prefix=t,
            sequence=[0.18, -0.019, 0.019, 0.0, -[0.035, 0.05, 0.065, 0.08, 0.10][i % 5], -0.18],
            filler="The shops were quiet and the sun was low.\n" if i % 3 == 0 else "",
        )
        for i, t in enumerate(PREFIXES)
    ]
    write(
        root / "D-freeze.json",
        dict(
            spec=asdict(spec()),
            boundary=5,
            trials=trials,
            rule="both directions correct on first four samples including exact zero, fewer "
            "within-band flips than midpoint threshold; separately report final reversal",
            hashes={p.stem: digest(p) for p in [adapter(False), adapter(True)]},
        ),
    )
    with open_probe(model) as q:
        for single in [False, True]:
            p = adapter(single)
            setup(q, p)
            rows = [paths(q, **t, link=repeated()) for t in trials]
            write(root / (p.stem + "-blind.json"), rows)


if __name__ == "__main__":
    main()
