from dynamics_data import root
from dynamics_pilot import save
from dynamics_repeat import repeated
from dynamics_run import setup
from dynamics_switch import paths
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics import hysteresis
from aivudu.dynamics_qwen import synthesize_regulator


def spec():
    link = repeated()
    return hysteresis(
        link.source.accumulator.target,
        link.target.accumulator.target,
        activate_at=0.061,
        deactivate_at=-0.041,
    )


def factors(single=False, direction=None):
    return synthesize_regulator(repeated(), spec(), single=single, direct=True, direction=direction)


def adapter(single):
    return save("one" if single else "D", factors(single))


def pilot():
    with open_probe(model) as q:
        for single in [False, True]:
            p = adapter(single)
            setup(q, p)
            rows = [
                paths(q, t, [0.18, -0.019, 0.019, 0.0, -0.18], link=repeated())
                for t in ["March.", "We left.", "Cold tea."]
            ]
            write(root / (p.stem + "-dev.json"), rows)


if __name__ == "__main__":
    pilot()
