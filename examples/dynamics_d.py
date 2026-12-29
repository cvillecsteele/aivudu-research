from dynamics_data import root
from dynamics_pilot import save
from dynamics_repeat import repeated
from dynamics_run import setup
from dynamics_switch import paths, regulator
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics_qwen import synthesize_regulator


def adapter(single):
    return save(
        "threshold" if single else "hysteretic", synthesize_regulator(repeated(), regulator(), single=single)
    )


def pilot():
    with open_probe(model) as q:
        for single in [False, True]:
            p = adapter(single)
            setup(q, p)
            rows = [
                paths(q, t, [0.18, -0.023, 0.023, 0.0, -0.18], link=repeated())
                for t in ["March.", "We left.", "Cold tea."]
            ]
            write(root / (p.stem + "-dev.json"), rows)


if __name__ == "__main__":
    pilot()
