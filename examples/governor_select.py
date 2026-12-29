"""Rebuild the selected adapters, controls and component ablations."""

from dataclasses import replace

from governor_benchmark import PROMPTS
from governor_build import export, make, static, unit
from governor_dev import root
from governor_metrics import score
from resource_inventory import rows, write

from aivudu.governor import Signal


def build():
    g = make()
    direction = 24 * unit("residual_out")
    export("C", static("residual_out", 6))
    export("D", g.factors(direction))
    for drop in ("coupling", "accumulator", "actuator"):
        export(drop, g.factors(direction, disable=drop))
    export("decay", make(half=1).factors(direction))
    blind = replace(g, signal=Signal(g.signal.reference, 0 * g.signal.direction), intercept=-5.0)
    export("blind", blind.factors(direction))
    return g


def main():
    def rank(key):
        scores = list(map(score, rows(root / "screen" / (key + ".jsonl"))))
        if len(scores) != 8:
            raise ValueError("incomplete screen")
        return -sum(r["correct"] for r in scores), sum(r["total"] for r in scores)

    choices = [
        "residual24",
        "brief24",
        "briefBlend",
        "downstream42dyn",
        "residual_out42dyn",
        "horizonDynamic",
    ]
    if min(choices, key=rank) != "residual24" or rank("prompt0") > rank("prompt1"):
        raise ValueError("development ranking changed, revisit selection before proceeding")
    build()
    for arm, key in [("C", "residual_out6"), ("D", "residual24")]:
        if (root / f"{arm}.gguf").read_bytes() != (root / f"{key}.gguf").read_bytes():
            raise ValueError("candidate changed")
    write(
        root / "selection.json",
        dict(
            prompt=PROMPTS[0],
            dynamic="residual24",
            static="residual_out6",
            selection="most correct, then least tokens within adaptive screen and within prompts",
            comparator="same residual direction, fixed reference, better of two screened gains (6 and 15)",
            deployment="rank 4, no output.weight, no invocation or runtime hooks",
            parameters=dict(
                gain=0.12,
                half=12,
                sensitivity=1.35,
                intercept=-6.0,
                query=24.0,
                exposure=2.0,
                direction_gain=24,
            ),
        ),
    )


if __name__ == "__main__":
    main()
