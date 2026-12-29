"""Supplemental reuse of the P to W experiment on the new combined adapter."""

import time

from compose_build import P, config
from compose_dev import coords, extract, split, steps
from compose_verify import check_patch
from qwen4_probe import open_probe
from resource_inventory import ROOT, read, write
from resource_synthesis import choose, model, render

from aivudu.resources import digest


def run():
    start = time.monotonic()
    graph, allocation = choose("warm")
    adapter = allocation.requirements["adapter"]
    original = graph.installations[adapter]
    source = original["registers"]["P"]
    dest = original["writers"]["W"]
    (previous,) = [e for e in graph.paths(source, dest, adapter=adapter) if e.kind == "causal"]
    new = ROOT / "warm/alarm.gguf"
    if digest(new) != read(ROOT / "warm/frozen.json")["adapter"]:
        raise ValueError("adapter changed")
    pairs = []
    with open_probe(model) as q:
        config(q, new)
        opening = q.encode(previous.metrics["condition"] + "\n")
        for alarm in "AD":
            initial = []
            for j, seq in enumerate(("RC", "GC")):
                q.step(split(q, render(alarm + seq)), start=True)
                initial.append(extract(q))
                q.save(j)
            for j in range(2):
                q.restore(j)
                q.step(opening)
                direct = extract(q)
                check_patch(initial[j], direct, {})
                q.restore(j)
                value = coords(initial[1 - j])[0]
                q.patch(P.head, P.value, P.key, value)
                q.step(opening)
                changed = extract(q)
                check_patch(initial[j], changed, {0: value})
                pairs.append(
                    dict(
                        id=alarm + ("RC", "GC")[j],
                        pre=coords(initial[j]),
                        patched=coords(changed, "state_predelta"),
                        post=coords(direct),
                        counterfactual=coords(changed),
                        patch_checked=True,
                        direct_event=steps(opening, direct),
                        swapped_event=steps(opening, changed),
                    )
                )
    write(
        ROOT / "transfer.json",
        dict(
            adapter=digest(new),
            previous=adapter,
            condition=previous.metrics["condition"],
            pairs=pairs,
            seconds=time.monotonic() - start,
            passes=12,
        ),
    )


if __name__ == "__main__":
    run()
