"""Short matched calibration sequences with different intervening text."""

import numpy as np
from compose_dev import split
from dynamics_data import allocate, locate, render, root
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write


def main():
    _, a, b = allocate()
    x = [[], []]
    e = []
    prompts = []
    with open_probe(model) as q:
        q.context("observe")
        q.layer(a.resource.layer)
        q.layer(b.resource.layer, second=True)
        for i, prefix in enumerate(
            [
                "Morning.",
                "May 1.",
                "Garden notes.",
                "A walk in the park.",
                "Rain overnight.",
                "A note from home.",
                "",
                "It is time.",
            ]
        ):
            for s in ["--?++?DDUU", "++?--?UUDD"]:
                text = prefix + "\n" + render(s if i % 2 else s[-4:] + s[:-4])
                if i % 3 == 1:
                    text = text.replace("\nThe meter", "\nAll is quiet.\nThe meter")
                ids = split(q, text)
                q.step(ids, start=True)
                for j in (0, 1):
                    x[j].append(q.dump(second=bool(j))["hc_mixed"].reshape(-1, 2048))
                e.extend(locate(q, ids))
                prompts.append(text)
                print(i, s, flush=True)
    np.savez(root / "context.npz", x0=np.vstack(x[0]), x1=np.vstack(x[1]), e=e, read=np.zeros(len(e), bool))
    write(root / "context.json", prompts)


if __name__ == "__main__":
    main()
