"""Independent follow-up after noisy short tails. Compare a matched alpha-row ablation."""

import numpy as np
from dynamics_data import model, render, root
from dynamics_run import capture, save, setup, tank
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.resources import digest

TAILS = [
    "The water was shallow enough to cross on foot. A fallen tree lay on the opposite bank.",
    "An ordinary day in the office begins with mail and a short meeting about the schedule.",
    "Birds circled the harbor while the sailors loaded the last crates into the ship.",
    "The children watched the rain from a window and drew pictures with colored pencils.",
    "As the kettle boiled, she opened a book and turned to the chapter about spring.",
]


def main():
    x = tank(0)
    arms = [root / "A0.gguf", save("unchanged-alpha", x.factors(native_decay=True))]
    cases = [
        dict(
            prefix=f"Field note {i + 1}.\n",
            seq=["+", "--", "-", "++"][i % 4],
            tail=(TAILS[i % 5] + "\n") * (3 + i // 10),
        )
        for i in range(20)
    ]
    write(
        root / "decay-freeze.json",
        dict(
            cases=cases,
            hashes={p.stem: digest(p) for p in arms},
            rule="descriptive independent replication, same 128 token request and 25% tolerance, "
            "invalid tails retained",
        ),
    )
    with open_probe(model) as q:
        for p in arms:
            setup(q, p, [0])
            rows = []
            for i, c in enumerate(cases):
                r = capture(q, c["prefix"] + render(c["seq"]) + c["tail"], [0])
                start = max(r["e"].rfind("+"), r["e"].rfind("-"))
                t = r["0"]
                s = np.array(t["state"])[start:]
                ratio = s[-1] / s[0] if abs(s[0]) > 0.01 else -1
                h = float((len(s) - 1) * np.log(0.5) / np.log(ratio)) if 0 < ratio < 1 else None
                r.update(
                    half=h,
                    anchor=start,
                    gate_half=float(np.log(0.5) / np.log(t["decay"][start + 1 :]).mean()),
                    nrmse=float(np.sqrt(np.mean((s - s[0] * 2 ** (-np.arange(len(s)) / 128)) ** 2)) / 1.3),
                )
                rows.append(r)
                print(p.stem, i, h, r["gate_half"], flush=True)
            write(root / f"{p.stem}-decay.json", rows)


if __name__ == "__main__":
    main()
