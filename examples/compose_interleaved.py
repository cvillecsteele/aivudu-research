"""Separate stress test with unrelated ordinary text between successive events."""

import json
import sys
import time

import numpy as np
from compose_build import P, W, config, model, root
from compose_dev import coords, extract, split, steps
from compose_verify import bits, digest
from composition_cases import render
from composition_suite import transition
from qwen4_probe import open_probe


def plan():
    return dict(
        hashes={name: digest(root / (name + ".gguf")) for name in "EF"},
        streams=["ROGC", "GORO", "RCGO", "GROC"],
        insertions=[
            "It was windy along the shore.\n",
            "A fishing boat sailed past the pier.\n",
            "The lighthouse stood on a rocky point.\n",
            "A flock of gulls circled overhead.\n",
        ],
    )


def evaluate(q, s, name, i, seq):
    # Batch all four events with interleaved prose. Record separately at the
    # end of each sentence and immediately before the following event.
    text = "".join(render(c) + s["insertions"][(i + j) % 4] for j, c in enumerate(seq))
    ids = split(q, text)
    q.step(ids, start=True)
    d = extract(q)
    curve = np.column_stack([r.trajectory(v)["state"] for r, v in zip((P, W), d, strict=True)])
    if np.max(abs(coords(d) - curve[-1])) > 0.001:
        raise RuntimeError("terminal coordinate mismatch")
    events = steps(ids, d)
    if "".join(e["event"] for e in events) != seq:
        raise ValueError("unexpected events")
    ends = [j for j, token in enumerate(ids) if token == 198][-2 * len(seq) :]
    goal = 0
    for n, event in enumerate(events):
        goal = transition(goal, event["event"], name == "F")
        end, after = (curve[j].tolist() for j in ends[2 * n : 2 * n + 2])
        event.update(
            goal=goal,
            end=end,
            after=after,
            held=bits(end) == bits(after),
            ok=bits(end) == bits(after) == goal,
        )
    return dict(
        variant=name,
        seq=seq,
        text=text,
        curve=curve.tolist(),
        ends=ends,
        events=events,
        ok=all(e["ok"] for e in events),
    )


if __name__ == "__main__":
    manifest = root / "interleaved.json"
    if sys.argv[1:] == ["freeze"]:
        with manifest.open("x") as f:
            json.dump(plan(), f, indent=2)
    else:
        s = json.loads(manifest.read_text())
        if s != plan():
            raise ValueError("changed interleaved suite or weights")
        start = time.monotonic()
        with open_probe(model) as q, (root / "interleaved.jsonl").open("x") as f:
            for name in "EF":
                config(q, root / (name + ".gguf"))
                for i, seq in enumerate(s["streams"]):
                    r = evaluate(q, s, name, i, seq)
                    r["seconds"] = round(time.monotonic() - start, 3)
                    print(json.dumps(r), file=f, flush=True)
                    print(name, seq, r["ok"], r["seconds"], flush=True)
