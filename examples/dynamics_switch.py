"""Matched paths with identical intermediate inputs. Transplant only the source."""

import numpy as np
from compose_dev import split
from dynamics_bc import calibrated
from dynamics_data import locate, render, root
from dynamics_pilot import save
from dynamics_run import setup
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

from aivudu.dynamics import hysteresis
from aivudu.dynamics_qwen import synthesize_regulator, transplant


def regulator():
    link = calibrated(True)
    return hysteresis(
        link.source.accumulator.target,
        link.target.accumulator.target,
        activate_at=0.063,
        deactivate_at=-0.063,
    )


def switch(single=False):
    return save(
        "single" if single else "band", synthesize_regulator(calibrated(True), regulator(), single=single)
    )


def paths(q, prefix, sequence, *, filler="", link=None):
    # Each step processes the sampled event through to just before the next one.
    link = link or calibrated(True)
    y = link.target.positive
    text = prefix + "\n" + render("?" * len(sequence)) + filler
    ids = split(q, text)
    ix = np.flatnonzero(locate(q, ids) == "?").tolist() + [len(ids)]
    if len(ix) != len(sequence) + 1:
        raise ValueError(text)
    q.step(ids[: ix[0]], start=True)
    q.save()
    original = [q.dump(second=j)["new_state"] for j in (False, True)]
    trials = []
    for sign in (1, -1):
        q.restore()
        pre = original.copy()
        rows = []
        for i, level in enumerate(sequence):
            x = sign * level
            before = transplant(q, link.source, x, pre[0])
            q.step(ids[ix[i] : ix[i + 1]])
            a = q.dump()
            b = q.dump(second=True)
            if not np.array_equal(before, a["state_predelta"]) or not np.array_equal(
                pre[1], b["state_predelta"]
            ):
                raise ValueError("patch mismatch")
            tr = y.trajectory(b)
            scores = b["hc_mixed"].reshape(-1, 2048)[0] @ link.readers.T
            rows.append(
                dict(
                    input=x,
                    pre=y.read(pre[1]),
                    scores=scores.tolist(),
                    state=tr["state"].tolist(),
                    alpha=tr["decay"].tolist(),
                    write=tr["write"].tolist(),
                    source=link.source.trace(a)["state"].tolist(),
                )
            )
            pre = [a["new_state"], b["new_state"]]
        trials.append(rows)
        print(
            prefix,
            sign,
            np.round([r["state"][0] for r in rows], 2),
            np.round([r["state"][-1] for r in rows], 2),
            flush=True,
        )
    return dict(prefix=prefix, ids=ids, steps=ix, paths=trials)


def pilot():
    with open_probe(model) as q:
        for single in [False, True]:
            p = switch(single)
            setup(q, p)
            rows = [
                paths(q, t, [0.18, -0.023, 0.023, 0.0, -0.18]) for t in ["March.", "We left.", "Cold tea."]
            ]
            write(root / (p.stem + "-dev.json"), rows)


if __name__ == "__main__":
    pilot()
