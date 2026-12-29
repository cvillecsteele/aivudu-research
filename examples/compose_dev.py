"""Common prefixes for adapter comparisons. Branches use the same cached prefix."""

import json
import sys
import time

import numpy as np
from compose_build import TOKENS, P, W, config, history, model, root
from composition_cases import DEV, PORT, render
from qwen4_probe import EOS, chat, open_probe


def split(q, text):
    ids = q.encode(text + PORT[0], prompt=True)
    n = len(q.template_ids(chat(PORT[0]).split(PORT[0])[1])) + len(q.encode(PORT[0]))
    assert ids[-n:] == q.encode(PORT[0], prompt=True)[-n:]
    return ids[:-n]


def query(q, port):
    return q.template_ids(PORT[port] + chat(PORT[port]).split(PORT[port])[1])


def extract(q):
    return [q.dump(), q.dump(second=True)]


def coords(rows, side="new_state"):
    return [r.read(d[side]) for r, d in zip((P, W), rows, strict=True)]


def observe(q, port):
    _, logits = q.step(query(q, port))
    state = coords(extract(q))
    token = int(logits.argmax())
    nxt = None if token == EOS else int(q.step((token,))[1].argmax())
    return dict(
        ids=[token, nxt], after=state, scores=logits[np.ravel(TOKENS)].tolist(), peak=float(logits.max())
    )


def steps(ids, rows):
    from compose_build import labels

    e = labels(ids)
    traces = [r.trajectory(d) for r, d in zip((P, W), rows, strict=True)]
    s = np.stack([a["state"] for a in traces], axis=1)
    if max(abs(s[-1] - coords(rows))) > 0.001:
        raise ValueError("replay mismatch")
    return [dict(event=str(e[j]), pre=s[j - 1].tolist(), post=s[j].tolist()) for j in np.where(e != "-")[0]]


def compare(names):
    t = time.monotonic()
    with open_probe(model) as q:
        for name in names:
            config(q, root / (name + ".gguf") if name != "A" else None)
            with (root / f"dev-{name}.jsonl").open("x") as f:
                for seq in DEV:
                    ids = split(q, render(seq))
                    q.step(ids, start=True)
                    rows = extract(q)
                    state = coords(rows)
                    q.save()
                    ports = []
                    for j in range(2):
                        q.restore()
                        ports.append(observe(q, j))
                    print(
                        name,
                        seq,
                        history(seq),
                        np.round(state, 3),
                        [v["ids"] for v in ports],
                        round(time.monotonic() - t, 1),
                        flush=True,
                    )
                    print(
                        json.dumps(dict(seq=seq, state=state, ports=ports, events=steps(ids, rows))),
                        file=f,
                        flush=True,
                    )


if __name__ == "__main__":
    compare(sys.argv[1:])
