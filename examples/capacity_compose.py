"""Sequential composition: the permit and workshop interlock (M1), then the spelling edit (M2) upstream."""

import json
import sys
import time
from random import Random

import numpy as np
from capacity_run import adapter, read, root, session, write
from compose_build import TOKENS, P, W, labels
from composition_cases import PORT, render
from composition_suite import ORDER, PROSE, confirmation, expected, transition
from discovery_probe import open_lab
from qwen4_probe import EOS, chat
from spelling_pilot import model

M1 = "adapters/composition/clean/F.gguf"
FIELDS = ("k_conv_predelta", "q_conv_predelta", "conv_output_silu", "beta_sigmoid", "gate", "state_predelta")
WANT = [f"{k}-{r.layer}#0" for r in (P, W) for k in (*FIELDS, "new_state")]
BRITISH = (
    "My neighbour favours the colour grey. She organised a tour of the harbour and apologised to the "
    "travellers for the odour near the theatre.\n"
)


def streams(seed, count=12, prefaces=("", BRITISH)):
    """Event histories with unrelated text before them or before the final question."""
    rng = Random(seed)
    fillers = confirmation()["fillers"]
    out = []
    for i in range(count):
        for j, preface in enumerate(prefaces):
            for n, gap in ((4, 0), (8, 0), (4, 64), (4, 256)):
                seq = "".join(rng.choices(ORDER, k=n))
                out.append(
                    dict(
                        id=f"{i}-{j}-{n}-{gap}", seq=seq, gap=gap, british=bool(j), port=(i + j) % 2,
                        text=preface + fillers[(i + 7 * j) % 20] + "\n" + render(seq),
                    )
                )  # fmt: skip
    return out


def states(q, ids):
    """Both register coordinates after every token, checked against the captured final state."""
    got = q.trace(ids)
    columns = []
    for r in (P, W):
        s = r.trajectory({k: got[f"{k}-{r.layer}#0"] for k in FIELDS})["state"]
        if abs(s[-1] - r.read(got[f"new_state-{r.layer}#0"])) > 0.01:
            raise ValueError("replay mismatch")
        columns.append(s)
    return np.stack(columns, 1)


def bits(v):
    return int(v[0] >= 5) * 2 + int(v[1] >= 5)


def run_streams(rows, names, label):
    """States at every sentence end, after the gap, and the exact answer to one memory question."""
    path = root / f"compose-{label}.jsonl"
    old = read(path) if path.exists() else []
    names = [n for n in names if n not in {r["arm"] for r in old}]
    out = []
    with open_lab(model, device="gpu") as q:
        s = session(q)
        tail = q.encode(PROSE * 8)

        def run(name):
            stack = [M1] + ([] if name == "alone" else [adapter(name)])
            q.context(slots=1, length=2048, adapter=stack, hooked=True)
            q.want(WANT)
            prompts = []
            for c in rows:
                head, end = chat(c["text"] + "@@" + PORT[c["port"]]).split("@@")
                ids = q.encode(head, special=True)
                n = len(ids)
                ids += tail[: c["gap"]] + q.encode("\n") if c["gap"] else []
                full = ids + q.encode(end, special=True)
                m = states(q, full)
                e = labels(ids)
                at = np.where(e != "-")[0]
                ends = [*(at[1:] - 3), n - 1]  # Last token before the next sentence's verb phrase.
                goal, trail = 0, []
                for letter, pre, stop in zip(e[at], at, ends, strict=True):
                    before, goal = goal, transition(goal, letter, True)
                    trail.append(dict(op=letter, pre=m[pre - 1].tolist(), post=m[stop].tolist(),
                                      goal=goal, before=before))  # fmt: skip
                if "".join(e[at]) != c["seq"] or goal != expected(c["seq"], True):
                    raise ValueError("event labels")
                out.append(dict(c, arm=name, trail=trail, goal=goal, held=m[len(ids) - 1].tolist(),
                                asked=m[-1].tolist()))  # fmt: skip
                prompts.append(full)
            q.context(slots=12, length=1024, adapter=stack)
            for r, g in zip(out[-len(rows) :], q.generate(prompts, 4), strict=True):
                want = [TOKENS[r["port"]][r["goal"] >> (1 - r["port"]) & 1], EOS]
                r.update(answer=g["text"], exact=g["out"] == want)

        for name in names:
            _, cost = s.measure("composition", lambda name=name: run(name))
            s.note("composition", f"{label}: {name}", cost=cost, streams=len(rows))
            print(name, "seconds", round(cost["seconds"], 1), flush=True)
        s.commons.save()
    write(path, old + out)
    return old + out


def summarize(rows):
    alone = {r["id"]: r for r in rows if r["arm"] == "alone"}
    for name in dict.fromkeys(r["arm"] for r in rows):
        mine = [r for r in rows if r["arm"] == name]
        for group in (False, True):
            part = [r for r in mine if r["british"] == group]
            t = [x for r in part for x in r["trail"]]
            ok = sum(bits(x["post"]) == x["goal"] for x in t)
            shift = np.array([np.subtract(x["post"], y["post"]) for r in part
                              for x, y in zip(r["trail"], alone[r["id"]]["trail"], strict=True)])  # fmt: skip
            held = {
                g: f"{sum(bits(r['held']) == r['goal'] for r in part if r['gap'] == g)}"
                f"/{sum(r['gap'] == g for r in part)}"
                for g in (0, 64, 256)
            }
            print(f"{name:20} british={group!s:5} events {ok}/{len(t)} held {held} "
                  f"exact {sum(r['exact'] for r in part)}/{len(part)} "
                  f"shift rms {np.sqrt((shift**2).mean(0)).round(2)}")  # fmt: skip


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    t = time.monotonic()
    if stage == "pilot":
        summarize(run_streams(streams(11, 6), ["alone", *args], "pilot"))
    if stage == "final":  # Fresh event orders. The adapters were already sealed.
        summarize(run_streams(streams(4242, 8), ["alone", *args], "final"))
    print("stage seconds", round(time.monotonic() - t, 1), json.dumps(args))
