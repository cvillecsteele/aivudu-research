"""Frozen evaluation of independent and interlocked memory. No runtime controller."""

import hashlib
import json
import sys
import time

import numpy as np
from compose_build import TOKENS, P, W, config, labels, model, root, save
from compose_dev import coords, extract, observe, query, split, steps
from compose_interlock import program
from composition_cases import EVENT, PORT, render
from composition_suite import ORDER, confirmation, expected, suite, transition
from qwen4_probe import EOS, open_probe

T = time.monotonic()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(fresh=False):
    manifest = root / "freeze.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    for name, link in [("E", False), ("F", True)]:
        for dis in (
            ["P-writer", "P-reader", "W-writer", "W-reader"] if not link else ["link", "W-writer", "output"]
        ):
            save(name + "-" + dis, *program(link, disable=dis, ports=dis != "output", correct=True))
    with manifest.open("x") as f:
        json.dump(
            dict(
                suite=confirmation() if fresh else suite(),
                hashes={p.stem: digest(p) for p in sorted(root.glob("*.gguf"))},
                threshold=[5.0, 5.0],
                rule=(
                    "PW order, coordinate >= threshold, require desired pre and post states on cells; "
                    "exact label + EOS on readouts"
                ),
                ports=PORT,
                events=EVENT,
            ),
            f,
            indent=2,
        )


def bits(values):
    return int(values[0] >= 5) * 2 + int(values[1] >= 5)


def key(x):
    return [x >> 1, x & 1]


def record(kind, **row):
    out = dict(kind=kind, seconds=round(time.monotonic() - T, 3), **row)
    print(kind, row.get("name"), row.get("ok"), out["seconds"], flush=True)
    with (root / (phase + ".jsonl")).open("a") as f:
        print(json.dumps(out), file=f)


def state(q, seq, prefix=""):
    ids = split(q, prefix + render(seq))
    q.step(ids, start=True)
    d = extract(q)
    return coords(d), steps(ids, d)


def read(q, j, b):
    r = observe(q, j)
    r["ok"] = r["ids"] == [TOKENS[j][b], EOS]
    return r


def independent(q, s):
    config(q, root / "E.gguf")
    cases = [(seq, 0, "") for seq in s["independent"]] + [(seq, 0, near + "\n") for seq, near in s["near"]]
    cases.extend((seq, n, "") for n in (64, 256, 1024) for seq in ["RCC", "CRO", "GCG", "CGO"])
    for i, (seq, n, extra) in enumerate(cases):
        # Ordinary token slices exclude surrounding line breaks.
        prefix = s["fillers"][i % 20] + "\n"
        ids = split(q, prefix + render(seq) + extra)
        if n:
            ids += q.encode(s["prose"] * 20)[:n] + q.encode("\n")
        q.step(ids, start=True)
        rows = extract(q)
        a = coords(rows)
        goal = expected(seq, False)
        q.save()
        ports = []
        for j, b in enumerate(key(goal)):
            q.restore()
            ports.append(read(q, j, b))
        ok = bits(a) == goal and all(p["ok"] and bits(p["after"]) == goal for p in ports)
        record(
            "independent",
            name=i,
            seq=seq,
            prefix=prefix,
            extra=extra,
            n=n,
            goal=goal,
            state=a,
            ports=ports,
            events=steps(ids, rows),
            ok=ok,
        )
        if i in [0, 1, 3, 7, 8, 11, 13, 14]:
            # Append only the normal end of the actual generated answer.
            if ports[1]["ids"][-1] == EOS:
                q.step(q.template_ids("<|im_end|>\n<|im_start|>user\n"))
                second = read(q, 1, goal & 1)
                record(
                    "repeat",
                    name=i,
                    port=second,
                    goal=goal,
                    ok=second["ok"] and bits(second["after"]) == goal,
                )


def cells(q, s):
    config(q, root / "F.gguf")
    for i, starts in enumerate(s["starts"]):
        prefix = s["fillers"][i] + "\n"
        for k, seq in enumerate(starts):
            a, hist = state(q, seq, prefix)
            q.save()
            for c in ORDER:
                q.restore()
                ids = q.encode(render(c))
                q.step(ids)
                d = extract(q)
                if coords(d, "state_predelta") != a:
                    raise RuntimeError("branch mismatch")
                b = coords(d)
                goal = transition(k, c, True)
                record(
                    "cell",
                    name=f"{i}-{k}-{c}",
                    seq=seq,
                    prefix=prefix,
                    start=k,
                    op=c,
                    goal=goal,
                    pre=a,
                    post=b,
                    history=hist,
                    events=steps(ids, d),
                    ok=bits(a) == k and bits(b) == goal,
                )


def trajectories(q, s):
    for guard in (True,) if s.get("confirmation") else (True, False):
        variant = "F" if guard else "E"
        config(q, root / (variant + ".gguf"))
        for length, seqs in s["random"].items():
            for i, seq in enumerate(seqs):
                prefix = s["fillers"][19 - i] + "\n"
                ids = split(q, prefix + render(seq))
                q.step(ids, start=True)
                d = extract(q)
                e = labels(ids)
                traces = [r.trajectory(v) for r, v in zip((P, W), d, strict=True)]
                curve = np.column_stack([v["state"] for v in traces])
                if max(abs(coords(d) - curve[-1])) > 0.001:
                    raise RuntimeError("state replay mismatch")
                events = steps(ids, d)
                ends = [j for j, token in enumerate(ids) if token == 198][-len(seq) :]
                if "".join(item["event"] for item in events) != seq:
                    raise RuntimeError("lost event")
                goal = 0
                for j, (item, c) in enumerate(zip(events, seq, strict=True)):
                    goal = transition(goal, c, guard)
                    item.update(end=curve[ends[j]].tolist(), goal=goal, ok=bits(curve[ends[j]]) == goal)
                record(
                    "random",
                    name=f"{variant}-{length}-{i}",
                    variant=variant,
                    seq=seq,
                    prefix=prefix,
                    events=events,
                    curve=curve.tolist(),
                    positions=np.flatnonzero(e != "-").tolist(),
                    ends=ends,
                    ok=all(item["ok"] for item in events),
                )


def address(reg, neighbor=False, distant=False):
    return reg.head + int(distant), reg.value + int(neighbor), reg.key


def patch(q, index, value, neighbor=False, distant=False):
    r = (P, W)[index]
    q.patch(*address(r, neighbor, distant), value, second=bool(index))


def check_patch(before, after, targets, neighbor=False, distant=False):
    for i, r in enumerate((P, W)):
        wanted = before[i]["new_state"].copy().reshape(32, 128, 128)
        if i in targets:
            wanted[address(r, neighbor, distant)] = targets[i]
        if not np.array_equal(after[i]["state_predelta"], wanted.ravel()):
            raise RuntimeError("non-target state changed")


def independence(q, s):
    config(q, root / "E.gguf")
    seqs = ["CR", "OR", "GC", "OG"]
    recipient = []
    saved = []
    neighbor_values = []
    for i, seq in enumerate(seqs):
        a, h = state(q, seq, "Sam wrote a note.\n")
        recipient.append(a)
        saved.append(extract(q))
        neighbor_values.append(
            [
                float(d["new_state"].reshape(32, 128, 128)[r.head, r.value + 1, r.key])
                for r, d in zip((P, W), saved[-1], strict=True)
            ]
        )
        q.save(i)
    for i in range(4):
        for mask in (0, 1, 2, 3, -1):
            goal = i ^ max(0, mask)
            for j, b in enumerate(key(goal)):
                q.restore(i)
                targets = {}
                for k in range(2):
                    if mask < 0 or key(mask)[k]:
                        target = recipient[3 - i][k]
                        if mask < 0:
                            # Neighbor baseline sampled from the stored prefix.
                            target = neighbor_values[i][k] + target - recipient[i][k]
                        targets[k] = target
                        patch(q, k, target, mask < 0)
                _, logits = q.step(query(q, j))
                rows = extract(q)
                check_patch(saved[i], rows, targets, mask < 0)
                a = coords(rows, "state_predelta")
                post = coords(rows)
                token = int(logits.argmax())
                ids = [token, int(q.step((token,))[1].argmax())]
                record(
                    "independence",
                    name=f"{i}-{mask}-{j}",
                    mask=mask,
                    port=j,
                    pre=recipient[i],
                    patched=a,
                    post=post,
                    targets=targets,
                    ids=ids,
                    goal=goal,
                    ok=ids == [TOKENS[j][b], EOS] and bits(post) == goal and bits(a) == goal,
                )


def causal(q, s, *, other_head=False):
    conditions = [
        ("F", "swap", 20),
        ("F", "no_event", 4),
        ("F", "neighbor", 4),
        ("F-link", "link", 4),
        ("F-W-writer", "writer", 4),
        ("F-output", "output", 4),
    ]
    if other_head:
        conditions = [("F", "distant", 4)]
    for variant, condition, count in conditions:
        config(q, root / (variant + ".gguf"))
        for i in range(count):
            pp = []
            for j in range(2):
                seq = ("RC", "GC")[j] if i % 2 == 0 else ("CR", "CG")[j]
                prefix = s["fillers"][i] + "\n"
                state(q, seq, prefix)
                pp.append(extract(q))
                q.save(j)
            for j in range(2):
                q.restore(j)
                pre = coords(pp[j])
                target = coords(pp[1 - j])[0]
                neighbor = condition == "neighbor"
                distant = condition == "distant"
                if neighbor or distant:
                    target += (
                        float(pp[j][0]["new_state"].reshape(32, 128, 128)[address(P, neighbor, distant)])
                        - pre[0]
                    )
                patch(q, 0, target, neighbor, distant)
                ids = q.encode("The clock struck twelve.\n" if condition == "no_event" else render("O"))
                q.step(ids)
                rows = extract(q)
                check_patch(pp[j], rows, {0: target}, neighbor, distant)
                start = coords(rows, "state_predelta")
                post = coords(rows)
                want = j if neighbor or distant else 1 - j
                output = want if condition in ("neighbor", "distant", "swap", "output") else 0
                ok = bits(pre) == 2 * j and bits(start) == 2 * want and bits(post) == 2 * want + output
                result = None
                if condition != "output":
                    patch(q, 0, 0.0)
                    _, logits = q.step(query(q, 1))
                    after = extract(q)
                    check_patch(rows, after, {0: 0.0})
                    token = int(logits.argmax())
                    result = dict(
                        pre=coords(after, "state_predelta"),
                        after=coords(after),
                        ids=[token, int(q.step((token,))[1].argmax())],
                    )
                    ok = ok and bits(result["after"]) == output and result["ids"] == [TOKENS[1][output], EOS]
                record(
                    "causal",
                    name=f"{condition}-{i}-{j}",
                    condition=condition,
                    recipient=j,
                    pre=pre,
                    target=target,
                    before_open=start,
                    after_open=post,
                    events=steps(ids, rows),
                    read=result,
                    goal=output,
                    ok=ok,
                )


def ablations(q, s):
    for ablation in ("P-writer", "P-reader", "W-writer", "W-reader"):
        config(q, root / ("E-" + ablation + ".gguf"))
        for seq in ("GO", "OG"):
            a, h = state(q, seq, "The weather is mild.\n")
            q.save()
            ports = []
            for j in range(2):
                q.restore()
                ports.append(read(q, j, int(ablation[0] != "PW"[j])))
            goal = (1 if ablation[0] == "P" else 2) if ablation.endswith("writer") else 3
            record(
                "ablation",
                name=ablation + "-" + seq,
                state=a,
                goal=goal,
                events=h,
                ports=ports,
                ok=bits(a) == goal and all(r["ok"] for r in ports),
            )


def validate_freeze(*, stock_only=False):
    data = json.loads((root / "freeze.json").read_text())
    names = ["E", "F"] if stock_only else data["hashes"]
    if any(digest(root / (k + ".gguf")) != data["hashes"][k] for k in names):
        raise ValueError("candidate changed")
    plan = confirmation if data["suite"].get("confirmation") else suite
    if data["suite"] != json.loads(json.dumps(plan())):
        raise ValueError("suite changed")
    if data["events"] != EVENT or data["ports"] != list(PORT) or data["threshold"] != [5, 5]:
        raise ValueError("events, ports or state threshold changed")
    return data


def main(phases):
    global phase
    if phases == ["freeze"]:
        freeze()
        return
    data = validate_freeze()
    with open_probe(model) as q:
        for phase in phases:
            if (root / (phase + ".jsonl")).exists():
                raise ValueError("existing trial file")
            actions = dict(
                cells=cells,
                trajectories=trajectories,
                independent=independent,
                causal=causal,
                distant=lambda q, s: causal(q, s, other_head=True),
                independence=independence,
                ablations=ablations,
            )
            actions[phase](q, data["suite"])


if __name__ == "__main__":
    main(sys.argv[1:])
