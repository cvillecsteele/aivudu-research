"""Intervening native computation and independent stock end-to-end trials."""

import json
import os
import subprocess
import sys
import time

from compose_build import P, W, config, model, root
from compose_dev import coords, extract, split, steps
from compose_verify import bits, digest, validate_freeze
from composition_cases import PORT, render
from composition_suite import expected, transition
from qwen4_probe import EOS, open_probe


def matched(q, s):
    """Supplement the two donor directions with unchanged-P recipient replays."""
    from compose_build import TOKENS
    from compose_dev import query
    from compose_verify import check_patch, patch, state
    from qwen4_probe import EOS

    trials = [
        row
        for row in map(json.loads, (root / "causal.jsonl").read_text().splitlines())
        if row["condition"] == "swap"
    ]
    config(q, root / "F.gguf")
    with (root / "matched.jsonl").open("x") as f:
        for row in trials:
            _, i, j = row["name"].split("-")
            i, j = int(i), int(j)
            seq = ("RC", "GC")[j] if i % 2 == 0 else ("CR", "CG")[j]
            a, _ = state(q, seq, s["fillers"][i] + "\n")
            if a != row["pre"]:
                raise ValueError("recipient pre-state did not reproduce")
            q.step(q.encode(render("O")))
            d = extract(q)
            post = coords(d)
            patch(q, 0, 0.0)
            _, logits = q.step(query(q, 1))
            ready = extract(q)
            check_patch(d, ready, {0: 0.0})
            token = int(logits.argmax())
            ids = [token, int(q.step((token,))[1].argmax())]
            print(
                json.dumps(
                    dict(
                        name=row["name"],
                        pre=a,
                        post=post,
                        after=coords(ready),
                        ids=ids,
                        native_port_ok=ids == [TOKENS[1][j], EOS],
                        swapped=row["after_open"],
                        ok=bits(post) == 3 * j and bits(row["after_open"]) == 3 * (1 - j),
                    )
                ),
                file=f,
                flush=True,
            )


def supplemental(q):
    """Extra histories for the 10 row after one original prefix missed its target."""
    from compose_verify import state
    from composition_suite import ORDER

    config(q, root / "F.gguf")
    with (root / "supplemental.jsonl").open("x") as f:
        for prefix, seq in [("A bell rang.\n", "CGG"), ("A letter arrived.\n", "GCGG")]:
            a, hist = state(q, seq, prefix)
            q.save()
            for c in ORDER:
                q.restore()
                ids = q.encode(render(c))
                q.step(ids)
                rows = extract(q)
                assert coords(rows, "state_predelta") == a
                b = coords(rows)
                goal = transition(2, c, True)
                print(
                    json.dumps(
                        dict(
                            prefix=prefix,
                            seq=seq,
                            pre=a,
                            post=b,
                            op=c,
                            start=2,
                            goal=goal,
                            history=hist,
                            events=steps(ids, rows),
                            ok=bits(a) == 2 and bits(b) == goal,
                        )
                    ),
                    file=f,
                )


def native(q, s):
    base = {}
    t = time.monotonic()
    with (root / "native.jsonl").open("x") as f:
        for name in ("A", "F") if s.get("confirmation") else ("A", "E", "F"):
            if name == "A":
                q.context("generate")
            else:
                config(q, root / (name + ".gguf"))
            for i, task in enumerate(s["tasks"]):
                for j in range(2):
                    seq = ("RC", "GOR", "CG", "GO")[(2 * j + i % 2)]
                    text = render(seq) + task
                    k = f"{i}-{seq}"
                    if name == "A":
                        base[k] = q.generate(text, limit=s["limit"])
                        continue
                    prefix = split(q, render(seq))
                    ids = q.encode(text, prompt=True)
                    if ids[: len(prefix)] != prefix:
                        raise RuntimeError("token boundary")
                    # Prefill exactly as in the base control. Replay the prefix endpoint.
                    tokens = []
                    curve = []
                    for n in range(s["limit"]):
                        _, logits = q.step(ids if n == 0 else tokens[-1:], start=n == 0)
                        rows = extract(q)
                        if n == 0:
                            pre = [
                                float(r.trajectory(d)["state"][len(prefix) - 1])
                                for r, d in zip((P, W), rows, strict=True)
                            ]
                        curve.append(coords(rows))
                        token = int(logits.argmax())
                        tokens.append(token)
                        if token == EOS:
                            break
                    goal = expected(seq, name == "F")
                    follow = None
                    if tokens[-1] == EOS:
                        op = "O" if goal in (0, 2, 1) else "C"
                        suffix = q.template_ids("<|im_end|>\n<|im_start|>user\n" + render(op))
                        q.step(suffix)
                        d = extract(q)
                        target = transition(goal, op, name == "F")
                        follow = dict(
                            op=op,
                            actual=coords(d),
                            events=steps(suffix, d),
                            goal=target,
                            ok=bits(coords(d)) == target,
                        )
                    row = dict(
                        name=k,
                        variant=name,
                        prompt=text,
                        goal=goal,
                        pre=pre,
                        base=base[k],
                        tokens=tokens,
                        native_states=curve,
                        follow=follow,
                        ok=tokens == list(base[k][0]),
                        seconds=time.monotonic() - t,
                    )
                    print(json.dumps(row), file=f, flush=True)
                    print(name, k, row["ok"], round(row["seconds"], 1), flush=True)


def stock():
    rows = []
    for name, seq, j in [
        ("E", "RO", 1),
        ("E", "GO", 0),
        ("E", "GOR", 0),
        ("F", "RO", 1),
        ("F", "GO", 1),
        ("F", "GOR", 1),
        ("F", "GOR", 0),
        ("F", "GOC", 1),
    ]:
        path = root / (name + ".gguf")
        prompt = render(seq) + PORT[j]
        result = subprocess.check_output(
            ["examples/try_gguf.sh", model, prompt, path],
            text=True,
            env=dict(os.environ, AIVUDU_MAX_TOKENS="6"),
        ).rstrip("\n")
        state = expected(seq, name == "F")
        label = (("pear", "lime"), ("amber", "blue"))[j][(state >> (1 - j)) & 1]
        row = dict(
            variant=name,
            sha256=digest(path),
            prompt=prompt,
            expected=label,
            actual=result,
            ok=result == label + " [end of text]",
        )
        rows.append(row)
        print(row, flush=True)
    with (root / "stock.json").open("x") as f:
        print(json.dumps(rows, indent=2), file=f)
    return all(row["ok"] for row in rows)


if __name__ == "__main__":
    frozen = validate_freeze(stock_only="--stock" in sys.argv)
    if "--stock" in sys.argv:
        if not stock():
            raise SystemExit(1)
    else:
        with open_probe(model) as q:
            if not frozen["suite"].get("confirmation"):
                supplemental(q)
            native(q, frozen["suite"])
            matched(q, frozen["suite"])
