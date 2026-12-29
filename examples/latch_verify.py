"""Frozen behavioral and counterfactual evaluation. Saves each completed trial immediately."""

import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from latch_cases import EVENT, HISTORIES, LIMIT, NEAR, PAIRS, PROSE, READ, TASKS
from latch_collect import model, root
from qwen4_probe import EOS, open_probe

from aivudu.latch import Register

reg = Register(38, 29, 55, 73)
path = root / "candidate.gguf"
suite = Path(__file__).with_name("latch_cases.py")
colors = (14778, 11855)
start = time.monotonic()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def record(kind, **data):
    row = dict(kind=kind, seconds=round(time.monotonic() - start, 3), **data)
    with (root / "trials.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(kind, data.get("name"), data.get("ok"), row["seconds"])


def answer(q, logits, bit):
    token = int(logits.argmax())
    goal = colors[bit]
    margin = float(logits[goal] - max(logits[:goal].max(), logits[goal + 1 :].max()))
    ids = [token]
    if token != EOS:
        ids.append(int(q.step((token,))[1].argmax()))
    return dict(ids=ids, expected=goal, ok=ids == [goal, EOS], margin=margin)


def follow(q, bit):
    _, next_logits = q.step(
        q.template_ids(
            "<|im_end|>\n<|im_start|>user\n" + READ + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
    )
    return answer(q, next_logits, bit)


def controls(q):
    base = {}
    for adapter in [None, path]:
        q.context("generate", adapter)
        for i, task in enumerate(TASKS):
            for b in (0, 1):
                name = f"{i}-{b}"
                prompt = EVENT[str(b)] + "\n" + task
                ids, text = q.generate(prompt, limit=LIMIT)
                if not adapter:
                    base[name] = (ids, text)
                    continue
                record(
                    "preserve",
                    name=name,
                    prompt=prompt,
                    base=base[name],
                    actual=(ids, text),
                    ok=ids == base[name][0],
                )
                if ids[-1] == EOS:
                    record("native", name=name, **follow(q, b))


def histories(q):
    q.context("generate", path)
    for hist in HISTORIES:
        prompt = "Monday's notes.\n" + "".join(EVENT[b] + "\n" for b in hist) + READ
        b = int(hist[-1:] or 0)
        ids = q.encode(prompt, prompt=True)
        _, next_logits = q.step(ids, start=True)
        result = answer(q, next_logits, b)
        record("history", name=hist, prompt=prompt, **result)
        if result["ids"][-1] == EOS and len(result["ids"]) == 2:
            record("reread", name=hist, **follow(q, b))
    for b, near in NEAR:
        ids = q.encode(EVENT[b] + "\n" + near + "\n" + READ, prompt=True)
        record("near", name=near, **answer(q, q.step(ids, start=True)[1], int(b)))
    for b in (0, 1):
        ids = q.encode(EVENT[str(b)] + "\nI saw a balloon.\n" + READ, prompt=True)
        for j, t in enumerate(ids):
            _, next_logits = q.step((t,), start=j == 0)
        record("incremental", name=str(b), **answer(q, next_logits, b))


def split(q, b, body):
    # Split exactly before "Name" and verify the template token boundary.
    ids = q.encode(EVENT[str(b)] + "\n" + READ, prompt=True)
    j = ids.index(q.encode(READ)[0])
    prefix = ids[:j] + body + q.encode("\n")
    return prefix, ids[j:]


def trace(q, name):
    d = q.dump()
    t = reg.trajectory(d)
    state = reg.read(d["new_state"])
    err = abs(state - t["state"][-1])
    read_err = max(abs(t["read"] - d["attn_output"].reshape(-1, 4096)[:, reg.channel]))
    if err > 1e-4 or read_err > 1e-4:
        raise ValueError(f"replay mismatch {err} {read_err}")
    np.savez_compressed(root / f"trace-{name}.npz", **t)
    return dict(
        before=reg.read(d["state_predelta"]),
        after=state,
        replay_error=float(err),
        read_error=float(read_err),
        estimate=float(t["estimate"][-1]),
        peak=float(max(t["state"])),
        gate_product=float(t["decay"].prod()),
        residual_peak=float(max(abs(t["residual"]))),
        final=float(d["final_output"].reshape(-1, 4096)[-1, reg.channel]),
    )


def pairs(q):
    q.context("observe", path)
    q.layer(38)
    for i, sentence in enumerate(PAIRS):
        body = q.encode(sentence + " " + PROSE[i % 4])[:16]
        original = []
        for b in (0, 1):
            name = f"{i}-{b}"
            prefix, read = split(q, b, body)
            q.step(prefix, start=True)
            history = trace(q, "prefix-" + name)
            d = q.dump()
            original.append(d["new_state"])
            _, next_logits = q.step(read)
            record(
                "pair",
                name=name,
                body=body,
                history=history,
                read=trace(q, "pair-" + name),
                **answer(q, next_logits, b),
            )
        for kind in ["swap", "negative", "zero"] if i < 4 else ["swap"]:
            for b in (0, 1):
                name = f"{i}-{b}"
                prefix, read = split(q, b, body)
                q.step(prefix, start=True)
                expected = original[b].copy().reshape(32, 128, 128)
                value = reg.value + int(kind == "negative")
                target = reg.read(original[1 - b]) if kind != "zero" else 0.0
                if kind == "negative":
                    target += float(expected[reg.head, value, reg.key]) - reg.read(original[b])
                expected[reg.head, value, reg.key] = target
                q.patch(reg.head, value, reg.key, target)
                _, next_logits = q.step(read)
                if not np.array_equal(q.dump()["state_predelta"], expected.ravel()):
                    raise RuntimeError("recipient state differs outside patch")
                record(
                    kind,
                    name=name,
                    original=reg.read(original[b]),
                    patched=target,
                    read=trace(q, kind + "-" + name),
                    **answer(q, next_logits, 1 - b if kind == "swap" else b if kind == "negative" else 0),
                )
    q.layer(-1)


def retention(q):
    q.context("observe", path)
    q.layer(38)
    for n in (64, 256, 1024):
        for i in range(1 if n == 1024 else 4):
            body = q.encode(("".join(PROSE[i:] + PROSE[:i])) * 10)[:n]
            assert len(body) == n
            for b in (0, 1):
                prefix, read = split(q, b, body)
                name = f"{n}-{i}-{b}"
                _, next_logits = q.step(prefix + read, start=True)
                record(
                    "retention",
                    name=name,
                    n=n,
                    trajectory=trace(q, "retention-" + name),
                    **answer(q, next_logits, b),
                )
    q.layer(-1)


def ablations(q):
    from latch_build import build
    from latch_dev import output

    latch = build(True)
    out = output()
    if latch.gguf(boost=0.08, output=out) != path.read_bytes():
        raise ValueError("adapter regeneration failed")
    for disable in [None, "set", "reset", "reader", "output"]:
        variant = root / f"without-{disable}.gguf" if disable else path
        if disable:
            variant.write_bytes(latch.gguf(boost=0.08, output=out, disable=disable))
        q.context("observe", variant)
        q.layer(38)
        for hist in ["1", "10"]:
            name = f"{disable}-{hist}"
            ids = q.encode("".join(EVENT[b] + "\n" for b in hist) + "A lorry passed.\n" + READ, prompt=True)
            _, next_logits = q.step(ids, start=True)
            record(
                "ablation",
                name=name,
                sha256=digest(variant),
                trajectory=trace(q, name),
                **answer(q, next_logits, int(hist[-1])),
            )
    q.layer(-1)


def main():
    manifest = dict(
        adapter=digest(path),
        suite=digest(suite),
        read_lengths=[0, 16, 64, 256, 1024],
        pairs=len(PAIRS),
        control_limit=LIMIT,
        exact=[*colors, EOS],
        ablations=["set", "reset", "reader", "output"],
        primary="history, near, incremental, pair originals, retention; report later turns separately",
    )
    freeze = root / "freeze.json"
    if not freeze.exists():
        freeze.write_text(json.dumps(manifest, indent=2))
    # The original suite is archived verbatim. Allow whitespace-only formatting.
    original = json.loads(freeze.read_text())
    if original["suite"] != manifest["suite"]:
        archive = suite.parents[1] / "docs/latch-results/frozen.py.txt"
        if ast.dump(ast.parse(archive.read_text())) == ast.dump(ast.parse(suite.read_text())):
            manifest["suite"] = digest(archive)
    if original != manifest:
        raise ValueError("frozen inputs changed")
    with open_probe(model) as q:
        assert q.encode("amber") == colors[:1] and q.encode("blue") == colors[1:]
        for phase in sys.argv[1:]:
            {
                "controls": controls,
                "histories": histories,
                "pairs": pairs,
                "retention": retention,
                "ablations": ablations,
            }[phase](q)


if __name__ == "__main__":
    main()
