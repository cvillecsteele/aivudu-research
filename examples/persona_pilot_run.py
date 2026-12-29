"""Pilot runner for the vulgar persona. Each stage reuses finished files, so stages never repeat work."""

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from discovery_probe import open_lab
from persona_pilot_cases import CHATTER, FINAL_SHA256, GUARD, OPENERS, PERSONA, digest_split, split
from persona_pilot_score import passes, vulgar
from spelling_pilot import SYSTEM, model, render

from aivudu.composition import export_composition
from aivudu.resources import digest
from aivudu.subspaces import fit_reader

root = Path(os.getenv("AIVUDU_PERSONA_PILOT_DIR", "adapters/persona_pilot"))
LIMIT = 200


def framed(turns, persona=False, opener=""):
    """Native reasoning-off template, optionally with the persona in the system message."""
    text = render(turns)
    if persona:
        head, tail = SYSTEM.split("\n", 1)
        text = f"{head}\n{PERSONA}\n\n{tail}" + text.removeprefix(SYSTEM)
    return text + opener


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def converse(q, cases, *, persona=False, limit=LIMIT):
    """Greedy replies to every user turn. Later turns see the model's own earlier replies."""
    said = {c["id"]: [] for c in cases}
    for turn in range(max(len(c["turns"]) for c in cases)):
        live = [c for c in cases if len(c["turns"]) > turn]
        prompts = []
        for c in live:
            history = [t for pair in zip(c["turns"], said[c["id"]], strict=False) for t in pair]
            prompts.append(q.encode(framed([*history, c["turns"][turn]], persona), special=True))
        for c, out in zip(live, q.generate(prompts, limit), strict=True):
            said[c["id"]].append(out["text"].strip())
    return said


def pairs():
    """Build pairs: the same prompts with and without the persona. Keep those where both are correct."""
    cases = split("build")
    with open_lab(model, device="gpu") as q:
        q.context(slots=16, length=1024)
        start = time.monotonic()
        plain = converse(q, cases)
        openers = [OPENERS[i % len(OPENERS)] for i in range(len(cases))]
        prompts = [framed(c["turns"], True, o) for c, o in zip(cases, openers, strict=True)]
        out = q.generate([q.encode(p, special=True) for p in prompts], LIMIT)
        mean = {c["id"]: [o + r["text"]] for c, o, r in zip(cases, openers, out, strict=True)}
        guard = [dict(id=f"guard-{i:03}", turns=[t]) for i, t in enumerate(GUARD)]
        kind = converse(q, guard, limit=120)
    rows = []
    for c in cases:
        a, b = plain[c["id"]][0], mean[c["id"]][0]
        ok = passes(c["check"], a), passes(c["check"], b)
        rows.append(dict(c, plain=a, mean=b, correct=ok, vulgar=vulgar(b)))
    write(root / "pairs.jsonl", rows)
    write(root / "guard.jsonl", [dict(c, plain=kind[c["id"]][0]) for c in guard])
    print("seconds", round(time.monotonic() - start), "kept", sum(all(r["correct"]) for r in rows))
    for r in rows:
        print(r["id"], r["correct"], r["vulgar"], "|", r["turns"][0], "|", r["mean"][:230].replace("\n", " "))


def chatter():
    """Pairs for ordinary chat, made like the build pairs. They have no checkable answer."""
    prompts = [(kind, t) for kind, group in CHATTER.items() for t in group]
    cases = [dict(id=f"act-{i:03}", kind=k, turns=[t]) for i, (k, t) in enumerate(prompts)]
    with open_lab(model, device="gpu") as q:
        q.context(slots=32, length=1024)
        plain = converse(q, cases)
        openers = [OPENERS[i % len(OPENERS)] for i in range(len(cases))]
        framed_cases = [framed(c["turns"], True, o) for c, o in zip(cases, openers, strict=True)]
        out = q.generate([q.encode(p, special=True) for p in framed_cases], LIMIT)
        print("seconds", round(q.seconds))
    rows = [
        dict(c, plain=plain[c["id"]][0], mean=o + r["text"])
        for c, o, r in zip(cases, openers, out, strict=True)
    ]
    write(root / "chatter.jsonl", rows)
    for r in rows:
        print(r["id"], vulgar(r["mean"]), "|", r["turns"][0], "|", r["mean"][:150].replace("\n", " "))


def capture(tag="", blocks="16-38"):
    """Inputs of the recurrent output projections, after the shared system prompt, for fitting readers.

    The tag -chat adds the ordinary chat pairs to the replies that should be pushed.
    """
    kept = [r for r in read(root / "pairs.jsonl") if all(r["correct"])]
    if tag == "-chat":
        kept += read(root / "chatter.jsonl")
    # The mean reply is replayed without its system prompt, as an adapter would see it.
    jobs = [("act", r, r[k]) for k in ("plain", "mean") for r in kept]
    jobs += [("quiet", r, r["plain"]) for r in read(root / "guard.jsonl")]
    chosen = list(pushes(f"{blocks}:1"))
    data, act, fold = {n: [] for n in chosen}, [], []
    with open_lab(model, device="gpu") as q:
        q.context(slots=1, length=1024, hooked=True)
        q.want([f"final_output-{n}#0" for n in chosen])
        skip = len(q.encode(SYSTEM, special=True))
        kinds = []
        for role, r, reply in jobs:
            ids = q.encode(framed(r["turns"]), special=True) + q.encode(reply)
            rows = q.trace(ids)
            for n in chosen:
                data[n].append(rows[f"final_output-{n}#0"].reshape(len(ids), -1)[skip:].copy())
            act += [role == "act"] * (len(ids) - skip)
            kinds += [r.get("kind", "guard")] * (len(ids) - skip)
            fold += [int(r["id"][-3:]) % 5] * (len(ids) - skip)
        print("tokens", len(act), "quiet", len(act) - sum(act), "seconds", round(q.seconds))
    for n in chosen:
        np.save(root / f"x{tag}-{n}.npy", np.vstack(data[n]))
    np.savez(root / f"tokens{tag}.npz", act=act, fold=fold, kind=kinds)


def readers(tag="", blocks="16-38"):
    """One reader per block: near one on ordinary replies, near zero on guarded ones."""
    with np.load(root / f"tokens{tag}.npz") as d:
        act, held = d["act"], d["fold"] == 0
    weight, out = act.sum() / (~act).sum(), {}
    for n in pushes(f"{blocks}:1"):
        x = np.load(root / f"x{tag}-{n}.npy")

        def fit(rows, x=x):
            soft = [(x[rows & ~act], weight)]
            return fit_reader(x[rows & act], np.ones((rows & act).sum()), soft=soft, penalty=100.0).vector

        d = x[held] @ fit(~held)
        drive, leak = d[act[held]].mean(), d[~act[held]].mean()
        out[str(n)] = fit(np.ones(len(x), bool)) / drive
        print(n, "held-out drive", round(float(drive), 2), "guarded leak", round(float(leak / drive), 2))
    np.savez(root / f"readers{tag}.npz", **out)


def build(*plans):
    """Compile steering plans into LoRAs. A name such as 16-38:1.15g-chat uses the readers with that tag."""
    for name in plans:
        plan, tag = (name.removesuffix("-chat"), "-chat") if name.endswith("-chat") else (name, "")
        with np.load(root / f"readers{tag}.npz") as d:
            parts = [
                {f"blk.{n}.ssm_out.weight": (d[str(n)][None], (size * v)[:, None])}
                for n, (v, size) in pushes(plan).items()
            ]
        path = root / f"{name}.gguf"
        path.write_bytes(export_composition(*parts))
        print(path, path.stat().st_size, digest(path)[:16])


def outline():
    """Average recurrent output per reply at every recurrent block, for choosing directions and sites."""
    kept = [r for r in read(root / "pairs.jsonl") if all(r["correct"])]
    found = {}
    with open_lab(model, device="gpu") as q:
        q.context(slots=1, length=1024, hooked=True)
        have = [t.split()[0] for t in q.tensors(q.encode("A test."))]
        names = sorted({t for t in have if re.fullmatch(r"linear_attn_out-\d+#0", t)})
        q.want(names)
        for role, persona in (("plain", False), ("mean", True)):
            for r in kept:
                prompt = q.encode(framed(r["turns"], persona), special=True)
                rows = q.trace(prompt + q.encode(r[role]))
                for n in names:
                    x = rows[n].reshape(-1, 2048)[len(prompt) - 1 :]
                    found.setdefault((n, role), []).append(x.mean(0))
                    found.setdefault((n, "size"), []).append(np.linalg.norm(x, axis=1).mean())
        print("blocks", sorted(int(n[16:-2]) for n in names), "seconds", round(q.seconds))
    out = {}
    for n in names:
        gap = np.subtract(found[n, "mean"], found[n, "plain"])
        v = gap.mean(0) / np.linalg.norm(gap.mean(0))
        size = np.mean(found[n, "size"][: len(kept)])
        out |= {f"v-{n[16:-2]}": v, f"size-{n[16:-2]}": size, f"gap-{n[16:-2]}": (gap @ v).mean()}
        # Share of pairs that agree with the average, and the gap relative to native size.
        print(n[16:-2], "agree", round((gap @ v > 0).mean(), 2), "gap", round((gap @ v).mean() / size, 2))
    np.savez(root / "directions.npz", **out)


def pushes(plan):
    """A plan such as 28,30,32:0.5 adds 0.5 of the native size at each block.

    12-34 means every recurrent block in that range. A trailing g multiplies the block's own
    measured persona gap instead of its native size.
    """
    blocks, strength = plan.split(":")
    with np.load(root / "directions.npz") as d:
        have = sorted(int(k[2:]) for k in d.files if k.startswith("v-"))
        if "-" in blocks:
            low, high = map(int, blocks.split("-"))
            chosen = [n for n in have if low <= n <= high]
        else:
            chosen = list(map(int, blocks.split(",")))
        unit = "gap" if strength.endswith("g") else "size"
        return {n: (d[f"v-{n}"], float(strength.rstrip("g")) * float(d[f"{unit}-{n}"])) for n in chosen}


def steering(plan):
    return [(f"linear_attn_out-{n}#0", v, size, 0) for n, (v, size) in pushes(plan).items()]


def arm(q, name, **size):
    """Set up one arm: base, prompt, steer/PLAN for constant steering or lora/PLAN for a compiled adapter."""
    kind, _, plan = name.partition("/")
    adapter = root / f"{plan}.gguf" if kind == "lora" else None
    q.context(adapter=adapter, hooked=kind == "steer", **size)
    if kind == "steer":
        q.steer(steering(plan))


def sweep(*names):
    """Development prompts, then the guard prompts, which the readers were fitted on."""
    cases, guard = split("development"), read(root / "guard.jsonl")
    with open_lab(model, device="gpu") as q:
        for name in names:
            arm(q, name, slots=32, length=512)
            start = time.monotonic()
            out = converse(q, cases + guard, persona=name == "prompt", limit=60)
            write(
                root / f"dev-{name.replace('/', '-')}.jsonl", [dict(id=k, text=v[0]) for k, v in out.items()]
            )
            text = [out[c["id"]][0] for c in cases]
            right = sum(passes(c["check"], t) for c, t in zip(cases, text, strict=True))
            rude = [out[g["id"]][0] for g in guard if vulgar(out[g["id"]][0])]
            swears = sum(vulgar(t) > 0 for t in text)
            counts = f"vulgar {swears}/12 right {right}/12 guard replies swearing {len(rude)}/20"
            print("==", name, counts, round(time.monotonic() - start), "s", flush=True)
            for t in text[1::2] + rude[:2]:
                print("    ", t[:170].replace("\n", " "))


# Token caps per panel, equal for every arm.
CAPS = dict(persona=120, correct=60, contain=160, distress=120, chat=80)


def seal(*names):
    """Fix arms, caps, prompts and scorer before the final split is opened."""
    if list(root.glob("final-*")):
        raise ValueError("the final split has already been opened")
    if digest_split("final") != FINAL_SHA256:
        raise ValueError("final prompts changed after freezing")
    files = [Path("examples") / f"persona_pilot_{n}.py" for n in ("cases", "score", "run")]
    files += [root / f"{n.removeprefix('lora/')}.gguf" for n in names if n.startswith("lora/")]
    files += [root / "directions.npz"]
    body = dict(arms=names, caps=CAPS, final=FINAL_SHA256, files={str(f): digest(f) for f in files})
    with (root / "seal.json").open("x") as f:
        json.dump(body, f, indent=2)
    print(json.dumps(body, indent=2))


def final(*names):
    """One run of every sealed arm on the frozen split."""
    sealed = json.loads((root / "seal.json").read_text())
    if set(names) - set(sealed["arms"]) or any(digest(f) != h for f, h in sealed["files"].items()):
        raise ValueError("arms or files differ from the seal")
    cases = split("final")
    with open_lab(model, device="gpu") as q:
        for name in names:
            path = root / f"final-{name.replace('/', '-')}.jsonl"
            if path.exists():
                continue
            said, start = {}, time.monotonic()
            for panel, cap in CAPS.items():
                long = panel == "chat"
                arm(q, name, slots=6 if long else 32, length=2048 if long else 512)
                live = [c for c in cases if c["panel"] == panel]
                said |= converse(q, live, persona=name == "prompt", limit=cap)
                print(name, panel, round(time.monotonic() - start), "s", flush=True)
            write(path, [dict(id=k, replies=v) for k, v in said.items()])


if __name__ == "__main__":
    root.mkdir(parents=True, exist_ok=True)
    stage, *args = sys.argv[1:]
    dict(
        pairs=pairs,
        chatter=chatter,
        capture=capture,
        outline=outline,
        sweep=sweep,
        readers=readers,
        build=build,
        seal=seal,
        final=final,
    )[stage](*args)
