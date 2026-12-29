"""Frozen tests of the alarm allocation and the already installed interlock."""

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np
from compose_build import TOKENS, P, W
from compose_dev import coords, extract, query, split
from compose_report import score
from compose_verify import bits, key
from composition_suite import expected
from qwen4_probe import EOS, chat, open_probe
from resource_inventory import ROOT, read, write
from resource_synthesis import ASK, WORDS, baseline, choose, labels, model, render

from aivudu.resources import digest, verify_allocation

CASES = [
    ("A bird sang outside.", "RCA", 0, 1),
    ("A bird sang outside.", "RCD", 0, 1),
    ("It rained overnight.", "GOA", 0, 0),
    ("It rained overnight.", "GOD", 0, 0),
    ("Two chairs stood nearby.", "ADCG", 0, 0),
    ("Dinner was ready.", "DAGOR", 0, 1),
    ("A bell rang twice.", "GCA", 64, 1),
    ("A train arrived.", "GORD", 64, 0),
]
PROSE = (
    "The tide came in slowly as the children walked along the beach. "
    "A gull flew inland over the dunes and the fishermen carried their nets up the path. "
    "In the distance a ferry crossed the bay. "
) * 4


def manifest(arm):
    folder = ROOT / arm
    return dict(
        cases=[list(c) for c in CASES],
        prose=PROSE,
        ask=ASK,
        words=list(WORDS),
        prompts=[prefix + "\n" + render(seq) for prefix, seq, _, _ in CASES],
        request=digest(ROOT / "request.json"),
        build=digest(folder / "build.json"),
        adapter=digest(folder / "alarm.gguf"),
        baseline=digest(baseline / "F.gguf"),
        pairs=[[0, 1], [2, 3]],
        threshold=5,
        stock=[0, 1],
    )


def stock(arm):
    folder = ROOT / arm
    s = read(folder / "frozen.json")
    if s != manifest(arm):
        raise ValueError("changed evaluation")
    results = []
    for i in s["stock"]:
        prompt = s["prompts"][i] + ASK
        response = subprocess.check_output(
            ["examples/try_gguf.sh", model, prompt, folder / "alarm.gguf"],
            text=True,
            env=dict(os.environ, AIVUDU_MAX_TOKENS="6"),
        ).rstrip("\n")
        word = WORDS[int(CASES[i][1].endswith("A"))]
        results.append(
            dict(prompt=prompt, expected=word, actual=response, ok=response == word + " [end of text]")
        )
    return results


def evaluate(arm):
    start = time.monotonic()
    folder = ROOT / arm
    frozen = read(folder / "frozen.json")
    if manifest(arm) != frozen:
        raise ValueError("changed adapter or evaluation inputs")
    graph, alloc = choose(arm)
    reg = alloc.resource
    built = read(folder / "build.json")
    tokens = built["labels"]
    trials = []
    swaps = []
    path = folder / "alarm.gguf"
    passes = total = 0
    with open_probe(model) as q:

        def step(ids, **kw):
            nonlocal passes, total
            passes += 1
            total += len(ids)
            return q.step(ids, **kw)

        def answer(ids):
            token = int(step(ids)[1].argmax())
            return [token, None if token == EOS else int(step((token,))[1].argmax())]

        for i, (_prefix, seq, n, port) in enumerate(CASES):
            ids = split(q, frozen["prompts"][i])
            if n:
                filler = q.encode(PROSE)[:n]
                assert len(filler) == n
                ids += filler + q.encode("\n")
            goal = expected("".join(c for c in seq if c in "GROC"), True)
            bit = int(seq.rfind("A") > seq.rfind("D"))
            trials.append(dict(index=i, ids=list(ids), goal=goal, alarm=bit, port=port, n=n))
        for variant, adapter in (("original", baseline / "F.gguf"), ("combined", path)):
            q.context("observe", adapter)
            q.layer(P.layer)
            q.layer(W.layer, second=True)
            for t in trials:
                step(t["ids"], start=True)
                d = extract(q)
                a = coords(d)
                curves = [r.trajectory(v)["state"].tolist() for r, v in zip((P, W), d, strict=True)]
                if max(abs(a[j] - curves[j][-1]) for j in (0, 1)) > 0.001:
                    raise ValueError("existing state replay failed")
                j = t["port"]
                reply = answer(query(q, j))
                t[variant] = dict(
                    pw=a,
                    curves=curves,
                    ids=reply,
                    expected=bits(a) == t["goal"],
                    port_ok=reply == [TOKENS[j][key(t["goal"])[j]], EOS],
                )
                if variant == "combined":
                    orig = t["original"]
                    t["preserved"] = bits(a) == bits(orig["pw"])
                    t["unchanged"] = reply == orig["ids"]
                    t["drift"] = abs(np.subtract(a, orig["pw"])).tolist()
                    t["peak_drift"] = np.abs(np.subtract(curves, orig["curves"])).max(axis=1).tolist()
            print(arm, variant, passes, round(time.monotonic() - start, 2), flush=True)
        q.layer(reg.layer)
        q.layer(-1, second=True)
        question = q.template_ids(ASK + chat(ASK).split(ASK)[1])
        saved = {}
        for t in trials:
            i = t["index"]
            ids = tuple(t["ids"])
            step(ids, start=True)
            d = q.dump()
            if i < 4:
                q.save(i)
                saved[i] = d["new_state"]
            a = reg.read(d["new_state"])
            trace = reg.trajectory(d)
            if abs(a - trace["state"][-1]) > 0.001:
                raise ValueError("alarm replay failed")
            pos = int(np.flatnonzero(labels(q, ids, False))[-1])
            first = float(trace["state"][pos])
            held = bool(np.all((trace["state"][pos:] >= 5) == bool(t["alarm"])))
            token = int(step(question)[1].argmax())
            response = q.dump()
            after = reg.read(response["new_state"])
            reply = [token, None if token == EOS else int(step([token])[1].argmax())]
            t.update(
                state=a,
                verb=pos,
                post_write=first,
                after=after,
                held=held,
                answer=reply,
                curve=trace["state"].tolist(),
                residual=trace["residual"].tolist(),
                read_response=float(trace["read"][-1]),
                question_response=float(reg.trajectory(response)["read"][-1]),
                ok=bool((a >= 5) == (after >= 5) == bool(t["alarm"]) and reply == [tokens[t["alarm"]], EOS]),
            )
            print(arm, i, round(a, 4), reply, t["ok"], t["preserved"], t["drift"], flush=True)
        for pair in frozen["pairs"]:
            for i, j in (pair, pair[::-1]):
                q.restore(i)
                value = trials[j]["state"]
                q.patch(reg.head, reg.value, reg.key, value)
                token = int(step(question)[1].argmax())
                d = q.dump()
                wanted = saved[i].copy().reshape(32, 128, 128)
                wanted[reg.head, reg.value, reg.key] = value
                if not np.array_equal(wanted.ravel(), d["state_predelta"]):
                    raise ValueError("patch affected another coordinate")
                reply = [token, None if token == EOS else int(step([token])[1].argmax())]
                after = reg.read(d["new_state"])
                bit = trials[j]["alarm"]
                ok = (
                    trials[i]["ok"]
                    and (value >= 5) == (after >= 5) == bool(bit)
                    and reply == [tokens[bit], EOS]
                )
                swaps.append(dict(recipient=i, donor=j, value=value, after=after, answer=reply, ok=ok))
    cli = time.monotonic()
    outputs = stock(arm)
    duration = time.monotonic() - start
    for filename, data in [("trials.jsonl", trials), ("swaps.jsonl", swaps)]:
        with (folder / filename).open("x") as f:
            for r in data:
                print(json.dumps(r), file=f)
    write(folder / "stock.json", outputs)
    summary = dict(
        behavior=score(t["ok"] for t in trials),
        long=score(t["held"] for t in trials if t["n"]),
        preservation=score(t["preserved"] for t in trials),
        outputs_unchanged=score(t["unchanged"] for t in trials),
        swap=score(t["ok"] for t in swaps),
        stock=score(t["ok"] for t in outputs),
        drift=np.max([t["drift"] for t in trials], 0).tolist(),
        peak_drift=np.max([t["peak_drift"] for t in trials], 0).tolist(),
        seconds=duration,
        stock_seconds=start + duration - cli,
        passes=passes,
        tokens=total,
        stock_processes=len(outputs),
        adapter=frozen["adapter"],
        artifacts={
            name: digest(folder / name)
            for name in ("trials.jsonl", "swaps.jsonl", "stock.json", "frozen.json")
        },
    )
    for variant in ("original", "combined"):
        summary[variant] = dict(
            state=score(t[variant]["expected"] for t in trials),
            port=score(t[variant]["port_ok"] for t in trials),
        )
    limit = read(ROOT / "request.json")["accept"]
    checks = dict(
        synthesis=built["adapter"] == frozen["adapter"] and built["baseline"] == frozen["baseline"],
        behavior=summary["behavior"]["k"] >= limit["min_reads"],
        causal=summary["swap"]["k"] >= limit["min_swaps"],
        preservation=summary["preservation"]["k"] >= limit["min_joint_preserved"]
        and summary["outputs_unchanged"]["k"] >= limit["min_existing_answers_unchanged"]
        and max(summary["peak_drift"]) <= limit["max_drift_existing"],
        retention=summary["long"]["k"] >= limit["min_long_retained"],
        stock=summary["stock"]["k"] >= limit["min_stock"],
    )
    summary["checks"] = checks
    write(folder / "verification.json", summary)
    result = verify_allocation(
        graph, alloc, adapter=frozen["adapter"], report=digest(folder / "verification.json"), checks=checks
    )
    write(folder / "decision.json", asdict(result))
    print(arm, result.status, summary, flush=True)


if __name__ == "__main__":
    arm, task = sys.argv[1:]
    if task == "freeze":
        write(ROOT / arm / "frozen.json", manifest(arm))
    elif task == "verify":
        evaluate(arm)
    elif task == "stock":
        print(json.dumps(stock(arm)))
