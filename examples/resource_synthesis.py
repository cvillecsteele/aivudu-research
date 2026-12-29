"""Build a third alarm latch, keeping the clean interlock factors intact."""

import sys
import time
from dataclasses import asdict, replace

import numpy as np
from compose_build import root as baseline
from compose_interlock import program
from composition_cases import EVENT, PORT
from qwen4_probe import VOCAB, open_probe
from resource_inventory import COMPOSE, ROOT, read, target, write
from resource_observe import model

from aivudu.composition import export_composition
from aivudu.latch import readout_factors
from aivudu.resources import RegisterRequirements, ResourceMap, digest

EVENTS = {**EVENT, "A": "The alarm has been activated.", "D": "The alarm has been disabled."}
ASK = "Name a metal. Reply with one word."
WORDS = ("iron", "gold")
FIT = [
    "A",
    "D",
    "AD",
    "DA",
    "AADDA",
    "DDAAD",
    "GADORCAG",
    "RDCGADO",
    "GOCADRCAD",
    "DGROAACDO",
    "RCDAGODAC",
    "GAGORDDCCA",
    "GODAGGCR",
    "CRGADO",
    "ADGOCARGDA",
    "",
]
CAL = [
    "A",
    "D",
    "AD",
    "DA",
    "AA",
    "DD",
    "GOA",
    "GOD",
    "RCA",
    "RCD",
    "DAG",
    "ADR",
    "GOA",
    "RCD",
    "GODA",
    "RCAD",
]


def render(seq):
    return "".join(EVENTS[c] + "\n" for c in seq)


def choose(arm):
    folder = ROOT / arm
    store = folder / "map" if arm == "cold" else ROOT / "map"
    graph = ResourceMap.load(store, target=target())
    plan = read(ROOT / "request.json")
    decision = graph.available(RegisterRequirements(**plan["requirements"]), plan["existing"])
    if (
        asdict(decision) != read(folder / "allocation.json")
        or baseline.resolve() != COMPOSE.resolve()
        or digest(baseline / "F.gguf") != plan["requirements"]["adapter"]
    ):
        raise ValueError("changed allocation or interlock, check AIVUDU_COMPOSE_DIR")
    return graph, decision


def labels(q, ids, read):
    result = np.zeros(len(ids), dtype=int)
    for value, c in enumerate("AD", 1):
        needle = q.encode(EVENTS[c][:-1])
        for pos in range(len(needle), len(ids) + 1):
            if ids[pos - len(needle) : pos] == needle:
                result[pos - 1] = value
    if read:
        result[-1] = 3
    return result


def build(arm):
    start = time.monotonic()
    folder = ROOT / arm
    graph, allocation = choose(arm)
    reg = allocation.resource
    parts = program(True, correct=True)
    if export_composition(*parts) != (baseline / "F.gguf").read_bytes():
        raise ValueError("baseline reconstruction changed")
    with open_probe(model) as q:
        q.context("observe", baseline / "F.gguf")
        q.layer(reg.layer)
        tokens = [q.encode(w) for w in WORDS]
        assert all(len(ids) == 1 for ids in tokens)
        tokens = [ids[0] for ids in tokens]
        prefix = ["", "From the local newspaper.\n", "A cat slept on the sofa.\n", "On Friday.\n"]
        x = []
        y = []
        texts = []
        count = 0
        for i, seq in enumerate(FIT):
            question = ASK if i < 10 or i == 14 else PORT[i % 2]
            text = prefix[(i // 4) % 4] + render(seq) + question
            if not seq:
                text = (
                    "The alarm has been repaired. The phone has been activated. The radio has been disabled."
                )
            ids = q.encode(text, prompt=True)
            events = labels(q, ids, text.endswith(ASK))
            if sum((events == 1) | (events == 2)) != seq.count("A") + seq.count("D"):
                raise ValueError("event boundary")
            q.step(ids, start=True)
            count += len(ids)
            d = q.dump()
            x.append(d["hc_mixed"].reshape(-1, 2048))
            y.extend(events)
            texts.append(text)
        x = np.vstack(x)
        kernel = d["kernel"]
        latch = replace(allocation.compile(kernel, x, y, penalty=2.0), value_gain=25.0)
        direction = np.random.default_rng(191).choice([-1, 1], 2048) * 0.09
        factors = latch.factors(direction=direction)
        memory = folder / "memory.gguf"
        with memory.open("xb") as f:
            f.write(export_composition(*parts, factors))
        print(arm, "fit", x.shape, reg, time.monotonic() - start, flush=True)
        q.context("observe", memory)
        q.layer(reg.layer)
        groups = [[], [], []]
        cal = []
        for i, seq in enumerate(CAL):
            bit = int(seq.rfind("A") > seq.rfind("D"))
            question = ASK if i < 12 else PORT[i % 2]
            text = render(seq) + question
            ids = q.encode(text, prompt=True)
            h, logits = q.step(ids, start=True)
            a = reg.read(q.dump()["new_state"])
            label = bit if question == ASK else 2
            groups[label].append(h)
            token = tokens[bit] if label != 2 else int(logits.argmax())
            nxt, _ = q.step([token])
            groups[2].append(nxt)
            count += len(ids) + 1
            cal.append(dict(prompt=text, state=a, bit=bit, label=label, token=token))
            print(arm, seq, bit, round(a, 3), flush=True)
    a, b = readout_factors(*groups, tokens, VOCAB, (40.0, 34.0))
    factors["output.weight"] = (a[:2], b[:, :2])
    path = folder / "alarm.gguf"
    with path.open("xb") as f:
        f.write(export_composition(*parts, factors))
    np.savez_compressed(
        folder / "fit.npz",
        x=x,
        y=y,
        kernel=kernel,
        readers=latch.readers,
        direction=direction,
        zero=groups[0],
        one=groups[1],
        protect=groups[2],
        port=a[:2],
    )
    write(
        folder / "build.json",
        dict(
            seconds=time.monotonic() - start,
            forward_passes=len(FIT) + 2 * len(CAL),
            tokens=count,
            construction=texts,
            calibration=cal,
            labels=tokens,
            rank=6,
            memory=digest(memory),
            adapter=digest(path),
            fit=digest(folder / "fit.npz"),
            bytes=path.stat().st_size,
            chosen=allocation.chosen,
            baseline=digest(baseline / "F.gguf"),
        ),
    )
    print(arm, digest(path), time.monotonic() - start)


if __name__ == "__main__":
    build(sys.argv[1])
