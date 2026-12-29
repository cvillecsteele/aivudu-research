"""Reconstruct known discoveries, import the clean interlock and produce a reusable map."""

import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from latch_cases import CONSTRUCTION
from latch_collect import root as latch
from resource_observe import LAYERS, PROMPTS, ROOT

from aivudu.latch import Register
from aivudu.resource_discovery import distribution, impulse_response
from aivudu.resources import ResourceMap, Target, digest, fingerprint, overlap, verify_path

HISTORY = Path("docs/composition-results")
CLEAN = HISTORY / "clean"
COMPOSE = Path(os.getenv("AIVUDU_COMPOSE_DIR", "adapters/composition/clean"))


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def target(directory=ROOT):
    shards = [line.split()[-1] for line in (directory / "hashes.log").read_text().splitlines()]
    old = read(Path("docs/latch-results/results.json"))
    if shards != [line.split()[0] for line in old["checkpoints"]]:
        raise ValueError("wrong checkpoint shards")
    version = subprocess.check_output(["llama-completion", "--version"], stderr=subprocess.STDOUT, text=True)
    runtime = old["versions"]["llama"][0]
    if runtime not in version:
        raise ValueError("previous runtime differs")
    code = {
        p: digest(p)
        for p in map(
            Path,
            [
                "examples/gguf_probe.cpp",
                "examples/gdn_capture.h",
                "examples/qwen4_probe.py",
                "src/aivudu/latch.py",
                "src/aivudu/resource_discovery.py",
            ],
        )
    }
    return Target(
        "+".join(shards),
        "Q5_K_M",
        runtime + " CPU 8 threads",
        fingerprint({str(k): v for k, v in code.items()}),
    )


def reconstruct(folder, observations, *, historical):
    t = time.monotonic()
    graph = ResourceMap(target(), folder)
    ranking = {}
    capture = read(observations / "collection.json")
    if capture["prompts"] != PROMPTS or capture["layers"] != list(LAYERS):
        raise ValueError("wrong observation ensemble")
    for layer in LAYERS:
        if layer == 38:
            paths = [latch / f"c{i}.npz" for i in range(len(CONSTRUCTION))]
            limits = {}
        else:
            paths = [observations / f"{layer}-{i}.npz" for i in range(len(PROMPTS))]
            limits = dict(value_limit=0.035, output_limit=0.14)
        data = []
        for path in paths:
            with np.load(path) as d:
                data.append(
                    {
                        k: d[k]
                        for k in d.files
                        if k
                        in (
                            "kernel",
                            "gate",
                            "conv_output_silu",
                            "final_output",
                            "k_conv_predelta",
                            "q_conv_predelta",
                            "beta_sigmoid",
                            "state_predelta",
                            "new_state",
                        )
                    }
                )
        provenance = dict(
            ensemble="latch construction" if layer == 38 else "composition screen",
            rows_sha256=fingerprint([digest(p) for p in paths]),
        )
        ids = graph.discover(layer, data, provenance=provenance, **limits)
        ranking[layer] = [dict(id=k, **graph.nodes[k].metrics["screen"]) for k in ids]
        print(layer, len(ids), ranking[layer][0]["register"], flush=True)
    # Only now compare the blind rankings with installed locations.
    old = read(HISTORY / "summary.json")
    clean = read(CLEAN / "summary.json")
    known = {}
    for label, coords in old["addresses"].items():
        reg = Register(*coords)
        ids = [k for k, r in graph.nodes.items() if r.register == reg]
        if not ids:
            raise ValueError(f"{label} was not recovered")
        known[label] = ids[0]
    ranks = {k: graph.nodes[v].metrics["screen_rank"] for k, v in known.items()}
    adapter = digest(COMPOSE / "F.gguf")
    if adapter != read(CLEAN / "freeze.json")["hashes"]["F"]:
        raise ValueError("changed baseline")
    writers = {}
    for label, k in known.items():
        reg = graph.nodes[k].register
        for role in ("writer", "reader"):
            op = graph.add(
                role,
                dict(layer=reg.layer, component="GDN", register=k, operation=role),
                adapter=adapter,
                mechanisms=["qwen4-lora"],
                dimension=4,
                evidence=["docs/composition-results/clean/F.json"],
                metrics=dict(projections=graph.nodes[k].metrics["projections"]),
            )
            graph.record(
                op, k, "dependency", adapter=adapter, metrics=dict(role=role), evidence=["clean/F.gguf"]
            )
            if role == "writer":
                writers[label] = op
    for k in [k for k, r in graph.nodes.items() if r.kind == "register"]:
        for label, existing in known.items():
            graph.discover_paths(k, writers[label], adapter=adapter)
            risks = overlap(graph.nodes[k].register, graph.nodes[existing].register)
            if k != existing and risks:
                graph.record(
                    k,
                    existing,
                    "overlap",
                    adapter=adapter,
                    metrics=dict(risks=risks),
                    evidence=["shared Qwen4 projection geometry"],
                )
    graph.installations[adapter] = dict(registers=known, writers=writers, report=str(CLEAN / "summary.json"))
    if historical:
        history(graph, known, writers, adapter, old, clean)
    graph.save()
    result = dict(
        installed=known,
        adapter=adapter,
        writers=writers,
        ranks=ranks,
        candidates=ranking,
        seconds=time.monotonic() - t,
    )
    write(folder / "ranking.json", result)
    return graph, result


def history(g, known, writers, adapter, old, clean):
    p, w = known["P"], known["W"]
    port = writers["W"]
    manifest = read(CLEAN / "freeze.json")
    for line in (HISTORY / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        if digest(HISTORY / name) != checksum:
            raise ValueError(f"historical evidence changed: {name}")
    cases = [r for r in rows(CLEAN / "cells.jsonl") if r["op"] == "O" and r["start"] in (0, 2)]
    g.record(
        p,
        port,
        "observational",
        adapter=adapter,
        latency=0,
        metrics={str(b): distribution([r["post"][1] for r in cases if r["start"] == 2 * b]) for b in (0, 1)},
        evidence=[str(CLEAN / "cells.jsonl")],
    )
    trials = {r["name"]: r for r in rows(CLEAN / "causal.jsonl") if r["condition"] == "swap"}
    pairs = []
    for ctrl in rows(CLEAN / "matched.jsonl"):
        r = trials[ctrl["name"]]
        event = r["events"][0]
        if (
            ctrl["pre"] != r["pre"]
            or ctrl["swapped"] != r["after_open"]
            or event["event"] != "O"
            or (event["post"][1] >= 5) != (r["after_open"][1] >= 5)
        ):
            raise ValueError("mismatched intervention")
        pairs.append(
            dict(
                id=r["name"],
                pre=ctrl["pre"],
                patched=r["before_open"],
                post=ctrl["post"],
                counterfactual=r["after_open"],
                patch_checked=True,
            )
        )
    causal = verify_path(
        g,
        p,
        port,
        adapter=adapter,
        pairs=pairs,
        evidence=[str(CLEAN / f) for f in ("matched.jsonl", "causal.jsonl", "freeze.json", "distant.jsonl")],
        condition=manifest["events"]["O"],
        controls=clean["causal"],
    )
    if causal.kind != "causal":
        raise ValueError("historical pathway failed validation")
    g.installations[adapter].update(
        native=clean["native_F"], table=clean["overall"], random=clean["random_F"]
    )
    for ablation, condition in [("F-link", "link"), ("F-W-writer", "writer")]:
        disabled = manifest["hashes"][ablation]
        g.record(
            p,
            w,
            "failed_path",
            adapter=disabled,
            latency=0,
            metrics=clean["causal"][condition],
            evidence=[str(CLEAN / "causal.jsonl")],
        )
    for name in "BCDE":
        h = old["artifacts"][name]["sha256"]
        g.installations[h] = dict(
            development=old["development"][name],
            evidence=str(HISTORY / f"dev-{name}.jsonl"),
            registers={k: v for k, v in known.items() if name in "DE" or k == ("P" if name == "C" else "W")},
        )
    base = read(Path("docs/latch-results/results.json"))
    g.installations[old["artifacts"]["B"]["sha256"]]["installed_tests"] = base["statistics"]
    e = old["artifacts"]["E"]["sha256"]
    g.installations[e].update(
        native=old["native_E"], retention={n: old[f"through_{n}"] for n in (64, 256, 1024)}
    )
    g.record(
        p,
        w,
        "interference",
        adapter=e,
        metrics=old["movement"],
        evidence=[str(HISTORY / "trajectories.jsonl")],
    )
    g.record(
        p,
        w,
        "interference",
        adapter=old["artifacts"]["D"]["sha256"],
        metrics=dict(
            direct=old["development"]["D"],
            alone=old["development"]["B"],
            combined_rank=8,
            correction=old["development"]["E"],
        ),
        evidence=[str(HISTORY / f"dev-{name}.jsonl") for name in "BCDE"],
    )
    reg = g.nodes[p].register
    sibling = g.add("diagnostic", dict(**asdict(reg), offset_value=1), mechanisms=["diagnostic-patch"])
    g.record(
        sibling,
        p,
        "interference",
        adapter=adapter,
        metrics=clean["causal"]["neighbor"],
        evidence=[str(CLEAN / "causal.jsonl")],
    )
    reg = g.nodes[w].register
    alt = Register(reg.layer, reg.head, (reg.value + 1) % 128, reg.key)
    data = np.load(ROOT / "observations" / f"{reg.layer}-0.npz")
    sibling = g.add("diagnostic", asdict(alt), mechanisms=["replay"])
    g.record(
        sibling,
        w,
        "overlap",
        adapter="native",
        metrics=dict(
            risks=overlap(alt, reg),
            native=float(impulse_response(alt, data)[-1]),
            ideal_overwrite=float(impulse_response(alt, data, overwrite=(32, reg.key))[-1]),
        ),
        evidence=["native fixed drives with ideal directed overwrite at position 32"],
    )


if __name__ == "__main__":
    reconstruct(ROOT / "map", ROOT / "observations", historical=True)
