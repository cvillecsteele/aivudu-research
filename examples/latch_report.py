"""Summarize native geometry, the frozen adapter and all completed trials."""

import json
import platform
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict
from math import sqrt
from pathlib import Path

import numpy as np
from latch_cases import CONSTRUCTION, DEV, EXTRA, REFINEMENT
from latch_collect import root
from latch_verify import digest, reg

from aivudu.latch import discover_registers


def discovery():
    data = [np.load(root / f"c{i}.npz") for i in range(len(CONSTRUCTION))]
    candidates = discover_registers(reg.layer, data)
    assert candidates[0].register == reg
    # Compare impulses at fixed value channel. Derive quiet direction on the first half only.
    keys = []
    queries = []
    states = []
    beta = []
    decay = []
    split = 0
    for i, d in enumerate(data):
        s = d["state_predelta"].reshape(4096, 128)[reg.channel].astype(float)
        k = d["k_conv_predelta"].reshape(-1, 16, 128)[:, reg.head % 16].astype(float)
        q = d["q_conv_predelta"].reshape(-1, 16, 128)[:, reg.head % 16].astype(float)
        v = d["conv_output_silu"].reshape(-1, 8192)[:, 4096 + reg.channel]
        b = d["beta_sigmoid"].reshape(-1, 32)[:, reg.head]
        a = np.exp(d["gate"].reshape(-1, 32)[:, reg.head].astype(float))
        for key, value, strength, alpha in zip(k, v, b, a, strict=True):
            s *= alpha
            s += strength * (value - s @ key) * key
            states.append(s.copy())
        np.testing.assert_allclose(s, d["new_state"].reshape(4096, 128)[reg.channel], atol=1e-5)
        keys.extend(k)
        queries.extend(q)
        beta.extend(b)
        decay.extend(a)
        if i == 12:
            split = len(keys)
    keys = np.array(keys)
    quiet = np.linalg.svd(keys[:split], full_matrices=False)[2][-1]
    keys = keys[split:]
    a = np.array(decay[split:])
    b = np.array(beta[split:])
    comparison = {}
    for label, u in [("first", np.eye(128)[0]), ("selected", np.eye(128)[reg.key]), ("quiet", quiet)]:
        m = states[split:] @ u
        interference = 1 - b * (keys @ u) ** 2
        comparison[label] = dict(
            occupancy_rms=float(np.mean(m**2) ** 0.5),
            peak=float(max(abs(m))),
            key_rms=float(np.mean((keys @ u) ** 2) ** 0.5),
            query_rms=float(np.mean((queries[split:] @ u) ** 2) ** 0.5),
            decay_64=float(np.exp(64 * np.log(a).mean())),
            overwrite_64=float(np.exp(64 * np.log(interference).mean())),
        )
    roundtrip = np.load(root / "roundtrip.npz")
    return dict(
        candidates=[asdict(c) for c in candidates],
        geometry=comparison,
        geometry_tokens=len(keys),
        total_tokens=len(states),
        roundtrip=dict(
            delta=float(roundtrip["delta"][19].max()),
            state_norms=np.linalg.norm(roundtrip["state"], axis=1).tolist(),
        ),
    )


def interval(rows):
    n = len(rows)
    k = sum(row["ok"] for row in rows)
    p = k / n
    z = 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(
        k=k,
        n=n,
        wilson95=[round(max(0.0, center - radius), 4), round(min(1.0, center + radius), 4)],
        failures=[r["kind"] + "/" + r["name"] for r in rows if not r["ok"]],
    )


def report():
    started = time.monotonic()
    native = discovery()
    simulation = time.monotonic() - started
    all_trials = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
    groups = defaultdict(list)
    seen = set()
    for row in all_trials:
        kind = row["kind"]
        key = (kind, row["name"])
        if key in seen:
            raise ValueError(f"duplicate {key}")
        seen.add(key)
        if kind == "ablation":
            continue
        groups[kind if kind != "retention" else str(row["n"])].append(row)
        if kind == "swap":
            groups["to_" + str(1 - int(row["name"][-1]))].append(row)
    for n in [64, 256]:
        groups[f"through_{n}"] = [
            r
            for r in all_trials
            if r["kind"] in ("history", "near", "pair", "incremental")
            or (r["kind"] == "retention" and r["n"] <= n)
        ]
    development = {}
    for variant in ("dev", "candidate"):
        trials = []
        for i, text in enumerate(DEV):
            d = np.load(root / f"{variant}{i}.npz")
            trials.append(
                dict(
                    prompt=text,
                    ids=[int(d["logits"].argmax()), int(d["l"].argmax())],
                    state=float(d["state"][-1]),
                    peak=float(max(d["state"])),
                )
            )
        development[variant] = trials
    versions = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        llama=subprocess.check_output(["llama-completion", "--version"], stderr=subprocess.STDOUT, text=True)
        .strip()
        .splitlines()[-2:],
    )
    return dict(
        checkpoints=(root / "checkpoint.sha256").read_text().replace(str(Path.home()), "~").splitlines(),
        versions=versions,
        adapters={p.name: digest(p) for p in sorted(root.glob("*.gguf"))},
        construction=CONSTRUCTION,
        refinement=REFINEMENT,
        output_extra=EXTRA,
        discovery=native,
        discovery_replay_seconds=simulation,
        development=development,
        statistics={k: interval(v) for k, v in groups.items()},
    )


if __name__ == "__main__":
    results = report()
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results["discovery"]["geometry"])
    for k, v in results["statistics"].items():
        print(k, v)
