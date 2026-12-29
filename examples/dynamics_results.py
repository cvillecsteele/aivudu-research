"""Publish measurement records on a copy of the resource map, scoped by exact GGUF bytes."""

import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from dynamics_data import allocate, root
from dynamics_run import tank
from resource_inventory import read, write

from aivudu.resources import digest


def native(name):
    rows = read(root / f"native-{name}.json")
    return dict(
        greedy=sum(r["identical"] for r in rows),
        trials=len(rows),
        kl=float(np.mean([r["first"]["kl"] for r in rows])),
        max_margin_shift=max(abs(r["first"]["adapted_margin"] - r["first"]["margin"]) for r in rows),
        max_replay_kl=max(r["after"]["kl"] for r in rows),
        peak_state_movement=[
            max(abs(v - r["prefill"][j]["state"][-1]) for r in rows for v in r["native"][j]["state"])
            for j in (0, 1)
        ],
    )


def tails(name):
    rows = read(root / (name + "-decay.json"))
    h = np.array([r["half"] or np.inf for r in rows])
    median = float(np.median(h))
    return dict(
        trials=len(rows),
        within=int((abs(h - 128) <= 32).sum()),
        invalid=int(np.isinf(h).sum()),
        median=median if np.isfinite(median) else None,
        gate_median=float(np.median([r["gate_half"] for r in rows])),
        nrmse=float(np.sqrt(np.mean([r["nrmse"] ** 2 for r in rows]))),
    )


def port(name):
    records = read(root / ("port-blind.json" if name == "meter" else "balance-blind.json"))
    cli = read(root / ("stock.json" if name == "meter" else "balance-stock.json"))
    return dict(
        stock=sum(r["ok"] for r in cli),
        stock_trials=len(cli),
        swaps=sum(r["ok"] for r in records if r["patch"] is not None),
        swap_trials=sum(r["patch"] is not None for r in records),
    )


def main():
    original, a, b = allocate()
    ids = [a.chosen, b.chosen]
    graph = original.export(root / "inventory")
    hashes = {p.stem: digest(p) for p in sorted(root.glob("*.gguf"))}
    for name in ("A", "BC", "D", "balance", "port", "natural", "decay"):
        m = read(root / f"{name}-freeze.json")
        frozen = m.get("hashes", m.get("adapters", {}))
        if "hash" in m:
            frozen = {"balance" if name == "balance" else "meter": m["hash"]}
        if not all(hashes[k] == v for k, v in frozen.items()):
            raise ValueError("adapter changed since freeze")
    bc = read(root / "BC-report.json")
    band = read(root / "D-report.json")["hysteresis"]
    manifests = {
        k: digest(root / f"{k}-freeze.json") for k in ("A", "BC", "D", "balance", "port", "natural", "decay")
    }
    preservation = {n: native(n) for n in ("A0", "AB", "linked2", "D", "meter", "balance")}
    ports = {n: port(n) for n in ("balance", "meter")}
    control = {k: v["span"] for k, v in bc.items() if k not in ("linked2-source", "pulse2-source")}
    gate = read(root / "BC-freeze.json")["max_mean_control_span"]
    ordinary = {k: sum(r["ok"] for r in read(root / f"natural-{k}.json")) for k in ("linked2", "D")}
    for name, indices in [
        ("A0", [0]),
        ("A1", [1]),
        ("AB", [0, 1]),
        ("pulse2", [0, 1]),
        ("linked2", [0, 1]),
        ("D", [0, 1]),
        ("balance", [0]),
        ("meter", [0, 1]),
        ("coexist", [0, 1]),
    ]:
        key = hashes[name]
        entry = graph.installations.setdefault(key, {})
        entry.update(
            name=name,
            registers={("X", "Y")[j]: ids[j] for j in indices},
            measurements={},
            ensembles=manifests,
            occupied_layers=[tank(j).positive.layer for j in indices],
        )
        for j in indices:
            claims = dict(
                positive=asdict(tank(j).positive),
                reference=asdict(tank(j).negative),
                preservation=preservation.get(name),
                status="allocated",
            )
            if name in ("A0", "A1", "AB"):
                report = read(root / f"{name}-{j}-report.json")
                claims.update(
                    dynamics=report,
                    status="verified"
                    if all(r["status"] == "verified" for r in report.values())
                    else "failed",
                    range=tank(j).accumulator.parameters["operating_range"],
                    evidence=f"{name}-blind.json",
                )
                if name == "A0":
                    claims["replication"] = tails(name)
            if name in ports:
                claims["stock"] = ports[name]
            if name in ("D", "meter") and j == 1:
                claims.pop("reference")
            if name == "D" and j == 1:
                claims.update(status=band["status"], hysteresis=band["metrics"], evidence="D-blind.json")
            if name in ("pulse2", "linked2") and j == 1:
                claims.update(
                    status="characterized",
                    response=bc[name + "-source"],
                    control_spans=control,
                    failed_controls=[k for k, v in control.items() if v > gate],
                )
            entry["measurements"][ids[j]] = claims
        if name in ("pulse2", "linked2", "D"):
            if name == "D":
                metrics = dict(
                    condition="controlled two-sided sweep",
                    matched_pairs=20,
                    matched_zero=band["metrics"]["zero"],
                )
                refs = ["D-blind.json", "one-blind.json"]
            else:
                metrics = dict(
                    condition="checked, single rail, same token",
                    matched_pairs=20,
                    transfer=bc[name + "-source"],
                    controls=control,
                )
                refs = [name + "-source.json", "AB-source.json", "BC-report.json"]
            graph.record(*ids, "causal", adapter=key, metrics=metrics, evidence=refs, latency=0)
    graph.save()
    old = read(root / "coexist.json")
    paired = list(zip(old[:4], old[4:], strict=True))
    coexist = dict(
        matched=sum(
            a["ids"] == b["ids"] for x, y in paired for a, b in zip(x["answers"], y["answers"], strict=True)
        ),
        total=8,
        max_coordinate=max(
            abs(a - b) for x, y in paired for a, b in zip(x["before"], y["before"], strict=True)
        ),
    )
    sources = [
        *Path("src/aivudu").glob("dynamics*.py"),
        *Path("examples").glob("dynamics*.py"),
        Path("examples/run_dynamics.sh"),
        Path("examples/try_gguf.sh"),
    ]
    files = [*root.glob("*.npz"), *root.glob("*.json"), root / "inventory/inventory.json"]
    write(
        root / "summary.json",
        dict(
            target=asdict(graph.target),
            registers=ids,
            python=sys.version,
            numpy=np.__version__,
            machine=platform.machine(),
            adapters=hashes,
            ensembles=manifests,
            sources={str(p): digest(p) for p in sources},
            records={str(p.relative_to(root)): digest(p) for p in files},
            decay={k: tails(k) for k in ("A0", "unchanged-alpha")},
            controls=control,
            failed_controls=[k for k, v in control.items() if v > gate],
            natural=ordinary,
            native=preservation,
            ports=ports,
            coexist=coexist,
        ),
    )


if __name__ == "__main__":
    main()
