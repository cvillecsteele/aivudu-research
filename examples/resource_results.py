"""Publish the measured installation separately from the pre-allocation inventory."""

from dataclasses import asdict, replace

import numpy as np
from compose_build import DIRECTION
from compose_interlock import plans
from compose_report import score
from resource_inventory import ROOT, read, rows, write
from resource_synthesis import choose

from aivudu.resource_discovery import distribution
from aivudu.resources import RegisterRequirements, digest, verify_allocation, verify_path


def summarize_arm(folder):
    discovery, build, checks, decision = [
        read(folder / (key + ".json")) for key in ("discovery", "build", "verification", "decision")
    ]
    for filename, sha in checks["artifacts"].items():
        if digest(folder / filename) != sha:
            raise ValueError("changed evidence")
    if digest(folder / "alarm.gguf") != checks["adapter"] or digest(folder / "fit.npz") != build["fit"]:
        raise ValueError("changed build")
    return dict(
        discovery=discovery,
        construction_s=build["seconds"],
        construction_passes=build["forward_passes"],
        verification_s=checks["seconds"],
        verification_passes=checks["passes"],
        stock_processes=checks["stock_processes"],
        attempts=1,
        failed_allocations=int(decision["status"] != "verified"),
        total_passes=discovery["passes"] + build["forward_passes"] + checks["passes"],
        total_s=discovery["seconds"] + build["seconds"] + checks["seconds"],
        status=decision["status"],
        adapter=checks["adapter"],
        resource=decision["chosen"],
        outputs=checks["behavior"],
        swaps=checks["swap"],
        preservation=checks["preservation"],
        stock=checks["stock"],
        agent_calls_in_workflow=0,
    )


def publish():
    arms = {name: summarize_arm(ROOT / name) for name in ("cold", "warm")}
    folder = ROOT / "warm"
    graph, allocation = choose("warm")
    g = graph.export(ROOT / "inventory")
    old = allocation.requirements["adapter"]
    installed = graph.installations[old]
    retained = installed["registers"]
    tests = read(folder / "verification.json")
    adapter = tests["adapter"]
    evidence = ["warm/verification.json", "warm/trials.jsonl", "warm/swaps.jsonl", "warm/stock.json"]
    result = verify_allocation(
        g, allocation, adapter=adapter, report=digest(folder / "verification.json"), checks=tests["checks"]
    )
    selected = allocation.chosen
    data = rows(folder / "trials.jsonl")
    measured = dict(
        retention={"64": tests["long"]},
        preservation=tests["preservation"],
        state=score(t["held"] for t in data),
        exact=tests["behavior"],
        swap=tests["swap"],
        failures=[t["index"] for t in data if not t["ok"]],
        residual=distribution([x for t in data for x in t["residual"]]),
        by_bit={
            str(b): {
                field: distribution([t[field] for t in data if t["alarm"] == b])
                for field in ("post_write", "state", "question_response", "after")
            }
            for b in (0, 1)
        },
        before_after=[
            dict(index=t["index"], at_verb=t["post_write"], after=t["state"]) for t in data if t["n"] == 64
        ],
    )
    registers = {**retained, "alarm": selected}
    config = g.installations[adapter]
    config.update(
        registers=registers,
        baseline=old,
        measurements={selected: measured},
        evidence=evidence,
        rank=6,
        loss_by_resource={selected: 1 - tests["outputs_unchanged"]["k"] / len(data)},
    )
    for j, name in enumerate(("P", "W")):
        g.record(
            selected,
            retained[name],
            "interference",
            adapter=adapter,
            evidence=evidence,
            metrics=dict(
                endpoint=distribution([t["drift"][j] for t in data]),
                peaks=distribution([t["peak_drift"][j] for t in data]),
                preserved=score(t["unchanged"] for t in data if t["port"] == j),
            ),
        )
    # The independent and single-latch outcomes have different denominators.
    # Carry over only explicitly attributed observations, scoped to their own hashes.
    for prior in g.installations.values():
        if "installed_tests" in prior:
            stats = prior["installed_tests"]
            prior["measurements"] = {
                retained["W"]: dict(
                    retention={n: stats[n] for n in ("64", "256", "1024")},
                    preservation=stats["preserve"],
                    swap=stats["swap"],
                )
            }
        if "retention" in prior:
            prior["measurements"] = {
                k: dict(
                    retention={n: report["individual"][j] for n, report in prior["retention"].items()},
                    preservation=prior["native"]["preserved"],
                    limits="Cumulative at 64 and 256, 1024 alone. Both state and read required.",
                )
                for j, k in enumerate((retained["P"], retained["W"]))
            }
    source_plan, target_plan = plans(True)
    components = {"P": source_plan, "W": target_plan}
    for name, reg in retained.items():
        config["measurements"][reg] = dict(
            preservation=score(t["unchanged"] for t in data if t["port"] == ("PW".index(name))),
            limits="Exact response compared to clean F on four histories. No independent endurance test.",
        )
    writers = {}
    for name, identity in registers.items():
        reg = g.nodes[identity].register
        for kind in ("reader", "writer"):
            arrays = {}
            if name == "alarm":
                with np.load(folder / "fit.npz") as d:
                    arrays = (
                        {"detectors": d["readers"]} if kind == "reader" else {"direction": d["direction"]}
                    )
            elif name in components and kind == "reader":
                arrays = {"detectors": components[name].readers}
            op = g.add(
                kind,
                dict(register=identity, layer=reg.layer, component="GDN", operation=kind),
                adapter=adapter,
                mechanisms=["qwen4-lora"],
                dimension=4,
                evidence=evidence,
                arrays=arrays,
                metrics=dict(projections=g.nodes[identity].metrics["projections"]),
            )
            g.record(op, identity, "dependency", adapter=adapter, metrics=dict(role=kind), evidence=evidence)
            if kind == "writer":
                writers[name] = op
    config["writers"] = writers
    for h in (old, adapter):
        source = retained["P"]
        route = g.add(
            "relay",
            dict(
                layer=g.nodes[source].register.layer,
                component="ssm_out",
                channel=g.nodes[source].register.channel,
            ),
            adapter=h,
            dimension=1,
            mechanisms=["qwen4-lora"],
            arrays={"direction": DIRECTION},
            evidence=["examples/compose_build.py", "examples/compose_interlock.py"],
            limitations=["Seeded residual direction. Intermediate transformations are not isolated."],
        )
        g.record(
            route,
            source,
            "dependency",
            adapter=h,
            metrics=dict(role="gated input"),
            evidence=["examples/compose_interlock.py"],
        )
        g.record(
            g.installations[h]["writers"]["W"],
            route,
            "dependency",
            adapter=h,
            metrics=dict(role="opening query"),
            evidence=["examples/compose_interlock.py"],
        )
    for identity, node in g.nodes.items():
        if node.kind == "register":
            for writer in writers.values():
                g.discover_paths(identity, writer, adapter=adapter)
    transfer = read(ROOT / "transfer.json")
    if transfer["adapter"] != adapter or transfer["previous"] != old:
        raise ValueError("different transfer configuration")
    path = verify_path(
        g,
        retained["P"],
        writers["W"],
        adapter=adapter,
        pairs=transfer["pairs"],
        evidence=["transfer.json"],
        controls={"matched_intact": len(transfer["pairs"])},
        condition=transfer["condition"],
    )
    # Ask for a stronger path guarantee to the same destination before assuming the candidate can send.
    required = replace(RegisterRequirements(**allocation.requirements), evidence="causal")
    unavailable = graph.available(required, retained.values())
    write(ROOT / "unavailable.json", asdict(unavailable))
    write(
        ROOT / "comparison.json",
        dict(
            arms=arms,
            request=read(ROOT / "request.json"),
            identical_build=arms["cold"]["adapter"] == arms["warm"]["adapter"],
            identical_trajectories=digest(folder / "trials.jsonl") == digest(ROOT / "cold/trials.jsonl"),
            warm_prerequisite=dict(
                collection=read(ROOT / "observations/collection.json")["seconds"],
                characterization=read(ROOT / "map/ranking.json")["seconds"],
            ),
            note="Two builds. Timers exclude hashing the base, launching Python and reporting. "
            "Both read archived workshop traces. No agent invoked by the scripts.",
        ),
    )
    g.save()
    write(
        ROOT / "summary.json",
        dict(
            target=asdict(g.target),
            registers=registers,
            resource=selected,
            native=g.inspect(selected),
            installed=measured,
            verification=tests,
            decision=result.status,
            interlock_transfer=asdict(path),
            alarm_to_permit=g.review(selected, adapter=adapter, destination=writers["P"]),
            rank=read(ROOT / "map/ranking.json")["ranks"],
            rejections=len(allocation.rejected),
            feasible=allocation.feasible,
            causal_request=unavailable.status,
            resources=len(g.nodes),
            edges=len(g.edges),
            sha256=digest(ROOT / "inventory/inventory.json"),
        ),
    )


if __name__ == "__main__":
    publish()
