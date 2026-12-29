"""One previously unsolved allocation, identical hard constraints and budgets in both arms."""

import sys
import time
from dataclasses import asdict

from resource_inventory import ROOT, read, reconstruct, target, write
from resource_observe import collect

from aivudu.resources import RegisterRequirements, ResourceMap, digest

BUDGET = dict(
    native_passes=15,
    builds=1,
    fit_prompts=16,
    calibration_prompts=16,
    heldout=8,
    baseline_comparisons=8,
    swap_pairs=2,
    stock=2,
)
ACCEPT = dict(
    min_reads=6,
    min_joint_preserved=7,
    min_existing_answers_unchanged=7,
    min_swaps=4,
    min_long_retained=2,
    min_stock=2,
    max_drift_existing=1.5,
)


def request():
    meta = read(ROOT / "map/ranking.json")
    req = RegisterRequirements(
        min_retention=64,
        min_fraction=0.95,
        max_interference=0.02,
        max_occupancy=0.03,
        min_key_isolation=2,
        min_value_isolation=1,
        separate_layers=True,
        reachable=meta["writers"]["P"],
        adapter=meta["adapter"],
        max_rank=4,
    )
    return dict(
        requirements=asdict(req),
        existing=list(meta["installed"].values()),
        budget=BUDGET,
        accept=ACCEPT,
        scope="Alarm latch in addition to clean interlock. Rank cap applies to new memory edit.",
        order=["overlap count", "decay retention", "tap isolation", "native step RMS", "identity"],
    )


def run(arm):
    folder = ROOT / arm
    folder.mkdir()
    plan = read(ROOT / "request.json")
    start = time.monotonic()
    if arm == "cold":
        stats = collect(folder / "observations")
        graph, ranking = reconstruct(folder / "map", folder / "observations", historical=False)
        cost = dict(
            passes=stats["passes"],
            tokens=stats["tokens"],
            observation_s=stats["seconds"],
            characterization_and_index_s=ranking["seconds"],
        )
    else:
        graph = ResourceMap.load(ROOT / "map", target=target())
        cost = dict(passes=0, tokens=0, observation_s=0, characterization_and_index_s=0)
    allocation = graph.available(RegisterRequirements(**plan["requirements"]), plan["existing"])
    cost.update(
        seconds=time.monotonic() - start,
        candidates=len(allocation.feasible) + len(allocation.rejected),
        feasible=len(allocation.feasible),
        request_sha256=digest(ROOT / "request.json"),
    )
    write(folder / "allocation.json", asdict(allocation))
    write(folder / "discovery.json", cost)
    print(arm, cost, allocation.feasible[:2], flush=True)
    if not allocation.chosen:
        raise SystemExit("infeasible, see allocation.json")


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        write(ROOT / "request.json", request())
    elif sys.argv[1:] in (["cold"], ["warm"]):
        run(sys.argv[1])
    else:
        raise SystemExit("use freeze, cold or warm")
