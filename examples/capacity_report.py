"""Score the sealed comparison, export its evidence and rebuild its adapters. Needs no model."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from american_run import count, score
from capacity_cases import ELIGIBLE, QUIET

from aivudu.composition import export_composition

FINAL = ("existing", "existing-0.3", "same_evidence-0.3", "soft-0.3", "hard-0.3", "random-0.3")
EXACT = ("copy", "quote", "name", "code")


def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def rate(rows):
    changed = np.array([len(r["same"]) - sum(r["same"]) for r in rows])
    return changed, np.array([len(r["same"]) for r in rows])


def interval(f, n, seed=0):
    """Paired bootstrap over whole cases."""
    pick = np.random.default_rng(seed).integers(0, n, (10000, n))
    return np.quantile(f(pick), [0.025, 0.975]).round(3).tolist()


def first_change(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)


def answer(row):
    """Final checkable value of a longer task. Thousands separators and markup are ignored."""
    found = re.findall(r"answer\W*(?:x\s*=\s*)?(?:largest\W*)?([\d,]+)", row["text"], re.I)
    return bool(found) and found[-1].replace(",", "") == row["expected"]


def summarize(folder):
    folder = Path(folder)
    base, long_base = read(folder / "final-base.jsonl"), read(folder / "final-long-base.jsonl")
    kl = read(folder / "kl-final.jsonl")
    out = {}

    def words(rows, pick):
        w = [count(rows[i]["text"]) for i in pick]
        return [np.array([len(x[k]) for x in w]) for k in ("british", "american")]

    acting = [i for i, r in enumerate(base) if r["condition"] in ELIGIBLE]
    for name in FINAL:
        rows, long = read(folder / f"final-{name}.jsonl"), read(folder / f"final-long-{name}.jsonl")
        metrics, counts = score(base, rows)
        uk, us = words(rows, acting)
        pairs = list(zip(base, rows, strict=True))
        mine = {r["id"]: r for r in kl if r["arm"] == name}
        divergence = {}
        for tag, group in dict(quiet=QUIET, requested=("ask_uk",), exact=EXACT, long=("long_task",)).items():
            part = [r for r in mine.values() if r["condition"] in group]
            c, n = rate(part)
            text = [
                (a, b) for a, b in [*pairs, *zip(long_base, long, strict=True)] if a["condition"] in group
            ]
            firsts = [first_change(a["out"], b["out"]) for a, b in text]
            divergence[tag] = dict(
                changed=int(c.sum()), tokens=int(n.sum()), rate=float(c.sum() / n.sum()),
                kl=float(np.concatenate([r["kl"] for r in part]).mean()),
                identical=[sum(f is None for f in firsts), len(firsts)],
                median_first=float(np.median([f for f in firsts if f is not None] or [np.nan])),
            )  # fmt: skip
        out[name] = dict(
            metrics=metrics, eligible=counts["eligible"], failures=counts["failures"],
            by_condition=counts["by_condition"], divergence=divergence,
            american95=interval(lambda i, uk=uk, us=us: us[i].sum(-1) / (uk[i] + us[i]).sum(-1), len(acting)),
            long_correct=[sum(map(answer, long)), len(long)],
            long_lost=[a["id"] for a, b in zip(long_base, long, strict=True) if answer(a) and not answer(b)],
        )  # fmt: skip
    out["base"] = dict(long_correct=[sum(map(answer, long_base)), len(long_base)])
    compare = {}
    ids = [r["id"] for r in base if r["condition"] in QUIET]
    for name in FINAL[2:]:
        for other in FINAL[:2]:
            a, b = (
                [next(r for r in kl if r["arm"] == k and r["id"] == i) for i in ids] for k in (other, name)
            )
            (ca, n), (cb, _) = rate(a), rate(b)
            ka, kb = (np.array([sum(r["kl"]) for r in x]) for x in (a, b))
            gain = out[name]["metrics"]["american_share"] - out[other]["metrics"]["american_share"]
            compare[f"{name} vs {other}"] = dict(
                reduction=float(1 - cb.sum() / ca.sum()),
                reduction95=interval(lambda i, x=ca, y=cb: 1 - y[i].sum(-1) / x[i].sum(-1), len(ids)),
                kl_reduction=float(1 - kb.sum() / ka.sum()),
                kl_reduction95=interval(lambda i, x=ka, y=kb: 1 - y[i].sum(-1) / x[i].sum(-1), len(ids)),
                cases_better=[int((cb < ca).sum()), int((cb > ca).sum())],
                american_points=100 * gain,
            )  # fmt: skip
    return dict(arms=out, comparisons=compare)


RESULTS = Path(__file__).parents[1] / "docs/capacity-results"
SOURCE = Path("adapters/capacity")


def rebuild(name):
    """A sealed adapter from saved factors. No model or network needed."""
    with np.load(RESULTS / "calibration.npz") as d:
        parts = [
            {f"blk.{n}.ssm_out.weight": (d[f"{name}/reader-{n}"][None], d[f"{name}/writer-{n}"][:, None])}
            for n in (28, 30, 32)
        ]
    return export_composition(*parts)


def publish():
    """Copy the evidence. The full bases (47 MB) stay in the local commons and are named by digest."""
    from capacity_run import factors

    RESULTS.mkdir(exist_ok=True)
    arrays = {}
    for name in FINAL:
        for n in (28, 30, 32):
            a, b = factors(name, n)
            arrays |= {f"{name}/reader-{n}": a, f"{name}/writer-{n}": b}
    np.savez_compressed(RESULTS / "calibration.npz", **{k: v.astype(np.float32) for k, v in arrays.items()})
    names = ["seal.json", "seal-second.json", "seal-reuse.json", "second.json", "second-summary.json"]
    names += ["reuse-summary.json", "local.json", "quality.json", "stock.json", "kl-final.jsonl"]
    names += ["compose-final.jsonl", *(p.name for p in SOURCE.glob("final-*.jsonl"))]
    names += [p.name for p in SOURCE.glob("readers-*.json")]
    for n in names:
        (RESULTS / n).write_bytes((SOURCE / n).read_bytes())
    for n in ("second-final", "second-reuse"):  # Only the last state of each path is needed for the tables.
        rows = [dict(r, path=r["path"][-1:]) if "path" in r else r for r in read(SOURCE / f"{n}.jsonl")]
        (RESULTS / f"{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    notes = json.loads((SOURCE / "commons/inventory.json").read_text())["installations"]["notes"]
    costs = {}
    for n in (n for group in notes.values() for n in group if n["details"].get("cost")):
        c = n["details"]["cost"]
        row = costs.setdefault(c["activity"], dict(runs=0, seconds=0, tokens=0))
        for k, v in dict(runs=1, seconds=c["seconds"], tokens=c.get("tokens", 0)).items():
            row[k] += v
    (RESULTS / "costs.json").write_text(json.dumps(costs, indent=2))
    (RESULTS / "commons.json").write_bytes((SOURCE / "commons/inventory.json").read_bytes())
    (RESULTS / "summary.json").write_text(json.dumps(summarize(RESULTS), indent=2))


def show(result):
    for name, r in result["arms"].items():
        if name != "base":
            print(name, {k: v if v is None else round(v, 3) for k, v in r["metrics"].items()})
            print(
                "  eligible",
                r["eligible"],
                "failures",
                r["failures"],
                "long",
                r["long_correct"],
                r["long_lost"],
            )
            for k, d in r["divergence"].items():
                print("  ", k, {a: round(b, 4) if isinstance(b, float) else b for a, b in d.items()})
    print("base long", result["arms"]["base"])
    for k, v in result["comparisons"].items():
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})


if __name__ == "__main__":
    if sys.argv[1] == "rebuild":
        with open(sys.argv[3], "xb") as f:
            f.write(rebuild(sys.argv[2]))
    elif sys.argv[1] == "publish":
        publish()
    else:
        show(summarize(sys.argv[1]))
