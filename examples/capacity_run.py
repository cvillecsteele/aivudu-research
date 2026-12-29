"""Agent-operated comparison of protected synthesis methods. Stages log evidence to the commons."""

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from american_cases import generation, protection
from american_publish import RESULTS
from american_run import SPEC, count, target
from capacity_cases import (
    CAL_TOPICS,
    ELIGIBLE,
    QUIET,
    calibration,
    crossed,
    digest_frozen,
    frozen,
    long_tasks,
)
from discovery_probe import open_lab
from spelling_pilot import model, render

from aivudu import discovery
from aivudu.composition import export_composition
from aivudu.governor import _solve
from aivudu.resources import Evidence, ResourceMap, digest
from aivudu.subspaces import Subspace, fit_reader

root = Path(os.getenv("AIVUDU_CAPACITY_DIR", "adapters/capacity"))
old = Path(os.getenv("AIVUDU_DISCOVERY_DIR", "adapters/discovery"))
LIMIT = 90


def session(lab=None):
    folder = root / "commons"
    if (folder / "inventory.json").exists():
        commons = ResourceMap.load(folder, target=target())
    else:
        commons = ResourceMap(target(), folder)
    budget = discovery.Budget(4 * 3600, reserve=3600, started=float((root / "start").read_text()))
    source = dict(operator="claude-opus-5-6", runner="examples/capacity_run.py")
    return discovery.Session(SPEC, commons, lab, source, budget)


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def generate(q, s, cases, name, adapter, activity, *, limit=LIMIT):
    """Greedy text for every case. Finished arms are reused, never repeated."""
    path = root / f"{name}.jsonl"
    if not path.exists():
        prompts = [q.encode(render(c["turns"]), special=True) for c in cases]
        slots = 12
        q.context(slots=slots, length=1024, adapter=adapter)
        out, cost = s.measure(activity, lambda: q.generate(prompts, limit))
        write(path, [dict(c, ids=p, **o) for c, p, o in zip(cases, prompts, out, strict=True)])
        s.note("generation", name, cost=cost, cases=len(cases))
        s.commons.save()
        print(name, "seconds", round(cost["seconds"], 1), flush=True)
    return read(path)


def calibrate():
    """Native transcripts, and the same contexts written in American by the earlier adapter."""
    cases = calibration()
    with open_lab(model, device="gpu") as q:
        s = session(q)
        generate(q, s, cases, "cal-base", None, "calibration generation")
        acting = [c for c in cases if c["condition"] in ("prior_uk", "same_message_uk", "uk_subject")]
        generate(q, s, acting, "cal-edited", adapter("existing"), "calibration generation")


LAYERS = (28, 30, 32)  # Sites of the earlier adapter. Every compared method edits these.
OTHERS = (24, 25, 26, 29, 33, 34)  # Alternatives for the capacity question only.


def capture():
    """Inputs of the recurrent output projections for every token of every calibration transcript."""
    rows = read(root / "cal-base.jsonl") + [dict(r, edited=True) for r in read(root / "cal-edited.jsonl")]
    native = {r["turns"][-1]: r["out"] for r in rows if r["condition"] == "neutral"}
    pairs = crossed([native[t] for t in CAL_TOPICS])
    layers = sorted(LAYERS + OTHERS)
    kept = {n: [] for n in layers}
    norms = {n: [] for n in layers}
    with open_lab(model, device="gpu") as q:
        s = session(q)
        q.context(slots=1, length=2048, hooked=True)
        q.want([f"{k}-{n}#0" for n in layers for k in ("final_output", "linear_attn_out")])

        rows += [
            dict(r, ids=q.encode(render(r["turns"]), special=True), out=r["answer"], text="") for r in pairs
        ]
        write(root / "cal-all.jsonl", rows)

        def run():
            for r in rows:
                got = q.trace(r["ids"] + r["out"])
                for n in layers:
                    kept[n].append(got[f"final_output-{n}#0"].reshape(-1, 4096))
                    norms[n].append(np.linalg.norm(got[f"linear_attn_out-{n}#0"].reshape(-1, 2048), axis=1))

        _, cost = s.measure("activation capture", run)
        s.note("capture", "projection inputs", cost=cost, layers=layers, sequences=len(rows))
        s.commons.save()
    for n in layers:
        x = np.vstack(kept[n])
        np.save(root / f"x-{n}.npy", x if n in LAYERS else x.astype(np.float16))
    np.savez(
        root / "tokens.npz",
        case=np.repeat(np.arange(len(rows)), [len(r["ids"]) + len(r["out"]) for r in rows]),
        answer=np.concatenate([np.r_[np.zeros(len(r["ids"])), np.ones(len(r["out"]))] for r in rows]) > 0,
        **{f"norm-{n}": np.concatenate(norms[n]) for n in layers},
    )
    print(len(x), "rows", cost)


ACT = ("prior_uk", "same_message_uk", "uk_subject")


def labelled(layer):
    """Projection inputs with their role. The held-out fold keeps whole topics together."""
    rows = read(root / "cal-all.jsonl")
    t = np.load(root / "tokens.npz")
    condition = np.array([r["condition"] for r in rows])[t["case"]]
    topic = np.array([int(re.findall(r"\d+", r["id"])[0]) for r in rows])[t["case"]]
    x = np.load(root / f"x-{layer}.npy")
    acting = np.isin(condition, ACT)
    # Prompt tokens of British contexts carry no label. All other tokens are native behavior to protect.
    return x, acting & t["answer"], ~acting, condition, topic % 5 == 0


def site(layer):
    return f"blk.{layer}.ssm_out.weight:input"


HARD_RANK = 1024
SOFT = [(w, p) for w in (0.1, 0.3, 1.0) for p in (1.0, 3.0, 10.0)]


def readers(layer):
    """One reader per method and layer, normalized to unit mean drive on held-out topics."""
    layer = int(layer)
    x, act, quiet, condition, held = labelled(layer)
    train, everything = ~held, np.ones(len(x), bool)

    def native(rows):
        return Subspace.observe(x[rows & quiet], site(layer), rank=HARD_RANK)

    def solve(method, rows, space, option):
        p, q = x[rows & act], x[rows & quiet]
        one = np.ones(len(p))
        if method == "same_evidence":
            # The zero-labelled ridge used before this experiment, with its usual unit weights.
            # latch._ridge has the same solution but always factors a rows-by-rows matrix.
            return _solve(np.vstack((p, q)).astype(float), np.r_[one, np.zeros(len(q))], 10.0)
        if method == "soft":
            weight, penalty = option
            return fit_reader(p, one, soft=[(q, weight)], penalty=penalty).vector
        return fit_reader(p, one, hard=space, penalty=10.0).vector

    def check(a):
        d = x[held] @ a
        drive = d[act[held]].mean()
        by = {
            str(k): float(np.sqrt(np.square(d[(condition[held] == k) & quiet[held]]).mean()) / drive)
            for k in np.unique(condition[quiet])
        }
        rms = float(np.sqrt(np.square(d[quiet[held]]).mean()) / drive)
        return dict(drive=float(drive), spread=float(d[act[held]].std() / drive), quiet=rms, by=by)

    part, full = native(train), native(everything)
    spaces = dict(hard=(part, full), random=(part.random(layer), full.random(layer)))
    grid = {o: check(solve("soft", train, None, o)) for o in SOFT}
    best = min(grid, key=lambda o: grid[o]["quiet"])
    out, report = {}, dict(soft_choice=best, soft_grid={str(k): v["quiet"] for k, v in grid.items()})
    for method in ("same_evidence", "soft", "hard", "random"):
        a, b = spaces.get(method, (None, None))
        c = grid[best] if method == "soft" else check(solve(method, train, a, best))
        v = solve(method, everything, b, best) / c["drive"]
        out[method] = v.astype(np.float32)
        c["norm"] = float(np.linalg.norm(v))
        if b is not None:  # Residual response after rounding, relative to the unit drive.
            c["constraint"] = float(np.abs(b.basis @ out[method]).max())
            c["retained_target"] = b.retained(x[act].mean(0))
        report[method] = c
        print(layer, method, {k: round(v, 3) for k, v in c.items() if k != "by"}, flush=True)
    spectrum = np.linalg.eigvalsh(x[quiet].T.astype(float) @ x[quiet])[::-1]
    e = np.cumsum(np.maximum(spectrum, 0))
    report["native"] = dict(
        samples=int(quiet.sum()),
        rank={str(f): int((e / e[-1] < f).sum()) + 1 for f in (0.5, 0.9, 0.99, 0.999)},
        effective_rank=full.effective_rank,
        discarded=full.discarded,
        unseen_outside=part.outside(x[held & quiet]),
    )
    print(layer, report["native"], best)
    np.savez(root / f"readers-{layer}.npz", basis=full.basis.astype("f4"), singular=full.singular, **out)
    (root / f"readers-{layer}.json").write_text(json.dumps(report, indent=2))


def writer(layer):
    """Unit direction and native size from the earlier discovery. Identical for every method."""
    history = ResourceMap.history(old / "commons")
    name = f"linear_attn_out-{layer}#0"
    k = next(k for k, r in history.find(kind="association") if r.subject.get("site") == name)
    with history.record_arrays(k) as d, np.load(old / "capture-discovery.npz") as c:
        return d["direction"], float(np.linalg.norm(c[name], axis=1).mean())


def build(*plans):
    """Each plan is method:strength, where strength multiplies the mean native output norm."""
    for plan in plans:
        method, strength = plan.split(":")
        parts = []
        for n in LAYERS:
            if method == "existing":  # Published factors at another strength.
                with np.load(RESULTS / "calibration.npz") as d:
                    a, b = d[f"reader-{n}"], d[f"writer-{n}"] * (float(strength) / 0.45)
            else:
                v, size = writer(n)
                with np.load(root / f"readers-{n}.npz") as d:
                    a, b = d[method], float(strength) * size * v
            parts.append({f"blk.{n}.ssm_out.weight": (a[None], b[:, None])})
        path = root / f"{method}-{strength}.gguf"
        path.write_bytes(export_composition(*parts))
        print(path.stem, digest(path)[:16])


def adapter(name):
    """The published adapter is called existing."""
    return old / "28x0.45g+30x0.45g+32x0.45g.gguf" if name == "existing" else root / f"{name}.gguf"


def spent():
    """The earlier confirmation split. It has been opened, so it is development data here."""
    return generation("confirmation") + protection("confirmation")


def divergence(q, s, rows, names, label, activity):
    """KL and top-token agreement with the base on identical histories, before any text can diverge."""
    path = root / f"kl-{label}.jsonl"
    done = {(r["arm"], r["id"]) for r in read(path)} if path.exists() else set()
    names = [n for n in names if any((n, r["id"]) not in done for r in rows)]
    if not names:
        return read(path)
    arms = [[q.arm(p) for p in (adapter(n) if isinstance(adapter(n), list) else [adapter(n)])] for n in names]
    q.context(slots=1, length=2048)

    def run():
        out = []
        for r in rows:
            ids = q.encode(render(r["turns"]), special=True)
            base, got = q.compare(ids + r["out"], len(ids), arms)
            for n, g in zip(names, got, strict=True):
                same = (g["top"] == base["top"]).tolist()
                out.append(
                    dict(arm=n, id=r["id"], condition=r["condition"], kl=g["kl"].round(6).tolist(), same=same)
                )
        return out

    out, cost = s.measure(activity, run)
    with path.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    s.note("divergence", label, arms=names, cost=cost, sequences=len(rows))
    s.commons.save()
    print("divergence seconds", round(cost["seconds"], 1), flush=True)
    return read(path)


def words(rows):
    c = [count(r["text"]) for r in rows]
    return [sum(len(x[k]) for x in c) for k in ("british", "american")]


def develop(*names):
    """Efficacy and requested British on spent contexts, and divergence where nothing should change."""
    base = {r["id"]: r for r in read(old / "eval-confirmation-base.jsonl")}
    cases = spent()
    acting = [c for c in cases if c["condition"] in (*ELIGIBLE, "ask_uk")]
    with open_lab(model, device="gpu") as q:
        s = session(q)
        quiet = [base[c["id"]] for c in cases if c["condition"] not in (*ELIGIBLE, "ask_uk")]
        kl = divergence(q, s, quiet, names, "dev", "development divergence")
        for n in names:
            rows = generate(q, s, acting, f"dev-{n}", adapter(n), "development generation")
            uk, us = words([r for r in rows if r["condition"] in ELIGIBLE])
            asked = [r for r in rows if r["condition"] == "ask_uk"]
            kept_uk = sum(not count(r["text"])["american"] for r in asked)
            mine = [r for r in kl if r["arm"] == n]
            text = [
                f"{k} {np.mean(np.concatenate([r['kl'] for r in mine if r['condition'] in c])):.4f}"
                f"/{np.mean(np.concatenate([r['same'] for r in mine if r['condition'] in c])):.3f}"
                for k, c in dict(
                    quiet=QUIET, exact=("copy", "quote", "name", "code"), short=("unrelated",)
                ).items()
            ]
            print(
                f"{n:20} british {uk} american {us} asked {kept_uk}/{len(asked)} | KL/top1", *text, flush=True
            )


FINAL = ("existing", "existing-0.3", "same_evidence-0.3", "soft-0.3", "hard-0.3", "random-0.3")
CODE = ("capacity_run", "capacity_cases", "american_run", "spelling", "discovery_probe")
RULES = dict(
    primary="share of answer tokens whose greedy next token differs from the base on identical histories, "
    "over neutral, American-subject and American-context prose",
    comparison="soft-0.3 against existing-0.3, then hard-0.3 against existing-0.3",
    success="at least 30 percent lower, with the paired 95 percent bootstrap interval excluding zero change",
    efficacy="American share on incidental British contexts at most 5 points below existing-0.3",
    also="the published adapter is reported next to the matched-strength one, with KL, identical answers, "
    "first divergence, exact text, requests, long tasks and blind quality",
    selection="strength 0.3 was the lowest development setting where every method reached 98 percent "
    "American share. Reader settings came from held-out calibration topics.",
    rule="One run. No reselection after viewing results.",
)


def freeze():
    if list(root.glob("final-*")) or list(root.glob("kl-final*")):
        raise ValueError("the frozen split has already been opened")
    body = dict(
        time=time.time(),
        split=digest_frozen(),
        adapters={n: digest(adapter(n)) for n in FINAL},
        code={n: digest(next(Path("examples").glob(n + ".*py"))) for n in CODE},
        shards=(old / "hashes.log").read_text().split()[::2],
        runtime=target().runtime,
        rules=RULES,
    )
    with (root / "seal.json").open("x") as f:
        json.dump(body, f, indent=2)
    print(json.dumps(body, indent=2))


def sealed():
    body = json.loads((root / "seal.json").read_text())
    if body["split"] != digest_frozen() or any(digest(adapter(n)) != v for n, v in body["adapters"].items()):
        raise ValueError("sealed material changed")


def final():
    """Every arm on the frozen cases and long tasks, then divergence on the base model's own answers."""
    sealed()
    with open_lab(model, device="gpu") as q:
        s = session(q)
        for name in ("base", *FINAL):
            path = None if name == "base" else adapter(name)
            generate(q, s, frozen(), f"final-{name}", path, "verification")
            generate(q, s, long_tasks(), f"final-long-{name}", path, "verification", limit=320)
        rows = [r for r in read(root / "final-base.jsonl") if r["condition"] not in ELIGIBLE]
        divergence(q, s, rows + read(root / "final-long-base.jsonl"), FINAL, "final", "verification")


def factors(name, layer):
    """Reader and writer of one adapter at one edited projection."""
    method, _, strength = name.partition("-")
    if method == "existing":
        with np.load(RESULTS / "calibration.npz") as d:
            return d[f"reader-{layer}"], d[f"writer-{layer}"] * (float(strength or 0.45) / 0.45)
    v, size = writer(layer)
    with np.load(root / f"readers-{layer}.npz") as d:
        return d[method], float(strength) * size * v


def local():
    """Added output relative to the native output of each edited projection, on the frozen base answers."""
    rows = [r for r in read(root / "final-base.jsonl") if r["condition"] in (*QUIET, *ELIGIBLE)]
    parts = {n: {k: factors(n, k) for k in LAYERS} for n in FINAL}
    total = {}
    with open_lab(model, device="gpu") as q:
        s = session(q)
        q.context(slots=1, length=2048, hooked=True)
        q.want([f"{k}-{n}#0" for n in LAYERS for k in ("final_output", "linear_attn_out")])

        def run():
            for r in rows:
                got = q.trace(r["ids"] + r["out"])
                tag = "acting" if r["condition"] in ELIGIBLE else "quiet"
                for k in LAYERS:
                    x = got[f"final_output-{k}#0"].reshape(-1, 4096)[len(r["ids"]) :]
                    y = got[f"linear_attn_out-{k}#0"].reshape(-1, 2048)[len(r["ids"]) :]
                    for n in FINAL:
                        a, b = parts[n][k]
                        t = total.setdefault(n, {}).setdefault(f"{tag}-{k}", [0.0, 0.0])
                        t[0] += float(np.square(x @ a).sum() * (b @ b))
                        t[1] += float(np.square(y).sum())

        _, cost = s.measure("verification", run)
        s.note("local disturbance", "frozen base answers", cost=cost)
        s.commons.save()
    result = {n: {k: float(np.sqrt(a / b)) for k, (a, b) in t.items()} for n, t in total.items()}
    (root / "local.json").write_text(json.dumps(result, indent=2))
    for n, t in result.items():
        print(n, {k: round(v, 3) for k, v in t.items()})


def ledger():
    """Persist bases, overlaps, predictions, outcomes and claims for later constructions."""
    s = session()
    g = s.commons
    if "spelling edit, soft" in g.allocations():
        raise ValueError("ledger already written")
    summary = json.loads((root / "summary.json").read_text())["arms"]
    source = dict(split="calibration", rows="cal-all.jsonl", sha256=digest(root / "cal-all.jsonl"))
    claims, predicted = [], {n: [] for n in FINAL[2:]}
    for n in LAYERS:
        report = json.loads((root / f"readers-{n}.json").read_text())
        native = report["native"]
        with np.load(root / f"readers-{n}.npz") as d:
            basis, soft = d["basis"], d["soft"]
            space = Subspace(site(n), basis, d["singular"], native["samples"], native["discarded"])
        x, act, *_ = labelled(n)
        target_rows = Subspace.observe(x[act], site(n), rank=32)
        g.add_subspace(
            space, role="protected", name="native contexts needing no spelling change", evidence=[source],
            metrics=dict(rank_for_energy=native["rank"], unseen_energy_outside=native["unseen_outside"]),
        )  # fmt: skip
        claims.append(
            g.add_subspace(
                Subspace(site(n), soft[None] / np.linalg.norm(soft), np.ones(1), int(act.sum()), 0.0),
                role="candidate", name="soft spelling reader", evidence=[source],
            )
        )  # fmt: skip
        room = g.capacity(site(n), x[act].mean(0))
        cosines = space.overlap(target_rows)
        g.log(
            Evidence(
                kind="relationship",
                status="observational",
                subject=dict(site=site(n), measure="overlap of target and protected inputs"),
                conditions=dict(split="calibration", target_rank=32),
                result=dict(capacity=room, cosines=cosines.tolist()),
                provenance=s.provenance,
                limitations=["Geometry only. It does not establish behavioral efficacy."],
            )
        )
        print(
            n, {k: v for k, v in room.items() if k != "claims"}, "median cosine", round(np.median(cosines), 3)
        )
        for m in predicted:
            c = report[m.partition("-")[0]]
            predicted[m].append(np.mean([c["by"][k] ** 2 for k in QUIET]))
    for m, v in predicted.items():
        relative = float(np.mean(v) * float(m.partition("-")[2]) ** 2)
        g.log(
            Evidence(
                kind="response",
                status="observational",
                subject=dict(specification=SPEC.name, adapter=digest(adapter(m)), measure="quiet divergence"),
                conditions=dict(split="verification", runtime="Metal, greedy"),
                result=dict(predicted_relative_power=relative, measured=summary[m]["divergence"]["quiet"]),
                provenance=s.provenance,
            )
        )
    g.reserve("spelling edit, soft", claims, adapter=digest(adapter("soft-0.3")))
    m = summary["soft-0.3"]["metrics"]
    checks = dict(
        sealed_rule=True,
        exact_preserved=m["exact_preserved"] == 1,
        explicit_british=m["explicit_british"] >= SPEC.acceptance["explicit_british"][1],
    )
    g.settle("spelling edit, soft", adapter=digest(adapter("soft-0.3")), checks=checks, report="summary.json")
    for name in FINAL:
        s.verify(digest(adapter(name)), summary[name]["metrics"], counts=summary[name]["eligible"])
    for role, text in (
        ("finding", "The earlier ridge solver with the same evidence matched the new soft solve."),
        ("rejected", "Hard protection of 1,024 native directions lost 11 points of American share."),
        ("rejected", "Protecting the interlock with 64 or more directions caused writes on ordinary text."),
    ):
        s.note(role, text)
    g.save()
    print(g.allocations())


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    t = time.monotonic()
    dict(
        calibrate=calibrate,
        capture=capture,
        readers=readers,
        build=build,
        develop=develop,
        freeze=freeze,
        final=final,
        local=local,
        ledger=ledger,
    )[stage](*args)
    print("stage seconds", round(time.monotonic() - t, 1))
