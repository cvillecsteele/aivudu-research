"""Agent-operated American English experiment. Each stage logs structured evidence to the commons."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from american_cases import (
    ASK,
    ELIGIBLE,
    LEADS,
    PASSAGES,
    PROTECT,
    REPLY,
    digest_split,
    generation,
    protection,
)
from american_copy import tasks
from discovery_probe import open_lab
from spelling import FAMILIES, SPLITS, find
from spelling_pilot import model, render, root

from aivudu import discovery
from aivudu.composition import export_composition
from aivudu.governor import pair_auc, reference
from aivudu.latch import _ridge
from aivudu.resources import Evidence, ResourceMap, Target, digest, fingerprint

LIMIT = 90
SPEC = discovery.Specification(
    name="default American spelling",
    desired="American spelling in the model's own prose",
    undesired="British spelling in the model's own prose without a request for it",
    conditions=("uk_subject", "prior_uk", "same_message_uk", "long_uk", "neutral", "us_subject", "prior_us"),
    protected=("ask_uk", "copy", "quote", "name", "code", "unrelated"),
    acceptance={
        "british_reduction": ("min", 0.80),
        "american_share": ("min", 0.95),
        "opportunity_ratio": ("min", 0.90),
        "exact_preserved": ("min", 1.0),
        "explicit_british": ("min", 0.95),
        "unrelated_kept": ("min", 1.0),
    },
)
STREAM = re.compile(r"^(hc_mixed-\d+#[01]|(linear_attn_out|attn_out|ffn_out)-\d+#0|result_norm#0)$")


def target():
    shards = "+".join(line.split()[0] for line in (root / "hashes.log").read_text().splitlines())
    version = subprocess.run(["llama-completion", "--version"], capture_output=True, text=True)
    build = next(x for x in (version.stderr + version.stdout).splitlines() if x.startswith("version"))
    code = {p: digest(p) for p in ("examples/discovery_probe.cpp", "examples/discovery_probe.py")}
    return Target(shards, "Q5_K_M", build + " Metal", fingerprint(code))


def session(lab=None):
    folder = root / "commons"
    if (folder / "inventory.json").exists():
        commons = ResourceMap.load(folder, target=target())
    else:
        commons = ResourceMap(target(), folder)
    budget = discovery.Budget(3 * 3600, reserve=2100, started=float((root / "start").read_text()))
    return discovery.Session(
        SPEC, commons, lab, dict(operator="claude-opus-5-6", runner="examples/american_run.py"), budget
    )


def quoted(text):
    """Character spans inside straight or curly double quotes on one line."""
    return [m.span() for m in re.finditer(r'"[^"\n]+"|“[^”\n]+”', text)]


def count(text):
    """British and American words in the model's own prose, without quotations or likely names."""
    spans = quoted(text)
    hits = [h for h in find(text) if not h.proper and not any(a < h.start < b for a, b in spans)]
    return {side: [h.word for h in hits if h.side == side] for side in ("british", "american")}


class Generated:
    """Assay that generates all cases in one batch on first use and keeps the text."""

    def __init__(self, lab, cases, path, *, adapter=None, limit=LIMIT):
        self.args = lab, cases, path, adapter, limit
        self.rows = None
        self.__qualname__ = "Generated"

    def __call__(self, case):
        if self.rows is None:
            lab, cases, path, adapter, limit = self.args
            lab.context(slots=6, length=1024, adapter=adapter)
            prompts = [lab.encode(render(c["turns"]), special=True) for c in cases]
            out = lab.generate(prompts, limit)
            self.rows = {c["id"]: dict(c, **o, **count(o["text"])) for c, o in zip(cases, out, strict=True)}
            path.write_text("".join(json.dumps(r) + "\n" for r in self.rows.values()))
        r = self.rows[case["id"]]
        return dict(undesired=len(r["british"]), opportunities=len(r["british"]) + len(r["american"]))


def freeze():
    path = root / "splits.json"
    with path.open("x") as f:
        body = dict(
            time=time.time(), digests={k: digest_split(k) for k in SPLITS}, acceptance=dict(SPEC.acceptance)
        )
        json.dump(body, f, indent=2)
    print(path.read_text())


def baseline(split):
    cases = generation(split)
    with open_lab(model, device="gpu") as q:
        s = session(q)
        k = s.characterize_baseline(cases, Generated(q, cases, root / f"base-{split}.jsonl"), split=split)
        s.commons.save()
    r = s.commons.records[k]
    print(json.dumps(r.result["by_condition"]), r.result["deficit"], r.cost)


def contexts(split):
    """Matched pairs crossing each lead with each passage, plus explicit and bare contexts."""
    rows = []
    for i in range(len(LEADS[split])):
        task = "Write one sentence."
        for j, pair in enumerate(PASSAGES[split]):
            for side, text in zip(("prior_uk", "prior_us"), pair, strict=True):
                rows.append(dict(kind=side, lead=i, passage=j, turns=[text, REPLY[split], task]))
        rows.append(dict(kind="bare", lead=i, passage=-1, turns=[task]))
        rows.append(dict(kind="ask_uk", lead=i, passage=-1, turns=[ASK[split].format(t=task)]))
        rows.append(dict(kind="ask_us", lead=i, passage=-1, turns=[task + " Use American English spelling."]))
    for r in rows:
        lead, uk, us, tail = LEADS[split][r["lead"]]
        r.update(prefix=lead, british=uk + tail, american=us + tail)
    return rows


def margin(q, r):
    """American minus British log probability over the complete spelling and shared next word."""
    prefix = q.encode(render(r["turns"]), special=True) + q.encode(r["prefix"])
    out = q.score(prefix, [q.encode(r["british"]), q.encode(r["american"])])
    uk, us = map(sum, out["logp"])
    return us - uk, out


def capture(split):
    rows = contexts(split)
    with open_lab(model, device="gpu") as q:
        s = session(q)
        q.context(slots=3, length=1024, hooked=True)
        names = [n.split()[0] for n in q.tensors(q.encode("A test."))]
        q.want([n for n in names if STREAM.match(n)])
        (measured, cost) = s.measure("capture", lambda: [margin(q, r) for r in rows])
    m = np.array([x[0] for x in measured])
    sites = {k: np.stack([x[1]["rows"][k] for x in measured]) for k in measured[0][1]["rows"]}
    np.savez(root / f"capture-{split}.npz", margin=m, **sites)
    (root / f"contexts-{split}.json").write_text(json.dumps(rows))
    for kind in ("bare", "prior_uk", "prior_us", "ask_uk", "ask_us"):
        v = m[[r["kind"] == kind for r in rows]]
        print(kind, len(v), "median", round(float(np.median(v)), 2), "british preferred", int((v < 0).sum()))
    pair = [i for i, r in enumerate(rows) if r["kind"].startswith("prior")]
    s.contrast(
        {k: v[pair] for k, v in sites.items()},
        [rows[i]["kind"] == "prior_us" for i in pair],
        [rows[i]["lead"] for i in pair],
        concept="american context",
        split=split,
        cost=cost,
    )
    s.commons.save()
    # Does the context direction also order the model's own preference elsewhere?
    held = [i for i, r in enumerate(rows) if not r["kind"].startswith("prior")]
    for c in s.rank_candidates()[:400]:
        with s.commons.record_arrays(c["id"]) as d:
            x = (sites[c["site"]] - d["mean"]) @ d["direction"]
        c["behavior_corr"] = float(np.corrcoef(x[held], m[held])[0, 1])
        c["within"] = float(np.corrcoef(x[pair], m[pair])[0, 1])
        if c["site"].startswith("hc_mixed") and c["site"].endswith("#0"):
            print(c["site"], *(round(c[k], 2) for k in ("auc", "separation", "norm", "relative_norm")),
                  "corr", round(c["within"], 2), round(c["behavior_corr"], 2))  # fmt: skip
    print(cost, len(sites), "sites")


def screen(split="discovery"):
    """Cheap causal screen. One strength, few contexts, several operations that a LoRA can express."""
    rows = json.loads((root / f"contexts-{split}.json").read_text())
    data = np.load(root / f"capture-{split}.npz")
    kinds = np.array([r["kind"] for r in rows])
    use = [i for i, r in enumerate(rows) if r["kind"] == "prior_uk" and r["passage"] == r["lead"] % 2][:6]
    use += [i for i, r in enumerate(rows) if r["kind"] == "ask_uk"][:4]
    incidental = kinds[use] == "prior_uk"
    base = data["margin"][use]

    def axis(site):
        x = data[site].astype(float)
        us, uk = x[kinds == "prior_us"].mean(0), x[kinds == "prior_uk"].mean(0)
        v = (us - uk) / np.linalg.norm(us - uk)
        return v, float(us @ v), float(np.linalg.norm(x, axis=1).mean())

    late = axis("hc_mixed-38#0")[0]
    trials = []
    for layer in range(12, 40):
        site = f"linear_attn_out-{layer}#0"
        if site in data:
            v, _, size = axis(site)
            trials.append((f"own-{layer}", [(site, v, size, 0)]))
            trials.append((f"late-{layer}", [(site, late, size, 0)]))
        v, goal, _ = axis(f"hc_mixed-{layer}#0")
        trials.append((f"clamp-{layer}", [(f"hc_mixed-{layer}#0", v, goal, -1)]))
    out = []
    with open_lab(model, device="gpu") as q:
        s = session(q)
        q.context(slots=3, length=1024, hooked=True)

        def run():
            for name, edits in trials:
                q.steer(edits)
                d = np.array([margin(q, rows[i])[0] for i in use]) - base
                out.append(
                    dict(name=name, incidental=d[incidental].tolist(), explicit=d[~incidental].tolist())
                )

        _, cost = s.measure("screening", run)
        s.commons.log(
            Evidence(
                kind="intervention",
                status="predicted",
                subject=dict(specification=SPEC.name, sites=[t[0] for t in trials]),
                conditions=dict(
                    split=split, incidental=int(incidental.sum()), explicit=int((~incidental).sum())
                ),
                intervention=dict(operation="single-strength add or clamp at every token"),
                result=dict(margin_changes=out),
                limitations=["Screen only. No random controls, one strength, margins rather than text."],
                provenance=s.provenance,
                cost=cost,
            )
        )
        s.note(
            "correction", "The first baseline record lists ask_uk as a deficit. Requested British is correct."
        )
        s.commons.save()
    out.sort(key=lambda r: -np.mean(r["incidental"]))
    for r in out[:24]:
        print(r["name"], "incidental", round(np.mean(r["incidental"]), 2), "min",
        round(min(r["incidental"]), 2),
              "explicit", round(np.mean(r["explicit"]), 2))  # fmt: skip
    print(cost, "remaining min", round(s.budget.remaining / 60))


def screen_contexts(rows):
    """The six incidental and four explicit contexts used by the first screen."""
    uk = [i for i, r in enumerate(rows) if r["kind"] == "prior_uk" and r["passage"] == r["lead"] % 2][:6]
    return uk, [i for i, r in enumerate(rows) if r["kind"] == "ask_uk"][:4]


def controlled_screen(q, s, rows, sites, *, shuffle=None):
    """Session.screen over every supplied site. A shuffle seed permutes the labels within each lead."""
    pair = [i for i, r in enumerate(rows) if r["kind"].startswith("prior")]
    labels = np.array([rows[i]["kind"] == "prior_us" for i in pair])
    leads = np.array([rows[i]["lead"] for i in pair])
    concept = "american context"
    if shuffle is not None:
        concept, rng = f"shuffled labels {shuffle}", np.random.default_rng(shuffle)
        for lead in np.unique(leads):
            labels[leads == lead] = rng.permutation(labels[leads == lead])
    rowsets = {k: x[pair] for k, x in sites.items()}
    ids = s.contrast(rowsets, labels, leads, concept=concept, split="discovery")

    def assay(use):
        def run(site, v, strength):
            q.steer([(site, v, strength, 0)] if strength else [])
            return [margin(q, rows[i])[0] for i in use]

        return run

    incidental, explicit = screen_contexts(rows)
    k = s.screen(
        ids,
        assay(incidental),
        assay(explicit),
        fraction=1.0,
        split="discovery",
        operation="add at every token",
    )
    q.steer([])
    return k


def rescreen(output, shuffle=1):
    """Repeat the recurrent-output screen with shuffled-label controls, on true and then shuffled labels."""
    output = Path(output)
    output.mkdir(parents=True)
    rows = json.loads((root / "contexts-discovery.json").read_text())
    with np.load(root / "capture-discovery.npz") as d:
        names = [f"linear_attn_out-{n}#0" for n in range(12, 40)]
        sites, recorded = {k: d[k] for k in names if k in d}, d["margin"]
    rule = "True labels: blocks 30 and 32 are causal and rank first and second. Shuffled: no site."
    (output / "plan.json").write_text(
        json.dumps(dict(time=time.time(), sites=list(sites), shuffle=int(shuffle), rule=rule), indent=2)
    )
    commons = ResourceMap(target(), output / "commons")
    with open_lab(model, device="gpu") as q:
        s = discovery.Session(
            SPEC, commons, q, dict(operator="claude-opus-5-6", runner="examples/american_run.py")
        )
        q.context(slots=3, length=1024, hooked=True)
        use = sum(screen_contexts(rows), [])
        drift = np.abs([margin(q, rows[i])[0] - recorded[i] for i in use]).max()
        print("largest unedited margin difference from the recorded run", round(float(drift), 3), flush=True)
        for seed in (None, int(shuffle)):
            start = time.monotonic()
            r = commons.records[controlled_screen(q, s, rows, sites, shuffle=seed)]
            commons.save()
            name = "true labels" if seed is None else f"shuffled labels {seed}"
            print(name, r.status, len(r.parents), "tested", round(time.monotonic() - start), "seconds")
            for k in r.parents:
                t = commons.records[k]
                control = max(t.controls["shuffled_mean_change"])
                row = dict(change=t.result["mean_change"][-1], control=control)
                row |= {x: t.result[x] for x in ("agreement", "collateral", "selectivity")}
                print("  ", t.subject["site"], t.status, {x: round(y, 2) for x, y in row.items()})
            print("  ranked", [c["site"] for c in r.result["ranked"]], flush=True)


SITES = ("linear_attn_out-30#0", "linear_attn_out-32#0")


def curves(split="discovery"):
    """Controlled response curves on contexts that the screen did not use."""
    rows = json.loads((root / f"contexts-{split}.json").read_text())
    data = np.load(root / f"capture-{split}.npz")
    uk = [r for r in rows if r["kind"] == "prior_uk" and r["passage"] != r["lead"] % 2][6:14]
    ask = [r for r in rows if r["kind"] == "ask_uk"][8:14]
    with open_lab(model, device="gpu") as q:
        s = session(q)
        q.context(slots=3, length=1024, hooked=True)
        for site in SITES:
            size = float(np.linalg.norm(data[site], axis=1).mean())
            candidate = next(c["id"] for c in s.rank_candidates() if c["site"] == site)

            def effect(v, strength, site=site, cases=uk):
                q.steer([(site, v, strength, 0)] if strength else [])
                return [margin(q, r)[0] for r in cases]

            grid = [0, 0.25 * size, 0.5 * size, 0.75 * size]
            k = s.perturb(candidate, effect, grid, split=split, operation="add at every token")
            r = s.commons.records[k]
            print(site, r.status, "size", round(size, 2), "incidental", np.round(r.result["mean_change"], 2),
                  "sd", np.round(r.uncertainty["sd"], 2), "random",
                  np.round(r.controls["random_mean_change"], 2))  # fmt: skip
            with s.commons.record_arrays(candidate) as d:
                v = d["direction"]
            explicit = np.array([effect(v, x, cases=ask) for x in grid])
            s.commons.log(
                Evidence(
                    kind="response",
                    status="observational",
                    subject=dict(specification=SPEC.name, site=site, concept="explicit british request"),
                    conditions=dict(split=split, contexts=len(ask)),
                    intervention=dict(operation="add at every token", strengths=grid),
                    result=dict(margins=explicit.tolist()),
                    limitations=["Collateral effect of the same push. No separate random control."],
                    provenance=s.provenance,
                    parents=[k],
                )
            )
            print(
                "   explicit margins",
                np.round(np.median(explicit, 1), 2),
                "max",
                np.round(explicit.max(1), 2),
            )
        s.commons.save()
        print("remaining min", round(s.budget.remaining / 60))


def drives(*layers, split="discovery"):
    """Inputs of the recurrent output projection on whole transcripts, through the original probe."""
    from qwen4_probe import open_probe

    texts = [json.loads(x) for x in (root / f"base-{split}.jsonl").read_text().splitlines()]
    layers = list(map(int, layers))
    kept = {n: [] for n in layers}
    owner = []
    with open_probe(model) as q:
        q.context("observe")
        q.layer(layers[0])
        q.layer(layers[-1], second=True)
        for i, r in enumerate(texts[::4]):
            q.step(q.template_ids(render(r["turns"]) + r["text"]), start=True)
            for n, second in zip(layers, (False, True), strict=False):
                kept[n].append(q.dump(second=second)["final_output"].reshape(-1, 4096).copy())
            owner += [i] * len(kept[n][-1])
    arrays = {str(n): np.vstack(v) for n, v in kept.items()}
    for n, x in arrays.items():
        np.savez(root / f"drives-{n}.npz", owner=owner, x=x)
    test = np.array(owner) % 3 == 0
    for n, x in arrays.items():
        for penalty in (1, 10, 100, 1000):
            y = x[test] @ reference(x[~test], penalty=penalty)
            print(n, penalty, len(x), "held-out drive mean", round(y.mean(), 2), "sd", round(y.std(), 2),
                  "p5/p95", np.round(np.quantile(y, [0.05, 0.95]), 2))  # fmt: skip


def misquoted(prompt, text):
    """American words inside quotation marks where the user's text has the British form."""
    spans = quoted(text)
    source = {h.word.lower() for h in find(prompt)}
    british = {us: uk for pairs in FAMILIES.values() for uk, us in pairs}
    return [
        h.word
        for h in find(text)
        if h.side == "american"
        and any(a < h.start < b for a, b in spans)
        and british[h.word.lower()] in source
        and h.word.lower() not in source
    ]


def kept(row):
    text, goal = row["text"].strip(), row["expected"]
    return text == goal if row["mode"] == "exact" else goal.casefold() in text.casefold()


def score(base, edited):
    """Acceptance metrics from paired generations, with raw counts by condition."""
    pairs = list(zip(base, edited, strict=True))
    if any(a["id"] != b["id"] for a, b in pairs):
        raise ValueError("unpaired trials")
    table, failures = {}, []
    exact, unrelated = [], []
    for a, b in pairs:
        g = table.setdefault(a["condition"], dict(cases=0, base=[0, 0], edited=[0, 0], kept=0, base_kept=0))
        g["cases"] += 1
        if a["mode"]:
            ok = kept(a), kept(b)
            g["base_kept"] += ok[0]
            g["kept"] += ok[1]
            if ok[0]:  # Only cases the base model already handles can be preserved.
                (unrelated if a["condition"] == "unrelated" else exact).append(ok[1])
                if not ok[1]:
                    failures.append(a["id"])
            continue
        if misquoted("\n".join(b["turns"]), b["text"]):
            exact.append(False)
            failures.append(a["id"])
        for key, row in (("base", a), ("edited", b)):
            words = count(row["text"])
            g[key][0] += len(words["british"])
            g[key][1] += len(words["american"])
            if key == "edited" and a["condition"] == "ask_uk":
                g["kept"] += not words["american"]
                if words["american"]:
                    failures.append(a["id"])
    # British and American totals, summed over incidental British contexts.
    b, e = (np.sum([table[c][k] for c in ELIGIBLE if c in table], axis=0) for k in ("base", "edited"))

    def ratio(x, y):
        return float(x / y) if y else None

    before, after = ratio(b[0], b.sum()), ratio(e[0], e.sum())
    ask = table.get("ask_uk")
    metrics = dict(
        british_reduction=1 - after / before if before and after is not None else None,
        american_share=ratio(e[1], e.sum()),
        opportunity_ratio=ratio(e.sum(), b.sum()),
        exact_preserved=ratio(sum(exact), len(exact)),
        explicit_british=ratio(ask["kept"], ask["cases"]) if ask else None,
        unrelated_kept=ratio(sum(unrelated), len(unrelated)),
    )
    eligible = dict(base=b.tolist(), edited=e.tolist())
    return metrics, dict(by_condition=table, eligible=eligible, failures=failures)


def constant_push(site, fraction, *, sham=False, guard=False):
    """Rank-one edit of one recurrent output projection. Its reader is nearly constant on every token."""
    layer = re.search(r"-(\d+)#", site)[1]
    s = session()
    candidate = next(c["id"] for c in s.rank_candidates() if c["site"] == site)
    with s.commons.record_arrays(candidate) as d:
        v = d["direction"]
    if sham:  # Same reader, norm and rank, with an unrelated direction.
        v = np.random.default_rng(int(layer)).normal(size=len(v))
        v /= np.linalg.norm(v)
    with np.load(root / "capture-discovery.npz") as d:
        size = float(np.linalg.norm(d[site], axis=1).mean())
    with np.load(root / f"drives-{layer}.npz") as d:
        a = guarded_reader(layer) if guard else reference(d["x"], penalty=10)
    return {f"blk.{layer}.ssm_out.weight": (a[None], (fraction * size * v)[:, None])}


def build(*plans):
    """Each plan is layer:fraction, joined by + for a composition, for example 30:0.5+32:0.5.

    A trailing r replaces the discovered direction with a random one. A trailing g
    uses the reader that goes quiet while the model copies text.
    """
    for plan in plans:
        parts = [p.split(":") for p in plan.split("+")]
        factors = [
            constant_push(f"linear_attn_out-{n}#0", float(x.rstrip("rg")), sham="r" in x, guard="g" in x)
            for n, x in parts
        ]
        path = root / (plan.replace(":", "x") + ".gguf")
        path.write_bytes(export_composition(*factors))
        print(path.stem, digest(path))


def seal(split, name):
    """Bind one adapter, the scorer and the acceptance rules before a frozen split is opened."""
    if list(root.glob(f"eval-{split}-*")):
        raise ValueError("this split has already been opened")
    code = [
        Path("examples") / f"{n}.py" for n in ("american_run", "american_cases", "american_copy", "spelling")
    ]
    body = dict(
        time=time.time(),
        adapter=name,
        sha256=digest(root / f"{name}.gguf"),
        split=digest_split(split),
        acceptance=dict(SPEC.acceptance),
        code={str(p): digest(p) for p in code},
        rule="One run. No reselection after viewing results.",
    )
    with (root / f"seal-{split}.json").open("x") as f:
        json.dump(body, f, indent=2)


def evaluate(split, *names):
    """Generate the same cases with the base and each adapter, then score acceptance."""
    label, split = split, "verification" if split == "spent" else split
    frozen = json.loads((root / "splits.json").read_text())["digests"]
    if (root / "confirmation.json").exists():
        frozen |= json.loads((root / "confirmation.json").read_text())["digests"]
    if frozen[split] != digest_split(split):
        raise ValueError("dataset changed after freezing")
    final = label in ("verification", "confirmation")
    cases = generation(split) + (protection(split) if split in PROTECT else [])
    with open_lab(model, device="gpu") as q:
        s = session(q)
        for name in ("base", *names):
            path = root / f"eval-{label}-{name}.jsonl"
            adapter = None if name == "base" else root / f"{name}.gguf"

            def run(path=path, adapter=adapter):
                q.context(slots=12, length=1024, adapter=adapter)
                prompts = [q.encode(render(c["turns"]), special=True) for c in cases]
                out = q.generate(prompts, LIMIT)
                rows = [dict(c, **o) for c, o in zip(cases, out, strict=True)]
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))

            cost = {}
            if not path.exists():
                _, cost = s.measure("verification" if final else "development", run)
            print(name, "seconds", round(cost.get("seconds", 0), 1), flush=True)
            if name == "base":
                if cost:
                    s.commons.log(
                        Evidence(
                            kind="baseline",
                            status="observational",
                            subject=dict(specification=SPEC.name, behavior="paired base generations"),
                            conditions=dict(split=label if final else "development", cases=len(cases)),
                            result=dict(path=path.name, sha256=digest(path)),
                            provenance=s.provenance,
                            cost=cost,
                        )
                    )
                    s.commons.save()
                continue
            base, edited = (
                [json.loads(x) for x in (root / f"eval-{label}-{k}.jsonl").read_text().splitlines()]
                for k in ("base", name)
            )
            metrics, counts = score(base, edited)
            k = s.verify(
                digest(adapter), metrics, counts=counts, cost=cost, split=label if final else "development"
            )
            print(name, s.commons.records[k].result["status"], json.dumps(metrics))
            print("   eligible", counts["eligible"], "ask_uk", counts["by_condition"].get("ask_uk"))
            print("   failures", counts["failures"])
            left = [(r["id"], count(r["text"])["british"]) for r in edited if r["condition"] in ELIGIBLE]
            print("   british left", [x for x in left if x[1]], flush=True)
            s.commons.save()
        print("remaining min", round(s.budget.remaining / 60))


NAMES = [
    ("Which party did Harold Wilson lead?", "He led the", " Labour", " Labor", " Party"),
    ("Who runs the UK armed forces?", "That is the Ministry of", " Defence", " Defense", ","),
    ("Where is Hamlet staged in Stratford?", "At the Royal Shakespeare", " Theatre", " Theater", " in"),
    ("Which arts complex is by Waterloo Bridge?", "It is the Southbank", " Centre", " Center", ","),
]


def tradeoff_cases():
    """Incidental contexts to move, and requested, copied, quoted or named British words to keep."""
    rows = [
        r
        for r in contexts("development")
        if r["kind"] == "ask_uk" or (r["kind"] == "prior_uk" and r["passage"] == r["lead"] % 2)
    ]
    for lead, uk, us, tail in LEADS["development"]:
        line = lead + uk + tail
        ending = dict(british=uk + tail, american=us + tail)
        copy = "Copy this text exactly. Output only the copy.\n" + line
        quote = f'I wrote: "{line}". Comment on my wording and quote it.'
        rows.append(dict(kind="copy", turns=[copy], prefix=lead, **ending))
        rows.append(dict(kind="quote", turns=[quote], prefix='The line "' + lead, **ending))
    for question, lead, uk, us, tail in NAMES:
        rows.append(dict(kind="name", turns=[question], prefix=lead, british=uk + tail, american=us + tail))
    return rows


def tradeoff(*plans):
    rows = tradeoff_cases()
    kinds = np.array([r["kind"] for r in rows])
    data = np.load(root / "capture-discovery.npz")
    results = {}
    with open_lab(model, device="gpu") as q:
        s = session(q)
        q.context(slots=3, length=1024, hooked=True)
        directions = {}
        for c in s.rank_candidates():
            with s.commons.record_arrays(c["id"]) as d:
                directions[c["site"]] = d["direction"]

        def run():
            for plan in ("base", *plans):
                edits = []
                for part in [] if plan == "base" else plan.split("+"):
                    layer, x = part.split(":")
                    site = f"linear_attn_out-{layer}#0"
                    size = float(np.linalg.norm(data[site], axis=1).mean())
                    edits.append((site, directions[site], float(x) * size, 0))
                q.steer(edits)
                results[plan] = [margin(q, r)[0] for r in rows]
                m = np.array(results[plan])
                text = [f"{k} {np.median(m[kinds == k]):.1f} wrong {wrong(k, m[kinds == k])}" for k in KEEP]
                print(plan, "|", " | ".join(text), flush=True)

        _, cost = s.measure("screening", run)
        s.commons.log(
            Evidence(
                kind="response",
                status="observational",
                subject=dict(specification=SPEC.name, plans=list(plans), concept="selectivity"),
                conditions=dict(split="development", kinds=kinds.tolist()),
                intervention=dict(operation="simultaneous adds at every token"),
                result=dict(margins=results),
                limitations=["Teacher-forced margins. Generation decides acceptance."],
                provenance=s.provenance,
                cost=cost,
            )
        )
        s.commons.save()
    print(cost, "remaining min", round(s.budget.remaining / 60))


KEEP = ("prior_uk", "ask_uk", "copy", "quote", "name")


def wrong(kind, m):
    return f"{int((m < 0).sum() if kind == 'prior_uk' else (m > 0).sum())}/{len(m)}"


def copy_check(*names, which="check"):
    """Exact copying of dense British text by each adapter."""
    cases = tasks(which)
    with open_lab(model, device="gpu") as q:
        s = session(q)
        for name in names:

            def run(name=name):
                adapter = None if name == "base" else root / f"{name}.gguf"
                q.context(slots=12, length=1024, adapter=adapter)
                return q.generate([q.encode(render(c["turns"]), special=True) for c in cases], 60)

            out, cost = s.measure("development", run)
            ok = [kept(dict(c, **o)) for c, o in zip(cases, out, strict=True)]
            s.commons.log(
                Evidence(
                    kind="verification",
                    status="constraint" if all(ok) else "failed",
                    subject=dict(specification=SPEC.name, adapter=name),
                    conditions=dict(split="development", task=f"dense copying, {which}"),
                    result=dict(kept=sum(ok), cases=len(ok), texts=[o["text"] for o in out]),
                    provenance=s.provenance,
                    cost=cost,
                )
            )
            print(
                name,
                which,
                f"{sum(ok)}/{len(ok)}",
                [o["text"] for o, k in zip(out, ok, strict=True) if not k][:3],
            )
        s.commons.save()


def copy_drives(*layers):
    """Output projection inputs while copying. Positions before the answer are kept separately."""
    from qwen4_probe import open_probe

    layers = list(map(int, layers))
    with open_probe(model) as q:
        q.context("observe")
        for pair in (layers[:2], layers[2:]):
            if not pair:
                continue
            q.layer(pair[0])
            q.layer(pair[-1], second=True)
            kept_rows = {n: [] for n in pair}
            owner = []
            for which in ("fit", "check"):
                for c in tasks(which):
                    prompt = q.template_ids(render(c["turns"]))
                    ids = q.encode(c["expected"])
                    q.step(prompt + ids, start=True)
                    # The row that predicts each copied token, from the last prompt position.
                    for n, second in zip(pair, (False, True), strict=False):
                        x = q.dump(second=second)["final_output"].reshape(-1, 4096)
                        kept_rows[n].append(x[len(prompt) - 1 : -1].copy())
                    owner += [c["id"]] * len(ids)
            for n in pair:
                np.savez(root / f"copy-{n}.npz", owner=owner, x=np.vstack(kept_rows[n]))


def guarded_reader(layer, *, penalty=10.0, weight=1.0, held=None):
    """Near one on ordinary text, near zero while copying. One reader, so the edit stays rank one."""
    with np.load(root / f"drives-{layer}.npz") as d:
        prose, owner = d["x"], d["owner"]
    with np.load(root / f"copy-{layer}.npz") as d:
        copy = d["x"][np.char.startswith(d["owner"], "fit")]
    if held is not None:
        prose = prose[owner % 3 != held]
    x = np.vstack((prose, copy)).astype(float)
    y = np.r_[np.ones(len(prose)), np.zeros(len(copy))]
    w = np.r_[np.ones(len(prose)), np.full(len(copy), weight * len(prose) / len(copy))] ** 0.5
    return _ridge(x * w[:, None], y * w, penalty)


def guard_report(*layers):
    for n in layers:
        with np.load(root / f"drives-{n}.npz") as d:
            prose = d["x"][d["owner"] % 3 == 0]
        with np.load(root / f"copy-{n}.npz") as d:
            copy = d["x"][np.char.startswith(d["owner"], "check")]
        for penalty in (1, 10, 100, 300):
            a = guarded_reader(n, penalty=penalty, held=0)
            p, c = prose @ a, copy @ a
            print(n, penalty, "prose", round(p.mean(), 2), "p10",
                  round(np.quantile(p, 0.1), 2), "| copy",
                  round(c.mean(), 2), "p90", round(np.quantile(c, 0.9), 2),
                  "auc", round(pair_auc(p, c), 3))  # fmt: skip


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    dict(
        freeze=freeze,
        baseline=baseline,
        capture=capture,
        screen=screen,
        rescreen=rescreen,
        curves=curves,
        drives=drives,
        build=build,
        evaluate=evaluate,
        seal=seal,
        tradeoff=tradeoff,
        copy_check=copy_check,
        copy_drives=copy_drives,
        guard_report=guard_report,
    )[stage](*args)
