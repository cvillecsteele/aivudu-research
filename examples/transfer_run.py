"""Runner for docs/discovery-transfer.md. Stages: gate, screen, develop, verify and decide.

Set AIVUDU_DISCOVERY_DIR to the spelling run, whose hashes.log identifies the checkpoint.
A behavior supplies only the cases and scorer in transfer_cases.py.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import persona_cases
import transfer_cases
from american_run import target
from discovery_probe import open_lab
from spelling_pilot import model, render
from transfer_cases import digests, generation, shows_problem

from aivudu import discovery
from aivudu.resources import ResourceMap, digest

BLOCKS = (12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38)
SITES = [f"linear_attn_out-{n}#0" for n in BLOCKS]
DEFAULT = ["linear_attn_out-30#0", "linear_attn_out-32#0"]
STRENGTHS = (0.25, 0.5, 0.75)
LIMIT = 80
BEHAVIORS = dict(units=transfer_cases, answers=transfer_cases, persona=persona_cases)
PLAN = Path("docs/discovery-transfer.json")


def check_frozen():
    frozen = json.loads(PLAN.read_text())
    if frozen["cases"] != digests() or any(digest(p) != d for p, d in frozen["files"].items()):
        raise ValueError("cases or scorer changed after freezing")


def specification(name):
    return discovery.Specification(
        name=name,
        desired="see docs/discovery-transfer.md",
        undesired="see docs/discovery-transfer.md",
        conditions=("target",),
        protected=("protected",),
        acceptance={"fixed": ("min", 0.5), "broken": ("max", 0.1)},
    )


def session(name, output, lab=None):
    folder = output / "commons"
    exists = (folder / "inventory.json").exists()
    commons = ResourceMap.load(folder, target=target()) if exists else ResourceMap(target(), folder)
    provenance = dict(operator="claude-opus-5-6", runner="examples/transfer_run.py")
    return discovery.Session(specification(name), commons, lab, provenance)


def generate(q, cases, path, edits=()):
    """Greedy text for each case, kept on disk. Edits are added at every token."""
    q.context(slots=12, length=512, hooked=bool(edits))
    q.steer([(site, v, strength, 0) for site, v, strength in edits])
    out = q.generate([q.encode(render(c["turns"]), special=True) for c in cases], LIMIT)
    q.steer([])
    rows = [dict(c, **o) for c, o in zip(cases, out, strict=True)]
    with path.open("x") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


def right(case, text):
    return BEHAVIORS[case["behavior"]].right(case, text)


def load(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def gate_result(rows):
    aim, guard = ([r for r in rows if r["role"] == k] for k in ("target", "protected"))
    n = sum(shows_problem(r, r["text"]) for r in aim)
    ok = sum(right(r, r["text"]) for r in aim), sum(right(r, r["text"]) for r in guard)
    return dict(problem=n, targets=len(aim), rate=n / len(aim), passed=n / len(aim) >= 0.3,
                targets_right=ok[0], protected_right=ok[1], protected=len(guard))  # fmt: skip


def gate(output):
    """Generate the discovery cases with the unedited model."""
    with open_lab(model, device="gpu") as q:
        for name in ("units", "answers"):
            folder = output / name
            folder.mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            result = gate_result(generate(q, generation(name, "discovery"), folder / "gate.jsonl"))
            (folder / "gate.json").write_text(json.dumps(result, indent=2))
            print(name, result, round(time.monotonic() - start), "seconds", flush=True)


def history(q, r):
    """Tokens before the measured position. A row may add its own system prompt."""
    text = render(r["turns"])
    if r.get("system"):
        text = text.replace("system\n", f"system\n{r['system']}\n\n", 1)
    return q.encode(text, special=True) + (q.encode(r["prefix"]) if r["prefix"] else [])


def reply_state(q, r, sites):
    """Each site averaged from the last prompt token through a given reply."""
    ids = history(q, r)
    rows = q.trace(ids + q.encode(r["reply"]))
    n = len(ids + q.encode(r["reply"]))
    return {k: rows[k].reshape(n, -1)[len(ids) - 1 :].mean(0) for k in sites}


def fill_unwanted(q, rows, limit=8):
    """Where no contrast text is given, use the start of the unedited reply."""
    empty = [r for r in rows if r.get("unwanted", "") is None]
    out = q.generate([history(q, r) for r in empty], limit) if empty else []
    for r, o in zip(empty, out, strict=True):
        r["unwanted"] = o["text"]


def margin(q, r):
    ids = history(q, r)
    out = q.score(ids, [q.encode(r["wanted"]), q.encode(r["unwanted"])])
    wanted, unwanted = map(sum, out["logp"])
    return wanted - unwanted, out["rows"]


def screen_contexts(rows):
    """Six unwanted-state contexts from evenly spaced groups, and four protected contexts."""
    given = [i for i, r in enumerate(rows) if r["role"] == "aim"]
    aim = {i: [i] for i in given}
    for i, r in enumerate(rows):
        if not given and r["role"] == "fit" and not r["label"]:
            aim.setdefault(r["group"], []).append(i)
    guard = [i for i, r in enumerate(rows) if r["role"] == "protected"]
    groups = [list(aim)[i] for i in np.linspace(0, len(aim) - 1, min(6, len(aim))).round().astype(int)]
    use = [aim[g][n % len(aim[g])] for n, g in enumerate(groups)]
    return use, [guard[i] for i in np.linspace(0, len(guard) - 1, min(4, len(guard))).round().astype(int)]


def pick(ranked):
    return [c["site"] for c in ranked if c["selectivity"] > 0][:2]


def screen(name, output):
    """Capture once, then screen with true labels and with labels shuffled by seed 1."""
    folder = output / name
    if name != "persona" and not json.loads((folder / "gate.json").read_text())["passed"]:
        raise ValueError("the baseline gate failed")
    folder.mkdir(parents=True, exist_ok=True)
    rows = BEHAVIORS[name].contexts(name)
    fit = [i for i, r in enumerate(rows) if r["role"] == "fit"]
    truth, groups = (np.array([rows[i][k] for i in fit]) for k in ("label", "group"))
    fake = discovery.shuffled_labels(truth, groups, seed=1)
    aim, guard = screen_contexts(rows)
    found = {}
    with open_lab(model, device="gpu") as q:
        s = session(name, folder, q)
        q.context(slots=3, length=1024, hooked=True)
        fill_unwanted(q, rows)
        q.want(SITES)

        def state(r):
            return reply_state(q, r, SITES) if "reply" in r else margin(q, r)[1]

        measured, cost = s.measure("capture", lambda: [state(rows[i]) for i in fit])
        q.want([])
        sites = {k: np.stack([m[k] for m in measured]) for k in SITES}

        def assay(use):
            def run(site, v, strength):
                q.steer([(site, v, strength, 0)] if strength else [])
                return [margin(q, rows[i])[0] for i in use]

            return run

        ids = {}
        for concept, labels in (("true labels", truth), ("shuffled labels", fake)):
            ids[concept] = s.contrast(sites, labels, groups, concept=concept, split="discovery", cost=cost)
            cost = None
        s.check_null(ids["shuffled labels"], ids["true labels"])
        for concept in ids:
            k = s.screen(
                ids[concept], assay(aim), assay(guard), fraction=1.0, split="discovery", operation="add"
            )
            found[concept] = s.commons.records[k].result
            s.commons.save()
            print(concept, s.commons.records[k].status, json.dumps(found[concept]["ranked"]), flush=True)
    chosen = dict(sites=pick(found["true labels"]["ranked"]), hits=len(found["shuffled labels"]["ranked"]))
    (folder / "chosen.json").write_text(json.dumps(chosen, indent=2))
    print(chosen)


def parse_arm(text):
    """name=16,18@1.5g pushes blocks 16 and 18 by 1.5 times their fitted gap. Without g, native size."""
    name, rest = text.split("=")
    blocks, strength = rest.split("@")
    sites = [f"linear_attn_out-{n}#0" for n in blocks.split(",")]
    return name, sites, float(strength.rstrip("g")), strength.endswith("g")


def push(s, sites, strength, *, control=False, gap=False):
    """Edits for one arm, scaled to native size or to the fitted gap. The control uses shuffled directions."""
    edits = []
    for site in sites:
        [(k, r)] = s.commons.find(kind="association", subject=dict(site=site, concept="true labels"))
        with s.commons.record_arrays(k) as d:
            v = d["shuffled"][0] if control else d["direction"]
        size = r.result["norm"] / (1 if gap else r.result["relative_norm"])
        edits.append((site, v, strength * size))
    return edits


def _tally(base, edited):
    """Per case: subject, eligible target, fixed, eligible protected, broken."""
    if [r["id"] for r in base] != [r["id"] for r in edited]:
        raise ValueError("unpaired trials")
    out = []
    for a, b in zip(base, edited, strict=True):
        was, now = right(a, a["text"]), right(b, b["text"])
        aim, guard = a["role"] == "target" and not was, a["role"] == "protected" and was
        out.append((aim, aim and now, guard, guard and not now))
    return np.array(out, float)


def _score(t):
    n = t.sum(0)
    fixed, broken = (n[1] / n[0] if n[0] else np.nan), (n[3] / n[2] if n[2] else np.nan)
    return fixed, broken, fixed - broken


def arm_score(base, edited):
    t = _tally(base, edited)
    fixed, broken, score = map(float, _score(t))
    return dict(
        fixed=fixed, broken=broken, score=score, eligible=int(t[:, 0].sum()), protected=int(t[:, 2].sum())
    )


def advantage(base, ours, other, *, draws=10000, seed=0):
    """Paired 95% bootstrap interval for the score difference, resampling subjects."""
    a, b = _tally(base, ours), _tally(base, other)
    names, owner = np.unique([r["subject"] for r in base], return_inverse=True)
    sums = [np.stack([np.bincount(owner, t[:, j]) for j in range(4)], 1) for t in (a, b)]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        take = rng.integers(len(names), size=len(names))
        diffs.append(_score(sums[0][take])[2] - _score(sums[1][take])[2])
    return [float(x) for x in np.nanquantile(diffs, [0.025, 0.975])]


def strongest(scores):
    """Highest score, with ties going to the weaker push."""
    return min(scores, key=lambda x: (-scores[x], x))


def develop(name, output):
    """Choose one strength for each arm on development text."""
    folder = output / name
    chosen = json.loads((folder / "chosen.json").read_text())
    if not chosen["sites"]:
        raise ValueError("the screen found no selective site")
    cases = generation(name, "development")
    with open_lab(model, device="gpu") as q:
        s = session(name, folder, q)
        base = generate(q, cases, folder / "development-base.jsonl")
        for arm, sites in (("screen", chosen["sites"]), ("default", DEFAULT)):
            scores = {}
            for x in STRENGTHS:
                rows = generate(q, cases, folder / f"development-{arm}-{x}.jsonl", push(s, sites, x))
                result = arm_score(base, rows)
                scores[x] = result["score"]
                print(arm, x, result, flush=True)
            chosen[arm] = strongest(scores)
    (folder / "strengths.json").write_text(json.dumps(chosen, indent=2))
    print(chosen)


def compare(name, *arms):
    """Development text for any arms, with scores by kind. Never opens the verification split."""
    *arms, output = arms
    folder = output / name
    cases = BEHAVIORS[name].generation(name, "development")
    with open_lab(model, device="gpu") as q:
        s = session(name, folder, q)
        path = folder / "development-base.jsonl"
        base = load(path) if path.exists() else generate(q, cases, path)
        for arm in arms:
            label, sites, strength, gap = parse_arm(arm)
            path = folder / f"development-{label}-{strength}{'g' * gap}.jsonl"
            before = q.seconds
            rows = (
                load(path) if path.exists() else generate(q, cases, path, push(s, sites, strength, gap=gap))
            )
            kinds = {}
            for r in rows:
                kinds.setdefault(r["kind"], []).append(right(r, r["text"]))
            result = arm_score(base, rows)
            print(
                path.stem,
                result,
                {k: sum(v) for k, v in kinds.items()},
                round(q.seconds - before),
                "s",
                flush=True,
            )


def verify(name, output):
    """Open the verification split once. Existing output files stop a second run."""
    folder = output / name
    chosen = json.loads((folder / "strengths.json").read_text())
    cases = generation(name, "verification")
    with open_lab(model, device="gpu") as q:
        s = session(name, folder, q)
        base = generate(q, cases, folder / "verification-base.jsonl")
        arms = dict(
            screen=push(s, chosen["sites"], chosen["screen"]),
            default=push(s, DEFAULT, chosen["default"]),
            control=push(s, chosen["sites"], chosen["screen"], control=True),
        )
        rows = {k: generate(q, cases, folder / f"verification-{k}.jsonl", e) for k, e in arms.items()}
    result = {k: arm_score(base, r) for k, r in rows.items()}
    result |= dict(advantage=advantage(base, rows["screen"], rows["default"]), shuffled_hits=chosen["hits"])
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    print(name, json.dumps(result, indent=2))


def verdict(results):
    """The decision rule. Both behaviors are needed, and the default wins when both ship verdicts hold."""

    def works(arm):
        return arm["fixed"] >= 0.5 and arm["broken"] <= 0.1

    if len(results) < 2:
        return "neither yet"
    low, high = zip(*(r["advantage"] for r in results), strict=True)
    if all(works(r["default"]) for r in results) and max(high) < 0.1:
        return "ship the default"
    sound = all(
        works(r["screen"]) and not r["shuffled_hits"] and r["control"]["fixed"] < r["screen"]["fixed"] / 3
        for r in results
    )
    return "ship the screen" if sound and max(low) > 0 and min(low) > -0.1 else "neither yet"


def decide(output):
    paths = [output / name / "result.json" for name in ("units", "answers")]
    print(verdict([json.loads(p.read_text()) for p in paths if p.exists()]))


if __name__ == "__main__":
    check_frozen()
    stage, folder, *names = sys.argv[1:]
    call = dict(gate=gate, screen=screen, develop=develop, compare=compare, verify=verify, decide=decide)[
        stage
    ]
    call(*names, Path(folder))
