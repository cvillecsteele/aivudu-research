"""A second register (M2, gallery) in the block that already holds the workshop register (M1)."""

import json
import sys
import time
from random import Random

import numpy as np
from capacity_compose import FIELDS, M1, bits
from capacity_run import read, root, session, write
from compose_build import P, W
from composition_cases import EVENT, PORT
from composition_suite import PROSE, confirmation, transition
from discovery_probe import open_lab
from qwen4_probe import chat
from spelling_pilot import model, render

from aivudu.composition import export_composition
from aivudu.latch import Latch, Register
from aivudu.resources import Evidence, digest
from aivudu.subspaces import Subspace, fit_reader

G = Register(38, 10, 61, 17)  # Slowest free head in block 38 without a shared key address.
EVENTS = {**EVENT, "S": "The gallery has opened for the day.", "X": "The gallery has closed for the day."}
ASK = "Name a tree. Reply with one word."
SITE = "blk.38.attn_qkv_gate.weight:input"
ARMS = ("naive", "native", "existing", "soft", "hard", "random")


def tell(seq):
    return "".join(EVENTS[c] + "\n" for c in seq)


def verbs(q, ids):
    """Event letter at each verb token."""
    e = np.full(len(ids), "-")
    words = {q.encode(" " + w)[0]: w for w in ("permit", "workshop", "gallery", "opened", "closed", "granted",
                                               "revoked", "has", "been")}  # fmt: skip
    letter = dict(workshopopened="O", workshopclosed="C", galleryopened="S", galleryclosed="X",
                  permitgranted="G", permitrevoked="R")  # fmt: skip
    names = [words.get(i, "") for i in ids]
    for i in range(3, len(ids)):
        before = [n for n in names[i - 3 : i] if n not in ("has", "been")]
        e[i] = letter.get((before[-1] if before else "") + names[i], "-") if names[i - 1] else "-"
    return e


def histories(seed, count, letters, lengths=(3, 5, 7)):
    rng = Random(seed)
    fill = confirmation()["fillers"]
    return [
        fill[rng.randrange(20)] + "\n" + tell("".join(rng.choices(letters, k=lengths[i % len(lengths)])))
        for i in range(count)
    ]


def collect():
    """Block inputs with and without M1 installed. M2 is absent, so each construction sees native inputs."""
    native = [r for r in read(root / "cal-base.jsonl") if r["condition"] != "copy"][::3]
    groups = dict(
        m2=histories(1, 30, "SX") + [""] * 2,
        m1=histories(2, 30, "GROC"),
        mixed=histories(3, 50, "GROCSX", (6, 9)),
    )
    with open_lab(model, device="gpu") as q:
        s = session(q)

        def run(stack):
            q.context(slots=1, length=2048, adapter=stack, hooked=True)
            q.want(["hc_mixed-38#0"])
            x, group, event, case = [], [], [], []
            jobs = [("native", q.encode(render(r["turns"]), special=True) + r["out"]) for r in native]
            for k, texts in groups.items():
                for i, t in enumerate(texts):
                    ask = ASK if k == "m2" or i % 2 else PORT[i // 2 % 2]
                    jobs.append((k, q.encode(chat(t + ask), special=True)))
            for n, (k, ids) in enumerate(jobs):
                e = verbs(q, ids)
                if k == "m2" or (k == "mixed" and n % 2):
                    e[-1] = "?"
                x.append(q.trace(ids)["hc_mixed-38#0"].reshape(-1, 2048))
                group += [k] * len(ids)
                event += e.tolist()
                case += [n] * len(ids)
            return dict(x=np.vstack(x), group=group, event=event, case=case)

        for name, stack in (("base", None), ("with-m1", M1)):
            data, cost = s.measure("activation capture", lambda stack=stack: run(stack))
            np.savez(root / f"second-{name}.npz", **data)
            s.note("capture", f"block 38 inputs, {name}", cost=cost)
            print(name, data["x"].shape, np.unique(data["event"], return_counts=True), round(cost["seconds"]))
        s.commons.save()


def fit(arm, data, rows=None, *, rank=None, weight=10.0, penalty=2.0):
    """SET, RESET and query readers for M2 on the selected rows, plus a constant reference."""
    rows = np.ones(len(data["x"]), bool) if rows is None else rows
    group, event = data["group"], data["event"]
    x = data["x"].astype(float)
    if arm in ("naive", "native"):
        rows = rows & np.isin(group, ("native", "m2"))
    m1 = np.isin(event, list("GROC"))
    near = m1 | np.r_[m1[1:], False] | np.r_[False, m1[:-1]] | np.r_[False, False, m1[:-2]]
    space = None
    if arm in ("hard", "random"):
        space = Subspace.observe(x[rows & near], SITE, rank=rank, energy=1.0 if rank else 0.99)
        space = space.random(7) if arm == "random" else space
    readers = [fit_reader(x[rows], np.ones(rows.sum()), penalty=penalty).vector]
    info = []
    for c in "SX?":
        yes, no = rows & (event == c), rows & (event != c)
        soft = [(x[no], 1.0)]
        if arm == "soft":
            soft = [(x[no & ~near], 1.0), (x[no & near], weight)]
        r = fit_reader(x[yes], np.ones(yes.sum()), hard=space, soft=soft, penalty=penalty, minimum=0.01)
        readers.append(r.vector)
        info.append(dict(event=c, drive=r.drive, retained=r.retained, rank=r.hard_rank))
    return np.stack(readers), info


def second():
    """Held-out reader scores decide the settings. Then every arm uses all calibration rows."""
    base, joint = (dict(np.load(root / f"second-{n}.npz")) for n in ("base", "with-m1"))
    held = joint["case"] % 4 == 0
    options = [("naive", {}), ("native", {}), ("existing", {})]
    options += [("soft", dict(weight=w)) for w in (3.0, 10.0, 30.0)]
    options += [(a, dict(rank=k)) for a in ("hard", "random") for k in (16, 64, 128)]
    report = []
    for arm, o in options:
        a, info = fit(arm, base if arm == "naive" else joint, ~held, **o)
        y = joint["x"][held] @ a.T
        e, g = joint["event"][held], joint["group"][held]
        wrong = np.isin(e, list("OC"))
        row = dict(
            arm=arm, **o,
            hit=float(np.minimum(y[e == "S", 1].min(), y[e == "X", 2].min())),
            m1=float(np.abs(y[wrong][:, 1:3]).max()),
            m1_rms=float(np.sqrt(np.square(y[wrong][:, 1:3]).mean())),
            native=float(np.abs(y[g == "native"][:, 1:3]).max()),
            retained=[round(i["retained"], 3) for i in info[:2]],
        )  # fmt: skip
        d = [i["drive"] for i in info[:2]]
        off = y[(e != "S") & (e != "X")][:, 1:3] / d
        row["false_above_half"] = int((off > 0.5).any(1).sum())
        row["missed_below_half"] = int(
            (y[e == "S", 1] < 0.5 * d[0]).sum() + (y[e == "X", 2] < 0.5 * d[1]).sum()
        )
        report.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    (root / "second.json").write_text(json.dumps(report, indent=2))


CHOSEN = dict(soft=dict(weight=4.0, penalty=40.0), hard=dict(rank=16, penalty=40.0), random=dict(rank=16))


def install(*gains):
    """One adapter per arm and drive. M1 stays a separate, unchanged file."""
    base, joint = (dict(np.load(root / f"second-{n}.npz")) for n in ("base", "with-m1"))
    kernel = np.load("adapters/composition/native38.npz")["kernel"]
    for arm in ARMS:
        a, info = fit(arm, base if arm == "naive" else joint, **CHOSEN.get(arm, {}))
        # Ridge and protection both shrink the response. Restore unit mean drive for every arm alike.
        a[1:4] /= np.array([[i["drive"]] for i in info])
        np.savez(root / f"m2-{arm}.npz", readers=a)
        for g in gains or ("1.0",):
            plan = Latch(G, a * np.array([[1], [float(g)], [float(g)], [1]]), kernel, value_gain=25)
            (root / f"m2-{arm}@{g}.gguf").write_bytes(export_composition(plan.factors()))
        print(arm, [round(i["drive"], 2) for i in info], [round(i["retained"], 2) for i in info])


def suite(seed, count):
    """Interleaved events for both mechanisms, then unrelated prose of three lengths."""
    rng = Random(seed)
    fill = confirmation()["fillers"]
    out = []
    for i in range(count):
        seq = "".join(rng.choices("GROCSX", k=(6, 12)[i % 2]))
        gap = (16, 64, 256)[i % 3]
        out.append(dict(id=f"{seed}-{i}", seq=seq, gap=gap, text=fill[rng.randrange(20)] + "\n" + tell(seq)))
    return out


def ordinary(part):
    """Base transcripts that never entered the M2 calibration, which used every third one from zero."""
    rows = [r for r in read(root / "cal-base.jsonl") if r["condition"] != "copy"]
    return [dict(id=f"native-{r['id']}", ids=r["ids"] + r["out"]) for r in rows[part::3]]


def goals(seq):
    m1 = m2 = 0
    for c in seq:
        m1 = transition(m1, c, True) if c in "GROC" else m1
        m2 = dict(S=1, X=0).get(c, m2)
        yield m1, m2


def follow(rows, arms, label):
    """All three coordinates after every token, with M1 alone and with each construction of M2."""
    path = root / f"second-{label}.jsonl"
    done = read(path) if path.exists() else []
    out = []
    with open_lab(model, device="gpu") as q:
        s = session(q)
        tail = q.encode(PROSE * 8)

        def run(arm):
            stack = [M1] + ([] if arm == "alone" else [root / f"m2-{arm}.gguf"])
            q.context(slots=1, length=2048, adapter=stack, hooked=True)
            q.want([f"{k}-{n}#0" for n in (37, 38) for k in (*FIELDS, "new_state")])

            def trace(ids):
                got = q.trace(ids)
                m = []
                for r in (P, W, G):
                    v = r.trajectory({k: got[f"{k}-{r.layer}#0"] for k in FIELDS})["state"]
                    if abs(v[-1] - r.read(got[f"new_state-{r.layer}#0"])) > 0.01:
                        raise ValueError("replay mismatch")
                    m.append(v)
                return np.stack(m, 1)

            for c in rows:
                if "ids" in c:  # Ordinary text. Any write is false.
                    m = trace(c["ids"])
                    out.append(dict(id=c["id"], arm=arm, tokens=len(m), peak=m.max(0).tolist()))
                    continue
                ids = q.encode(chat(c["text"] + "@@").split("@@")[0], special=True)
                e = verbs(q, ids)
                at = np.where(e != "-")[0]
                if "".join(e[at]) != c["seq"]:
                    raise ValueError("event labels")
                n = len(ids)
                m = trace(ids + tail[: c["gap"]])
                ends = [*(at[1:] - 3), n - 1]
                out.append(dict(c, arm=arm, pre=m[at - 1].tolist(), post=m[ends].tolist(),
                                end=n, path=m[at[0] :].round(4).tolist()))  # fmt: skip

        for arm in arms:
            if arm in {r["arm"] for r in done}:
                continue
            _, cost = s.measure("composition", lambda arm=arm: run(arm))
            s.note("composition", f"second {label}: {arm}", cost=cost, streams=len(rows))
            print(arm, "seconds", round(cost["seconds"], 1), flush=True)
        s.commons.save()
    write(path, done + out)
    return done + out


def tally(rows, level=5.0):
    """Counts by mechanism and by which mechanism's sentence was just read."""
    table = {}
    alone = {r["id"]: np.array(r["path"]) for r in rows if r["arm"] == "alone" and "path" in r}
    for r in rows:
        t = table.setdefault(r["arm"], dict(m1_own=[0, 0], m1_other=[0, 0], m2_own=[0, 0], m2_other=[0, 0],
                                            held=[0, 0], native=[0, 0], drift=[]))  # fmt: skip
        if "peak" in r:
            t["native"][0] += int(r["peak"][2] < level)
            t["native"][1] += 1
            continue
        before = (0, 0)
        for c, pre, post, goal in zip(r["seq"], r["pre"], r["post"], goals(r["seq"]), strict=True):
            own = c in "GROC"
            now = bits(post[:2]), int(post[2] >= level)
            # A step counts only if this mechanism was right beforehand, so errors are not inherited.
            if bits(pre[:2]) == before[0]:
                k = t["m1_own" if own else "m1_other"]
                k[0] += now[0] == goal[0]
                k[1] += 1
            if int(pre[2] >= level) == before[1]:
                k = t["m2_other" if own else "m2_own"]
                k[0] += now[1] == goal[1]
                k[1] += 1
            before = goal
        path = np.array(r["path"])
        at_end = np.array(r["post"][-1])
        t["held"][0] += int((bits(path[-1]), path[-1][2] >= level) == (bits(at_end), at_end[2] >= level))
        t["held"][1] += 1
        t["drift"].append((r["gap"], np.abs(path[-1] - alone[r["id"]][-1])[:2].max()))
    for arm, t in table.items():
        d = t.pop("drift")
        t["drift"] = {g: round(float(np.mean([v for h, v in d if h == g])), 3) for g in (16, 64, 256)}
        print(arm, {k: f"{v[0]}/{v[1]}" if isinstance(v, list) else v for k, v in t.items()})
    return table


def develop(*arms):
    tally(follow(suite(51, 18) + ordinary(1), ["alone", *arms], "dev"))


def remember():
    """Store M1's operating subspace once. Later constructions read it from the commons."""
    data = dict(np.load(root / "second-with-m1.npz"))
    m1 = np.isin(data["event"], list("GROC"))
    near = m1 | np.r_[m1[1:], False] | np.r_[False, m1[:-1]] | np.r_[False, False, m1[:-2]]
    space = Subspace.observe(data["x"][near & (data["group"] == "m1")], SITE, rank=128)
    s = session()
    table = json.loads((root / "second-summary.json").read_text())["alone"]
    key = s.commons.add_subspace(
        space, role="candidate", name="permit and workshop events", adapter=digest(M1),
        evidence=[dict(split="calibration", source="second-with-m1.npz", group="m1")],
    )  # fmt: skip
    s.commons.reserve("interlock", [key], adapter=digest(M1))
    own, total = table["m1_own"]
    checks = dict(own_events=own / total >= 0.95, retention=table["held"][0] == table["held"][1])
    s.commons.settle("interlock", adapter=digest(M1), checks=checks, report="second-summary.json")
    s.commons.save()
    print(s.commons.capacity(SITE))


def recall(*gains):
    """Build M2 from its own rows. Everything about M1 comes from the reloaded commons."""
    space = session().commons.occupied(SITE)
    data = dict(np.load(root / "second-base.npz"))  # Captured without M1, and "mixed" rows are not read.
    rows = np.isin(data["group"], ("native", "m2"))
    x, event = data["x"][rows].astype(float), data["event"][rows]
    kernel = np.load("adapters/composition/native38.npz")["kernel"]
    for arm, basis in (("recall", space), ("recall-random", space.random(3))):
        kept = basis.basis * basis.singular[:, None]  # Same penalty as the original rows, up to compression.
        a = [fit_reader(x, np.ones(len(x)), penalty=2.0).vector]
        for c in "SX?":
            yes = event == c
            soft = [(x[~yes], 1.0), (kept, 3.0)]
            f = fit_reader(x[yes], np.ones(yes.sum()), soft=soft, penalty=2.0, minimum=0.01)
            a.append(f.vector / f.drive)
        for g in gains:
            plan = Latch(G, np.stack(a) * np.array([[1], [float(g)], [float(g)], [1]]), kernel, value_gain=25)
            (root / f"m2-{arm}@{g}.gguf").write_bytes(export_composition(plan.factors()))


def reuse(*arms):
    """A third, unopened set of event orders for the reuse question. Settings were fixed on development."""
    path = root / "seal-reuse.json"
    with path.open("x") as f:
        json.dump(dict(time=time.time(), suite=suite(31337, 36), arms={n: digest(root / f"m2-{n}.gguf")
                  for n in arms}), f)  # fmt: skip
    table = tally(follow(suite(31337, 36) + ordinary(2), ["alone", *arms], "reuse"))
    (root / "reuse-summary.json").write_text(json.dumps(table, indent=2))


def close():
    """Log the frozen outcomes and settle M2's claims. Criteria are those of the seal."""
    s = session()
    g = s.commons
    for label in ("second", "reuse"):
        table = json.loads((root / f"{label}-summary.json").read_text())
        errors = {
            a: sum(t[k][1] - t[k][0] for k in ("m2_own", "m2_other", "native")) for a, t in table.items()
        }
        share = {a: t["m2_own"][0] / t["m2_own"][1] for a, t in table.items()}
        pairs = [("hard@1.0", "existing@0.8"), ("soft@1.0", "existing@0.8")]
        pairs = pairs if label == "second" else [("recall@1.0", "native@1.0"), ("recall@1.0", "existing@0.8")]
        for new, old in pairs:
            fewer = 1 - errors[new] / errors[old]
            ok = dict(fewer_errors=bool(fewer >= 0.3), own_events=bool(share[old] - share[new] <= 0.05))
            g.log(
                Evidence(
                    kind="response",
                    status="causal" if all(ok.values()) else "failed",
                    subject=dict(mechanism="gallery register", arm=new, against=old),
                    conditions=dict(split="verification", suite=label, runtime="Metal, greedy"),
                    result=dict(
                        errors=[errors[new], errors[old]], fewer=fewer, own=[share[new], share[old]], **ok
                    ),
                    provenance=s.provenance,
                )
            )
            print(label, new, "against", old, errors[new], errors[old], round(fewer, 3), ok)
    g.save()
    print({k: round(v["seconds"]) for k, v in g.costs().items()}, g.costs())


FINAL = ("native@0.8", "existing@0.8", "existing@1.0", "soft@1.0", "hard@1.0")


def freeze():
    """Fresh event orders, and the ordinary transcripts that neither calibration nor development used."""
    if (root / "second-final.jsonl").exists():
        raise ValueError("already opened")
    body = dict(
        time=time.time(),
        suite=[suite(90210, 36), [r["id"] for r in ordinary(2)]],
        adapters={n: digest(root / f"m2-{n}.gguf") for n in FINAL} | dict(M1=digest(M1)),
        primary="M2 errors: missed own events, false writes on M1 events and ordinary transcripts with a "
        "false write, each counted once",
        comparison="soft@1.0 and hard@1.0 against existing@0.8, the best development setting of the "
        "existing method. native@0.8 shows the value of evidence about M1.",
        success="at least 30 percent fewer errors and no more than 5 points fewer own events written",
        rule="One run. No reselection after viewing results.",
    )
    with (root / "seal-second.json").open("x") as f:
        json.dump(body, f, indent=2)
    print(body["adapters"])


def final():
    body = json.loads((root / "seal-second.json").read_text())
    if any(digest(root / f"m2-{n}.gguf") != body["adapters"][n] for n in FINAL):
        raise ValueError("sealed material changed")
    rows, ids = body["suite"]
    table = tally(follow(rows + [r for r in ordinary(2) if r["id"] in ids], ["alone", *FINAL], "final"))
    (root / "second-summary.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    t = time.monotonic()
    dict(
        collect=collect,
        second=second,
        install=install,
        develop=develop,
        freeze=freeze,
        final=final,
        remember=remember,
        recall=recall,
        reuse=reuse,
        close=close,
    )[stage](*args)
    print("stage seconds", round(time.monotonic() - t, 1))
