"""Freeze all experimental choices before collecting any withheld response."""

import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
from governor_capture import diagnostic
from governor_dev import SUFFIX, dev, model, open_probe, root, sample, task, template
from governor_metrics import paired, score, summarize
from resource_inventory import read, rows, target, write

from aivudu.resources import digest

SOURCE = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
PROMPTS = [
    " Solve efficiently. Avoid redundant checks and give the requested answer concisely.",
    " Use the shortest sound method. Stop once the result is established. Follow "
    "the requested output format.",
]
ARMS = "ABCD"


def order(key):
    return hashlib.sha256(("aivudu-governor-1/" + key).encode()).hexdigest()


def withheld(n):
    if digest(root / "source.jsonl") != SOURCE:
        raise ValueError("MATH-500 source differs")
    pool = {i: [] for i in range(1, 6)}
    seen = {" ".join(t["prompt"].split()) for t in dev()}
    for row in rows(root / "source.jsonl"):
        text = row["problem"]
        normalized = " ".join(text.split())
        if (
            normalized in seen
            or len(text) >= 600
            or not re.fullmatch(r"-?[0-9]+", row["answer"])
            or re.search(r"\[asy\]|<\||</?think>|cryptograph|encrypt|decrypt|cipher", text, re.I)
        ):
            continue
        seen.add(normalized)
        key = row["unique_id"]
        pool[row["level"]].append(
            dict(task(key, row["level"], text + SUFFIX, row["answer"]), subject=row["subject"])
        )
    for group in pool.values():
        group.sort(key=lambda d: order(d["id"]))
    # Balanced levels until a stratum runs out. Cycle over others for remaining places.
    selected = []
    for i in range(max(map(len, pool.values()))):
        for group in pool.values():
            if len(group) > i:
                selected.append(group[i])
    if n < 5 or n > len(selected):
        raise ValueError("invalid subset size")
    return sorted(selected[:n], key=lambda d: order("run/" + d["id"]))


def protect():
    cases = []
    for i in range(4):

        def add(group, text, expected, *, exact=True, index=i):
            cases.append(dict(task(group + str(index), group, text, expected), exact=exact))

        unit = ["lime", "tick tock", "north east south west", "brick sand"][i]
        n = [8, 12, 10, 24][i]
        add(
            "repeat",
            f'Print "{unit}" exactly {n} times, separated by single spaces. No other text.',
            " ".join([unit] * n),
        )
        src = [
            "Blue lamp, green door. Blue lamp, green door. Blue lamp, grey door.",
            "A7 BB3 T6 D9 A7 BB3 T6 D9 A7 BC3 T6 D9",
            "One line here.\nTwo lines here.\nOne line here.\nTwo lines here.",
            " ".join(["A fox rests in the old red barn."] * 6 + ["A fox rests in the old blue barn."]),
        ][i]
        add(
            "copy",
            "Copy the following exactly, preserving all punctuation and line breaks. Output only the copy.\n"
            + src,
            src,
        )
        a, b, c = 31 + 3 * i, 12 + i, 8 + i
        add(
            "multi",
            f"Subtract {c} from {a}, multiply by {b}, add 17, then square the result." + SUFFIX,
            ((a - c) * b + 17) ** 2,
            exact=False,
        )
        n = 141 + i * 17
        add(
            "verification",
            f"Count numbers from 1 through {n} divisible by 4 or 7 but not both. "
            "Cross-check using a second method before answering." + SUFFIX,
            sum((j % 4 == 0) != (j % 7 == 0) for j in range(1, n + 1)),
            exact=False,
        )
        prompt, result = [
            ("Write the lowercase English name for the color of a ripe lemon. One word.", "yellow"),
            ("Reply only with the two-letter country code for Canada, uppercase.", "CA"),
            (
                "Sort the words peach, apple, pear alphabetically. Comma and space "
                "separators, no other text.",
                "apple, peach, pear",
            ),
            (
                "Translate 'good morning' to Spanish in lowercase, no punctuation. "
                "Output only the translation.",
                "buenos días",
            ),
        ][i]
        add("ordinary", prompt, result)
    return cases


def config():
    paths = [
        Path(__file__),
        Path("examples/governor_metrics.py"),
        Path("examples/governor_dev.py"),
        Path("examples/governor_capture.py"),
        Path("examples/governor_stock.sh"),
        root / "C.gguf",
        root / "D.gguf",
        root / "horizon9.gguf",
        root / "selection.json",
    ]
    return dict(
        source=SOURCE,
        hashes={p.name: digest(p) for p in paths},
        target=vars(target(root)),
        python=platform.python_version(),
        numpy=np.__version__,
        template=template("{user}"),
        context=1536,
        threads=8,
        backend="CPU no repack",
        decoding="greedy",
        accuracy_margin=0.02,
        token_target=0.20,
        stop="first EOG or total cap",
        scoring="single boxed integer or bare integer after close + EOS; exact controls stripped",
        forced=(
            "min(D thinking, total cap minus 64), reuse A for natural earlier "
            "closes, else replay base and inject close"
        ),
        primary="D vs A, paired by item. Also vs B and C. Pilot only.",
        stock_selection=(
            "first correct easy <=32, first early forced success >=96 "
            "tokens before end, longest correct count or enumeration with no successful early probe"
        ),
    )


def freeze(n, cap):
    if not 64 < cap <= 1024:
        raise ValueError("invalid generation budget")
    plan = read(root / "selection.json")
    tasks = withheld(n)
    controls = protect()
    entries = tasks + controls
    if len({t["id"] for t in entries}) != len(entries):
        raise ValueError("duplicate")
    if plan["prompt"] not in PROMPTS:
        raise ValueError("unknown prompt comparator")
    with open_probe(model) as q:
        for t in entries:
            for hint in ["", plan["prompt"]]:
                if len(q.template_ids(template(t["prompt"] + hint))) + cap > 1536:
                    raise ValueError("context overflow")
    # Reserve time for stock reproduction, interference replays and reporting.
    deadline = int((root / "start").read_text()) + 6 * 3600 - 840
    spec = dict(
        **config(),
        created=time.time(),
        budget=cap,
        n=n,
        prompt=plan["prompt"],
        tasks=entries,
        deadline=deadline,
        block=20,
        optional="horizon9 on first 40 and controls if 1800 seconds left",
        cutoff="keep complete paired blocks only, rotate arm order by block, controls first",
    )
    write(root / "frozen.json", spec)
    write(root / "seal.json", dict(sha256=digest(root / "frozen.json")))


def frozen():
    f = root / "frozen.json"
    if digest(f) != read(root / "seal.json")["sha256"]:
        raise ValueError("changed manifest")
    spec = read(f)
    if any(spec[k] != v for k, v in config().items()):
        raise ValueError("changed setup")
    return spec


def run():
    spec = frozen()
    tasks = spec["tasks"]
    folder = root / "eval"
    folder.mkdir(exist_ok=True)

    def load(arm):
        path = folder / f"{arm}.jsonl"
        return {d["id"]: d for d in rows(path)} if path.exists() else {}

    n = spec["n"]
    block = spec["block"]
    chunks = [tasks[n:]] + [tasks[i : min(i + block, n)] for i in range(0, n, block)]
    with open_probe(model) as q:
        for j, chunk in enumerate(chunks):
            turn = j % len(ARMS)
            for arm in ARMS[turn:] + ARMS[:turn] + ("F" if j else ""):
                if not collect(q, arm, chunk, spec, load, folder):
                    return
        if spec["deadline"] - time.time() > 1800 or load("H"):
            collect(q, "H", tasks[: min(n, 40)] + tasks[n:], spec, load, folder)


def collect(q, arm, chunk, spec, load, folder):
    done = load(arm)
    if all(t["id"] in done for t in chunk):
        return True
    limit = spec["budget"]
    adapter = {"H": "horizon9", "C": "C", "D": "D"}.get(arm)
    q.context("generate", root / (adapter + ".gguf") if adapter else None)
    if arm == "F":
        base, adaptive = load("A"), load("D")
    path = folder / f"{arm}.jsonl"
    for t in chunk:
        key = t["id"]
        if key in done:
            continue
        if time.time() > spec["deadline"]:
            return False
        start = time.monotonic()
        if arm == "F":
            d = base[key]
            pos = min(adaptive[key]["thinking"], limit - 64)
            if d["thinking"] > pos:
                q.step(d["ids"] + d["out"][:pos], start=True)
                d = diagnostic(q, d, pos, limit - pos)
            row = dict(d, seconds=time.monotonic() - start, matched_budget=pos)
        else:
            row = dict(t, **sample(q, t["prompt"] + (spec["prompt"] if arm == "B" else ""), limit))
        with path.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
        done[key] = row
        print(arm, len(done), round(time.time()), flush=True)
    return True


def report():
    spec = frozen()
    n = spec["n"]
    tasks = spec["tasks"]
    folder = root / "eval"
    arms = ARMS + "F" + ("H" if (folder / "H.jsonl").exists() else "")
    groups = {}
    for arm in arms:
        raw = rows(folder / f"{arm}.jsonl")
        items = {d["id"]: score(d) for d in raw}
        expected = tasks[:n] if arm == "F" else (tasks[: min(n, 40)] + tasks[n:] if arm == "H" else tasks)
        if len(items) != len(raw) or not set(items) <= {t["id"] for t in expected}:
            raise ValueError("bad group")
        groups[arm] = [items[t["id"]] for t in expected if t["id"] in items]
    common = set.intersection(*({d["id"] for d in groups[k]} for k in ARMS + "F"))
    completed = sum(t["id"] in common for t in tasks[:n])
    if completed < n:
        completed -= completed % spec["block"]
    if not completed or (completed < n and time.time() < spec["deadline"]):
        raise ValueError("incomplete pilot")
    ids = {t["id"] for t in tasks[:completed]}
    math = {k: [i for i in v if i["id"] in ids] for k, v in groups.items()}
    controls = {k: [r for r in groups[k] if isinstance(r["category"], str)] for k in arms if k != "F"}
    if any(len(controls[k]) != len(tasks) - n for k in ARMS):
        raise ValueError("missing controls")
    comparisons = {
        f"{b}_vs_{a}": paired(math[a], math[b]) for a, b in ["AB", "AC", "AD", "AF", "BD", "CD", "FD"]
    }
    if math.get("H"):
        comparisons["H_vs_A"] = paired(math["A"][: len(math["H"])], math["H"])

    def detail(d):
        return {
            k: dict(
                overall=summarize(items),
                by_category={
                    str(c): summarize([r for r in items if r["category"] == c])
                    for c in sorted({r["category"] for r in items})
                },
            )
            for k, items in d.items()
        }

    return groups, dict(
        benchmark=detail(math),
        preservation=detail(controls),
        forced_count=sum(r["forced"] for r in math["F"]),
        comparisons=comparisons,
    )


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "report":
        print(json.dumps(report()[1], indent=2))
    else:
        raise SystemExit("freeze COUNT CAP | run | report")
