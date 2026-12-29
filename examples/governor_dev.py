"""Deterministic, independently scored mathematical development tasks."""

import itertools
import json
import math
import os
import time
from pathlib import Path

from latch_collect import model
from qwen4_probe import EOS, open_probe
from resource_inventory import write

root = Path(os.getenv("AIVUDU_GOVERNOR_DIR", "adapters/governor"))
SUFFIX = r" Put only the final integer in \boxed{}."


def task(key, kind, q, a):
    return dict(id=key, category=kind, prompt=q, answer=str(a))


def dev():
    tasks = []
    for i in range(10):
        a, b = 17 + 2 * i, 8 + i
        tasks.append(task(f"multiply{i}", "easy", f"What is {a} times {b}?", a * b))
        values = [(j**2 + 3 * i * j + 2) % 23 for j in range(12)]
        tasks.append(
            task(f"sum{i}", "repeat", f"Add these numbers, including every occurrence. {values}", sum(values))
        )
        n = 126 + 13 * i
        tasks.append(
            task(
                f"div{i}",
                "verify",
                f"How many positive divisors does {n**2} have? Check the prime factorization.",
                sum(n**2 % k == 0 for k in range(1, n**2 + 1)),
            )
        )
        m = 17 + 2 * i
        tasks.append(
            task(
                f"seq{i}",
                "repeat",
                f"Start at {a}. Repeat the operation x → (3x+7) mod {m} exactly {b} "
                "times. What is the last value?",
                iterate(a, b, m),
            )
        )
        n = 200 + 77 * i
        tasks.append(
            task(
                f"digits{i}",
                "count",
                f"How many times does the digit {i} occur in the decimal "
                f"representations of the integers from 1 through {n}?",
                "".join(map(str, range(1, n + 1))).count(str(i)),
            )
        )
        tasks.append(
            task(f"mod{i}", "easy", f"Find the remainder when {a * a * b + 13} is divided by {a}.", 13)
        )
        tasks.append(
            task(
                f"power{i}",
                "extended",
                f"Find the last two digits of {a} raised to the power {105 + i * 4}.",
                pow(a, 105 + i * 4, 100),
            )
        )
        n = 9 + i
        tasks.append(
            task(
                f"paths{i}",
                "extended",
                f"How many binary strings of length {n} have exactly four ones and no adjacent ones?",
                math.comb(n - 3, 4),
            )
        )
        n = 40 + i * 3
        tasks.append(
            task(
                f"coins{i}",
                "enumeration",
                f"How many triples of nonnegative integers (x,y,z) solve 3x+5y+7z={n}?",
                sum(3 * x + 5 * y + 7 * z == n for x, y, z in itertools.product(range(n // 3 + 1), repeat=3)),
            )
        )
        n = 101 + i * 10
        tasks.append(
            task(
                f"check{i}",
                "verify",
                f"A friend says there are {n // 6} positive integers less than {n} "
                "divisible by 2 or 3. Check their answer. How many are there?",
                sum(not (x % 2 and x % 3) for x in range(1, n)),
            )
        )
    return tasks


def iterate(a, b, m):
    for _ in range(b):
        a = (3 * a + 7) % m
    return a


def template(prompt, effort="low"):
    return (
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>"
    )


def sample(q, prompt, budget, effort="low"):
    ids = q.template_ids(template(prompt, effort))
    (close,) = q.template_ids("</think>")
    if len(ids) + budget > 1536:
        raise ValueError("context overflow")
    start = time.monotonic()
    out = []
    raw = bytearray()
    for _ in range(budget):
        _, z = q.step(ids if not out else out[-1:], start=not out)
        token = int(z.argmax())
        out.append(token)
        q.send("piece", token)
        size, stop = map(int, q.source.readline().split())
        raw += q.source.read(size)
        if stop:
            break
    elapsed = time.monotonic() - start
    return dict(
        ids=ids,
        out=out,
        close=close,
        seconds=elapsed,
        forced=False,
        raw=raw.decode(errors="replace"),
        completed=out[-1] == EOS and close in out,
        thinking=out.index(close) if close in out else len(out),
        total=len(out),
    )


def record(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f, flush=True)
    print(
        path.stem,
        row["id"],
        row["thinking"],
        row["total"],
        round(row["seconds"], 2),
        row["completed"],
        flush=True,
    )


def main():
    root.mkdir(exist_ok=True, parents=True)
    cases = dev()
    write(root / "dev-plan.json", cases)
    with open_probe(model) as q:
        q.context("generate")
        for t in cases:
            row = sample(q, t["prompt"] + SUFFIX, 640)
            record(root / "dev.jsonl", dict(**t, **row))


if __name__ == "__main__":
    main()
