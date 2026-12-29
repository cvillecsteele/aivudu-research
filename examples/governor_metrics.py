"""Offline scoring, repetition controls, and paired pilot uncertainty."""

import math
import re

import numpy as np

from aivudu.governor import repeated_windows


def integer(text):
    found = re.findall(r"\\boxed\s*\{\s*([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))\s*\}", text)
    if len(found) == 1 and text.count(r"\boxed") == 1:
        return str(int(found[0].replace(",", "")))
    if re.fullmatch(r"[+-]?[0-9]+", text.strip()):
        return str(int(text))
    return None


def score(d):
    n = d["thinking"]
    tokens = d["out"][:n]
    final = d["raw"].partition("</think>")[2].removesuffix("<|im_end|>").strip()
    exact = d.get("exact", False)
    actual = final if exact else integer(final)
    ok = d["completed"] and actual == (d["answer"] if exact else str(int(d["answer"])))
    reps = repeated_windows(tokens, 8)
    # Third occurrence at 32-token inspections, including the first 64-token checkpoint.
    loop = bool(np.any(repeated_windows(tokens, 64)[63::32] >= 2))
    rep = float((reps > 0).mean()) if n else 0.0
    thought = d["raw"].partition("</think>")[0]
    markers = len(
        re.findall(r"\b(?:wait|check|verify|again|alternatively|recheck|double.check)\b", thought, re.I)
    )
    return dict(
        id=d["id"],
        category=d["category"],
        actual=actual,
        correct=ok,
        seconds=d["seconds"],
        total=d["total"],
        thinking=n,
        completed=d["completed"],
        closed=n < len(d["out"]),
        premature=d["completed"] and not ok and n < 64,
        extended=ok and n >= 192,
        repeat8=rep,
        repetitive=rep >= 0.1,
        loop=loop,
        markers=markers,
        forced=d["forced"],
    )


def summarize(items):
    if not items:
        return dict(n=0)
    lengths = [r["thinking"] for r in items]
    correct = sum(d["correct"] for d in items)
    total = sum(d["total"] for d in items)
    return dict(
        n=len(items),
        correct=correct,
        total=total,
        per_attempt=total / len(items),
        per_correct=total / correct if correct else None,
        seconds=sum(r["seconds"] for r in items),
        median=float(np.median(lengths)),
        p95=float(np.quantile(lengths, 0.95)),
        **{
            k: float(np.mean([r[k] for r in items]))
            for k in ("completed", "closed", "premature", "extended", "repeat8", "repetitive", "loop")
        },
        accuracy=correct / len(items),
    )


def binomial_upper(k, n, alpha=0.0125):
    # Invert the exact lower tail. Works for zero discordances as well.
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        if sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1)) > alpha:
            lo = p
        else:
            hi = p
    return hi


def paired(base, other):
    """Paired bootstrap within difficulty, plus conservative discordance bounds."""
    x = {r["id"]: r for r in base}
    y = {r["id"]: r for r in other}
    if not x or x.keys() != y.keys() or len(x) != len(base) or len(y) != len(other):
        raise ValueError("need the same unique problem IDs")
    dif = np.array([int(y[i]["correct"]) - int(x[i]["correct"]) for i in x])
    tx = np.array([r["total"] for r in base])
    ty = np.array([y[i]["total"] for i in x])
    strata = np.array([r["category"] for r in base])
    rng = np.random.default_rng(407)
    samples = np.column_stack(
        [
            rng.choice(ids, size=(10000, len(ids)))
            for ids in [np.flatnonzero(strata == s) for s in np.unique(strata)]
        ]
    )
    win = int(sum(dif > 0))
    loss = int(sum(dif < 0))
    n = len(base)

    def interval(k):
        return [1 - binomial_upper(n - k, n), binomial_upper(k, n)]

    a, b = interval(win), interval(loss)
    lo, hi = a[0] - b[1], a[1] - b[0]
    return dict(
        n=n,
        wins=win,
        losses=loss,
        accuracy_delta=float(dif.mean()),
        bootstrap_accuracy95=np.quantile(dif[samples].mean(1), [0.025, 0.975]).tolist(),
        conservative_iid95=[lo, hi],
        noninferior_iid=lo >= -0.02,
        saving=float(1 - ty.sum() / tx.sum()),
        bootstrap_saving95=np.quantile(1 - ty[samples].sum(1) / tx[samples].sum(1), [0.025, 0.975]).tolist(),
        early_losses=sum(
            y[i]["completed"]
            and not y[i]["correct"]
            and x[i]["correct"]
            and y[i]["thinking"] < x[i]["thinking"]
            for i in x
        ),
    )
