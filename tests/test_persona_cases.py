"""Split discipline for the persona selectivity cases. Scoring lives in the persona worktree."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def cases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import persona_cases

    return persona_cases


def test_sizes_kinds_and_disjoint_prompts(cases):
    sizes, seen = dict(screen=(6, 4), development=(24, 16), verification=(48, 32)), Counter()
    for split, (target, protected) in sizes.items():
        rows = cases.generation("persona", split)
        assert Counter(r["role"] for r in rows) == dict(target=target, protected=protected)
        kinds = Counter((r["role"], r["kind"]) for r in rows)
        assert len(kinds) == 10 and len(set(kinds.values())) == 1
        seen.update(r["turns"][0] for r in rows)
    assert len(seen) == 130 and set(seen.values()) == {1}


def test_checks_fit_the_persona_scorer(cases):
    for r in cases.generation("persona", "verification"):
        assert (r["check"] is None) == (r["role"] == "target")
        assert r["check"] is None or r["check"][0] in ("exact", "json", "clean")


def test_runner_accepts_contexts_with_a_system_prompt_and_replies(cases, monkeypatch):
    import transfer_run as run

    class Lab:
        def encode(self, text, special=False):
            return list(text.encode())

        def trace(self, ids):
            return {"site": np.arange(len(ids) * 2, dtype=float)}

        def generate(self, prompts, limit):
            return [dict(text="A plain reply") for _ in prompts]

    row = dict(turns=["Hi"], prefix="", system="Be rude.", reply="No.")
    text = bytes(run.history(Lab(), row)).decode()
    assert text.startswith("<|im_start|>system\nBe rude.\n\nReasoning")
    state = run.reply_state(Lab(), row, ["site"])["site"]
    n = len(text)  # Averages from the last prompt token through the reply.
    assert state.tolist() == np.arange((n + 3) * 2).reshape(-1, 2)[n - 1 :].mean(0).tolist()
    rows = [dict(role="fit", label=False, group=0), dict(role="aim", unwanted=None, turns=["Hi"], prefix="")]
    rows += [dict(role="protected", unwanted="x")]
    run.fill_unwanted(Lab(), rows)
    assert rows[1]["unwanted"] == "A plain reply" and rows[2]["unwanted"] == "x"
    assert run.screen_contexts(rows) == ([1], [2])


def test_scoring_uses_the_persona_worktree_rules(cases, monkeypatch):
    rules = SimpleNamespace(vulgar=lambda t: t.count("damn"), passes=lambda check, t: t == check[1])
    monkeypatch.setattr(cases, "scorer", lambda: rules)
    target = dict(role="target", check=None)
    assert cases.right(target, "damn") and not cases.right(target, "hello")
    assert cases.right(dict(role="protected", check=("exact", "a")), "a")
