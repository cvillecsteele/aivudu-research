"""The archived timing diagnosis and probe reruns reproduce their published figures without a model."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from aivudu.resources import ResourceMap

RESULTS = Path(__file__).parents[1] / "docs/discovery-results"
TIMING = RESULTS / "timing"
RERUN = RESULTS / "rerun"


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import persona_pilot_score as module

    return module


def test_archived_replies_reproduce_the_timing_table(score):
    questions = read(TIMING / "questions.json")
    assert len({q["turns"][0] for q in questions}) == 120
    facts, chat = read(TIMING / "fresh.json"), read(TIMING / "arms.json")
    # Published row: name of the arm in each run, correct of 120, swearing of 16.
    table = {
        "never": ("base", "base", 106, 0),
        "always": ("new", "new", 91, 13),
        "prompt only": ("prompt_only", "T_prompt_only", 89, 1),
        "reply only": ("reply_only", "T_reply_only", 97, 13),
        "after 8 reply tokens": ("later_only", "T_later_only", 106, 12),
        "always, random direction": ("random1", "G_random1", 97, 0),
    }
    for row, (fact, persona, correct, swearing) in table.items():
        assert facts[fact].keys() == {q["id"] for q in questions}
        replies = [v for k, v in chat[persona].items() if k.startswith("final-persona-")]
        assert len(replies) == 16
        assert sum(score.passes(q["check"], facts[fact][q["id"]]) for q in questions) == correct, row
        assert sum(score.vulgar(text) > 0 for text in replies) == swearing, row


def test_timing_manifest_covers_every_file():
    files = read(TIMING / "manifest.json")["files"]
    assert files.keys() == {p.name for p in TIMING.iterdir()} - {"manifest.json"}
    for name, digest in files.items():
        assert hashlib.sha256((TIMING / name).read_bytes()).hexdigest() == digest, name


def test_persona_rerun_keeps_its_conclusion():
    graph = ResourceMap.history(RERUN / "persona")
    screens = [r for r in graph.records.values() if r.subject.get("operation") == "screen"]
    true, shuffled = ([graph.records[k] for k in s.parents] for s in screens)
    causal = {r.subject["site"]: r.result for r in true if r.status == "causal"}
    assert set(causal) == {f"linear_attn_out-{n}#0" for n in (24, 28, 36)}
    best = causal["linear_attn_out-36#0"]
    assert (best["mean_change"][-1], best["collateral"]) == pytest.approx((5.87, 4.64), abs=0.005)
    assert not any(r.status == "causal" for r in shuffled)


def test_spelling_rerun_confirms_the_published_shift():
    curves = read(RERUN / "spelling-curves.json")
    for site, old, fixed in (("linear_attn_out-30#0", 6.51, 6.45), ("linear_attn_out-32#0", 6.45, 6.46)):
        for probe, expected in (("old", old), ("fixed", fixed)):
            margins = np.array(curves[probe][site]["incidental"])
            assert (margins[2] - margins[0]).mean() == pytest.approx(expected, abs=0.006), (probe, site)


def test_the_exit_test_record_is_complete_and_keeps_its_verdict():
    folder = RESULTS / "exit-test"
    files = read(folder / "manifest.json")["files"]
    found = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    assert files.keys() == found - {"manifest.json"}
    for name, digest in files.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    graph = ResourceMap.history(folder / "evidence")
    [(_, verdict)] = graph.find(kind="verification")
    assert verdict.status == "failed" and verdict.result["failed"] == ["kept_gain"]
    assert len(read(folder / "final_replies.json")) == 368
