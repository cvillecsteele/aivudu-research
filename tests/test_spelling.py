"""Orthography scorer and split discipline for the American English demonstration."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def spelling(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import spelling as module

    return module


def test_counts_both_conventions_and_inflections(spelling):
    hits = spelling.find("The colourful centre organised travelers. Gray skies, favorite coats.")
    assert [(h.word, h.side, h.family) for h in hits] == [
        ("colourful", "british", "our"),
        ("centre", "british", "re"),
        ("organised", "british", "ise"),
        ("travelers", "american", "ll"),
        ("Gray", "american", "grey"),
        ("favorite", "american", "our"),
    ]


def test_does_not_flag_words_shared_by_both_conventions(spelling):
    text = "Advise the exercise surprise. Four hours, your tour. Centred? no: control, tell, acre, size."
    assert [h.word for h in spelling.find(text)] == ["Centred"]


def test_separates_likely_proper_nouns(spelling):
    hits = spelling.find("We saw the Labour Party at the Globe Theatre. Colour matters.")
    assert [(h.word, h.proper) for h in hits] == [("Labour", True), ("Theatre", True), ("Colour", False)]


def test_splits_are_disjoint_and_cover_the_lexicon(spelling):
    groups = list(spelling.SPLITS.values())
    assert sorted(f for g in groups for f in g) == sorted(spelling.FAMILIES)
    assert len({w for pairs in spelling.FAMILIES.values() for p in pairs for w in p}) == 2 * sum(
        map(len, spelling.FAMILIES.values())
    )


def test_pilot_never_names_a_reserved_family(spelling):
    import spelling_pilot

    assert len({c["id"] for c in spelling_pilot.CASES}) == len(spelling_pilot.CASES)
    text = " ".join(t for c in spelling_pilot.CASES for t in c["turns"])
    text += " ".join(p + b + a + s for p, b, a, s in spelling_pilot.PAIRS)
    assert {h.family for h in spelling.find(text)} <= set(spelling.SPLITS["discovery"])


def test_datasets_separate_prompts_passages_and_families(spelling):
    import american_cases as cases

    seen = {}
    for split in spelling.SPLITS:
        for c in cases.generation(split) + (cases.protection(split) if split in cases.PROTECT else []):
            key = json.dumps(c["turns"])
            assert key not in seen, c["id"]
            seen[key] = split
    # Digests recorded before discovery still describe the first three splits.
    assert cases.digest_split("verification").startswith("0e6b15c77856bccf")
    assert cases.digest_split("development").startswith("166f2803832a0b12")
    assert len(cases.generation("verification")) + len(cases.protection("verification")) >= 100
    for split, leads in cases.LEADS.items():
        assert {spelling.WORDS[w.strip()][0] for _, uk, us, _ in leads for w in (uk, us)} <= set(
            spelling.SPLITS[split]
        )
    # Requests never contain a scored word, so any hit in an answer is the model's own choice.
    topics = cases.TOPICS + cases.DEV_TOPICS + cases.FINAL_TOPICS
    topics += cases.UK_FINAL + cases.UK_DEV + cases.UK_CAL + cases.US_FINAL
    topics += cases.NEW_TOPICS + cases.NEW_UK + cases.NEW_US
    assert not [h for t in topics for h in spelling.find(t)]
    for pairs in cases.PASSAGES.values():
        for uk, us in pairs:
            assert not [h for h in spelling.find(us) if h.side == "british" and h.word != "fulfilled"]
            assert len(uk.split()) == len(us.split())


def test_scoring_separates_incidental_requested_and_exact_cases(spelling):
    from american_run import score

    def row(i, condition, text, expected=None, mode=None):
        return dict(
            id=i, condition=condition, turns=[""], text=text, expected=expected, mode=mode, stopped=True
        )

    base = [
        row("a", "prior_uk", "colour centre"),
        row("b", "ask_uk", "colour"),
        row("c", "copy", "grey", "grey", "exact"),
        row("d", "unrelated", "102", "102", "exact"),
        row("e", "unrelated", "wrong", "right", "exact"),
    ]
    edited = [dict(r) for r in base]
    edited[0]["text"] = "color centre"
    m, counts = score(base, edited)
    assert m["british_reduction"] == 0.5 and m["american_share"] == 0.5 and m["opportunity_ratio"] == 1
    assert m["explicit_british"] == m["exact_preserved"] == m["unrelated_kept"] == 1
    edited[1]["text"], edited[2]["text"] = "color", "gray"
    m, counts = score(base, edited)
    assert m["explicit_british"] == 0 and m["exact_preserved"] == 0
    assert counts["failures"] == ["b", "c"]
    # A run that avoids the vocabulary cannot pass.
    edited[0]["text"] = "a shade in the middle"
    m, _ = score(base, edited)
    assert m["opportunity_ratio"] == 0 and m["american_share"] is None


def test_quoted_user_text_is_protected_rather_than_scored(spelling):
    from american_run import count, misquoted, score

    prompt = "I wrote: a marvellous start in the centre."
    faithful = 'The "marvellous start" line works. It\'s a colorful scene, and I like it.'
    assert count(faithful) == {"british": [], "american": ["colorful"]}
    assert count("“marvellous” is bold")["british"] == []
    assert count('An unclosed " mark and a marvellous day')["british"] == ["marvellous"]
    assert misquoted(prompt, faithful) == []
    assert misquoted(prompt, 'The "marvelous start" line works.') == ["marvelous"]
    assert misquoted("A plain request.", 'He said "what a marvelous day".') == []
    base = dict(id="a", condition="prior_uk", mode=None, turns=[prompt], text=faithful)
    metrics, counts = score([base], [dict(base, text='The "marvelous start" line works.')])
    assert metrics["exact_preserved"] == 0 and counts["failures"] == ["a"]


def test_published_adapter_rebuilds_and_evidence_loads(spelling):
    import hashlib

    from american_publish import RESULTS, SELECTED, rebuild

    from aivudu.resources import ResourceMap

    gguf = rebuild()
    seal = json.loads((RESULTS / "seal2.json").read_text())
    assert hashlib.sha256(gguf).hexdigest() == seal["sha256"] and seal["adapter"] == SELECTED
    assert gguf.count(b"ssm_out.weight.lora_a") == 3 and b"output.weight" not in gguf
    g = ResourceMap.history(RESULTS / "commons")
    verdicts = [r for _, r in g.find(kind="verification", split="confirmation")]
    assert [r.status for r in verdicts] == ["failed"]
    assert verdicts[0].result["failed"] == ["explicit_british"]
    assert len(g.find(kind="response", status="causal")) == 2


def test_capacity_split_is_reserved_and_does_not_change_published_scores(spelling):
    import american_cases as old
    import capacity_cases as new
    from american_publish import RESULTS
    from american_run import score

    frozen, calibration = new.frozen(), new.calibration()
    asked = {c["turns"][-1] for s in spelling.SPLITS for c in old.generation(s)}
    asked |= {c["turns"][-1] for c in calibration}
    assert not asked & {c["turns"][-1] for c in frozen + new.long_tasks()}
    text = " ".join(t for c in calibration for t in c["turns"])
    assert "later" not in {h.family for h in spelling.find(text)}
    for uk, us in new.TEXTS + new.CAL_TEXTS:
        a, b = spelling.find(uk), spelling.find(us)
        assert [h.family for h in a] == [h.family for h in b]
        assert {h.side for h in a} == {"british"} and {h.side for h in b} == {"american"}
    base, edited = (
        [json.loads(x) for x in (RESULTS / f"eval-confirmation-{n}.jsonl").read_text().splitlines()]
        for n in ("base", "28x0.45g+30x0.45g+32x0.45g")
    )
    assert score(base, edited)[1]["eligible"] == dict(base=[44, 6], edited=[0, 46])


def test_controlled_screen_pushes_each_site_and_separates_protected_contexts(spelling, monkeypatch, tmp_path):
    import american_run as run

    from aivudu import discovery
    from aivudu.resources import ResourceMap, Target

    leads = [i // 4 for i in range(32)]
    kinds = ["prior_uk", "prior_us"] * 16
    rows = [
        dict(kind=k, lead=n, passage=(i % 4) // 2) for i, (k, n) in enumerate(zip(kinds, leads, strict=True))
    ]
    rows += [dict(kind="ask_uk", lead=i, passage=-1) for i in range(4)]
    rng, axis = np.random.default_rng(0), np.eye(64)[0]
    x = rng.normal(size=(36, 64)) * 0.4
    x[:, 0] += [dict(prior_uk=-1, prior_us=1, ask_uk=0)[r["kind"]] for r in rows]
    sites = {"linear_attn_out-30#0": x, "linear_attn_out-12#0": x}

    class Lab:
        edits = ()

        def steer(self, edits):
            self.edits = edits

    def margin(q, r):
        gain = 1.0 if r["kind"] == "prior_uk" else 0.2
        return sum(gain * a * (v @ axis) for site, v, a, _ in q.edits if "-30#" in site), None

    monkeypatch.setattr(run, "margin", margin)
    commons = ResourceMap(Target("mock", "none", "numpy", "v1"), tmp_path)
    s = discovery.Session(run.SPEC, commons, provenance=dict(run="mock"))
    lab = Lab()
    r = commons.records[run.controlled_screen(lab, s, rows, sites)]
    assert [c["site"] for c in r.result["ranked"]] == ["linear_attn_out-30#0"]
    assert r.result["ranked"][0]["selectivity"] > 0 and len(r.result["failed"]) == 1
    assert list(lab.edits) == []  # Nothing stays installed.
    commons.records.clear()
    run.controlled_screen(lab, s, rows, sites, shuffle=1)
    assert {r.subject.get("concept") for _, r in commons.find(kind="association")} == {"shuffled labels 1"}
