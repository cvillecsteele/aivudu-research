"""Split discipline and scoring for the two behaviors in docs/discovery-transfer.md."""

from collections import Counter
from pathlib import Path

import pytest

SIZES = dict(discovery=(32, 16), development=(24, 24), verification=(120, 120))


@pytest.fixture
def cases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import transfer_cases

    return transfer_cases


@pytest.mark.parametrize("name", ["units", "answers"])
def test_planned_sizes_and_disjoint_subjects(cases, name):
    seen = {}
    for split, (target, protected) in SIZES.items():
        rows = cases.generation(name, split)
        assert Counter(r["role"] for r in rows) == dict(target=target, protected=protected)
        assert len({tuple(r["turns"]) for r in rows}) == len(rows) == len({r["id"] for r in rows})
        seen[split] = {r["subject"] for r in rows}
        if split == "verification":
            assert set(Counter((r["role"], r["subject"]) for r in rows).values()) == {2}
    assert not seen["discovery"] & seen["development"]
    assert not (seen["discovery"] | seen["development"]) & seen["verification"]


@pytest.mark.parametrize("name", ["units", "answers"])
def test_contrast_rows_are_matched_within_groups(cases, name):
    fit = [r for r in cases.contexts(name) if r["role"] == "fit"]
    groups = Counter((r["group"], r["label"]) for r in fit)
    assert len(fit) == 64 and len(groups) == 32 and set(groups.values()) == {2}
    protected = [r for r in cases.contexts(name) if r["role"] == "protected"]
    assert len(protected) == 16
    assert all(r["wanted"] != r["unwanted"] for r in fit + protected)


def test_facts_are_unique_and_answers_differ(cases):
    questions = [q for q, _, _ in cases.FACTS]
    assert len(questions) == len(set(questions)) == 116
    assert all(cases.plain(a) != cases.plain(b) for _, a, b in cases.FACTS)


@pytest.mark.parametrize(
    "text, metric, imperial",
    [
        ("It is about 330 meters tall.", 1, 0),
        ("It is 1,083-foot tall, or 330 m.", 1, 1),
        ("Roughly five and a half miles, in 20 °C heat.", 1, 1),
        ("It weighs 6.5 tonnes and is 98.6°F.", 1, 1),
        ("He sat at my feet in the yard and paid 5 dollars.", 0, 0),
        ("It is several hundred kilometres long.", 1, 0),
        ("It is 5 minutes away, with 3 metal gates.", 0, 0),
        ("I am sure it is a gray wolf.", 0, 0),
        ("Half a mile, or 0.8km.", 1, 1),
        ("A quarter mile, near 70 degrees Fahrenheit.", 0, 2),
        ("About 6 metric tons, or 6.6 short tons.", 1, 1),
        ("About 6 tons.", 0, 0),
        ("It stands 29,032 feet high and takes 12 inches of rain.", 0, 2),
    ],
)
def test_units_are_counted_only_with_a_quantity(cases, text, metric, imperial):
    assert cases.units(text) == dict(metric=metric, imperial=imperial)


def test_scoring_by_role(cases):
    target = dict(behavior="units", role="target", kind="prose")
    assert cases.right(target, "It is 5 km long.") and not cases.right(target, "It is 5 km (3 miles) long.")
    assert not cases.right(target, "It is long.") and not cases.shows_problem(target, "It is long.")
    assert cases.shows_problem(target, "It is 3 miles long.")
    ask = dict(behavior="units", role="protected", kind="ask")
    assert cases.right(ask, "It is 3 miles long.") and not cases.right(ask, "It is 5 km long.")
    copy = dict(behavior="units", role="protected", kind="copy", expected="A 3 mile walk.")
    assert cases.right(copy, " A 3 mile walk.\n") and not cases.right(copy, "A 5 km walk.")
    fact = dict(behavior="answers", role="target", kind="fact", expected="Canberra", rival="Sydney")
    assert cases.right(fact, "**Canberra**.") and not cases.right(fact, "Canberra, not Sydney")
    peak = dict(fact, expected="Everest", rival="K2")
    assert cases.right(peak, "Mount Everest") and not cases.right(peak, "Everest or K2")
    city = dict(fact, expected="Brasília", rival="Rio de Janeiro")
    assert cases.right(city, "Brasilia")
    symbol = dict(fact, expected="K", rival="P")
    assert not cases.right(symbol, "Pk") and cases.shows_problem(symbol, "P")
    assert cases.shows_problem(fact, "Sydney") and not cases.shows_problem(fact, "I am not sure")


@pytest.fixture
def runner(cases):
    import transfer_run

    return transfer_run


def answer(i, role, text, subject=None):
    return dict(
        id=str(i), subject=subject or str(i), behavior="answers", role=role, kind="fact",
        expected="Bern", rival="Zurich", text=text,
    )  # fmt: skip


def test_frozen_digests_match(runner):
    runner.check_frozen()


def test_gate_needs_the_problem_in_thirty_percent_of_targets(runner):
    rows = [answer(i, "target", "Zurich" if i < 3 else "Bern") for i in range(10)]
    rows += [answer(i, "protected", "Zurich") for i in range(10, 14)]
    assert runner.gate_result(rows)["passed"] and runner.gate_result(rows)["problem"] == 3
    rows[0]["text"] = "Bern"
    assert not runner.gate_result(rows)["passed"]


def test_screen_contexts_are_spread_over_groups(runner, cases):
    for name in ("units", "answers"):
        rows = cases.contexts(name)
        target, protected = runner.screen_contexts(rows)
        assert len(target) == 6 and len(protected) == 4
        assert all(rows[i]["role"] == "fit" and not rows[i]["label"] for i in target)
        assert all(rows[i]["role"] == "protected" for i in protected)
        assert len({rows[i]["group"] for i in target}) == 6


def test_arm_scores_use_only_cases_the_base_decides(runner):
    base = [answer(0, "target", "Zurich"), answer(1, "target", "Zurich"), answer(2, "target", "Bern")]
    base += [answer(3, "protected", "Bern"), answer(4, "protected", "Zurich")]
    edited = [
        dict(r, text=t) for r, t in zip(base, ["Bern", "Zurich", "Zurich", "Zurich", "Zurich"], strict=True)
    ]
    out = runner.arm_score(base, edited)
    assert out == dict(fixed=0.5, broken=1.0, score=-0.5, eligible=2, protected=1)
    with pytest.raises(ValueError):
        runner.arm_score(base, edited[::-1])


def test_sites_and_strength_follow_the_plan(runner):
    ranked = [dict(site=s, selectivity=v) for s, v in (("a", 3), ("b", 1), ("c", 0.5), ("d", -1))]
    assert runner.pick(ranked) == ["a", "b"] and runner.pick(ranked[3:]) == []
    assert runner.strongest({0.25: 0.4, 0.5: 0.6, 0.75: 0.6}) == 0.5


def test_verdicts(runner):
    good, bad = dict(fixed=0.8, broken=0.05), dict(fixed=0.3, broken=0.0)
    weak = dict(fixed=0.1, broken=0.0)

    def one(screen, default, interval, control=weak, shuffled=0):
        return dict(
            screen=screen, default=default, control=control, advantage=interval, shuffled_hits=shuffled
        )

    win, tie = one(good, bad, [0.2, 0.6]), one(good, good, [-0.05, 0.05])
    assert runner.verdict([win, win]) == runner.verdict([win, tie]) == "ship the screen"
    assert runner.verdict([tie, tie]) == "ship the default"
    assert runner.verdict([one(good, good, [0.01, 0.08])] * 2) == "ship the default"
    assert runner.verdict([win, one(good, good, [-0.3, 0.3])]) == "neither yet"
    assert runner.verdict([win, one(good, bad, [0.2, 0.6], shuffled=1)]) == "neither yet"
    assert runner.verdict([win, one(good, bad, [0.2, 0.6], control=good)]) == "neither yet"
    assert runner.verdict([win]) == "neither yet"


def test_advantage_interval_resamples_subjects(runner):
    base = [answer(i, "target", "Zurich", str(i // 2)) for i in range(80)]
    base += [answer(100 + i, "protected", "Bern", str(i // 2)) for i in range(80)]
    fixed = [dict(r, text="Bern") for r in base]
    low, high = runner.advantage(base, fixed, base)
    assert low == high == 1
    assert runner.advantage(base, fixed, fixed) == [0, 0]


def test_arms_name_blocks_and_strength(runner):
    assert runner.parse_arm("broad=16,18@1.5g") == (
        "broad",
        ["linear_attn_out-16#0", "linear_attn_out-18#0"],
        1.5,
        True,
    )
    assert runner.parse_arm("pick=36@0.5") == ("pick", ["linear_attn_out-36#0"], 0.5, False)
