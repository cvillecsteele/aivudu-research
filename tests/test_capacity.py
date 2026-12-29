"""Scoring for the frozen subspace comparison."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import capacity_report as module

    return module


def test_first_change_and_identity(report):
    assert report.first_change([1, 2, 3], [1, 2, 3]) is None
    assert report.first_change([1, 2, 3], [1, 9, 3]) == 1
    assert report.first_change([1, 2], [1, 2, 3]) == 2


def test_long_answers_use_the_last_stated_value(report):
    def row(text, goal):
        return dict(text=text, expected=goal)

    assert report.answer(row("Answer: 5 was wrong.\n**Answer: 2,187**", "2187"))
    assert report.answer(row("Answer: x = 9", "9")) and report.answer(row("Answer: $162", "162"))
    assert not report.answer(row("The total is 98.", "98"))
    assert not report.answer(row("Answer: 12", "13"))


def test_interval_resamples_whole_cases(report):
    x = np.array([1.0, 1.0, 1.0, 5.0])
    low, high = report.interval(lambda i: x[i].mean(-1), 4)
    assert 1 <= low < 2 < high <= 5


def test_gallery_states_follow_both_mechanisms(report):
    from capacity_second import goals

    assert list(goals("OGOSRXS")) == [(0, 0), (2, 0), (3, 0), (3, 1), (1, 1), (1, 0), (1, 1)]


@pytest.mark.parametrize("name", ["existing", "existing-0.3", "same_evidence-0.3", "soft-0.3", "hard-0.3"])
def test_offline_rebuild_matches_the_seal(report, name):
    import hashlib
    import json

    seal = json.loads((report.RESULTS / "seal.json").read_text())
    assert hashlib.sha256(report.rebuild(name)).hexdigest() == seal["adapters"][name]


def test_published_summary_is_reproducible(report):
    import json

    saved = json.loads((report.RESULTS / "summary.json").read_text())
    now = json.loads(json.dumps(report.summarize(report.RESULTS)))
    assert now["comparisons"] == saved["comparisons"]
    assert now["arms"]["soft-0.3"]["divergence"] == saved["arms"]["soft-0.3"]["divergence"]
