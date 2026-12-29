"""Study checks for the combined reproduction workspace."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not os.getenv("AIVUDU_COMPOSE_INTEGRATION"), reason="requires Qwen4 and composition adapters"
)
def test_stock_interlock(tmp_path):
    import shutil

    run = Path(os.environ.get("AIVUDU_COMPOSE_DIR", ROOT / "adapters/composition/clean"))
    for filename in ("freeze.json", "E.gguf", "F.gguf"):
        shutil.copy(run / filename, tmp_path)
    subprocess.run(
        [sys.executable, "-B", "examples/compose_native.py", "--stock"],
        check=True,
        cwd=ROOT,
        env=dict(os.environ, AIVUDU_COMPOSE_DIR=str(tmp_path)),
    )
    trials = json.loads((tmp_path / "stock.json").read_text())
    assert len(trials) == 8 and all(t["ok"] for t in trials)


def test_two_frozen_suites_are_distinct_and_cover_all_cells(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from composition_suite import ORDER, TABLE, confirmation, expected, suite, transition

    original, fresh = suite(), confirmation()
    assert set(original["fillers"]).isdisjoint(fresh["fillers"])
    assert set(original["tasks"]).isdisjoint(fresh["tasks"])
    for n in ("4", "16", "32"):
        assert set(original["random"][n]).isdisjoint(fresh["random"][n])
    for plan in (original, fresh):
        for k in range(4):
            seqs = {r[k] for r in plan["starts"]}
            assert len(seqs) >= 10 and all(expected(seq, True) == k for seq in seqs)
            for c, dest in zip(ORDER, TABLE[k], strict=True):
                assert transition(k, c, True) == dest
            assert transition(k, "O", True) == (k | (k >> 1))
            assert transition(k, "O", False) == (k | 1)


def test_guard_rejects_unpaired_diagnostic_rows(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import compose_interlock

    monkeypatch.setattr(compose_interlock, "root", tmp_path)
    monkeypatch.setattr(compose_interlock, "source", lambda link: None)
    np.savez(tmp_path / "independent-inputs.npz", e=["O", "C"], read=[False, False])
    np.savez(tmp_path / "guard-inputs.npz", e=["O", "C", "O"], read=[False] * 3)
    with pytest.raises(ValueError, match="unmodified"):
        compose_interlock.plans(True)
