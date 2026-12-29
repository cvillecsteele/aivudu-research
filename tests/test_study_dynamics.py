"""Study checks for the combined reproduction workspace."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from aivudu import dynamics as dyn
from aivudu.resources import ResourceMap, Target, digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.getenv("AIVUDU_DYNAMICS_INTEGRATION"), reason="requires local Qwen4 experiment")
def test_stock_balance_and_graded_inventory():
    run = Path(os.getenv("AIVUDU_DYNAMICS_DIR", ROOT / "adapters/dynamics"))
    summary = json.loads((run / "summary.json").read_text())
    graph = ResourceMap.load(run / "inventory", target=Target(**summary["target"]))
    edge = graph.paths(*summary["registers"], adapter=digest(run / "linked2.gguf"))
    assert any(e.kind == "causal" and e.metrics["matched_pairs"] == 20 for e in edge)
    model = os.getenv("AIVUDU_MODEL", Path.home() / "models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf")
    tests = json.loads((run / "balance-freeze.json").read_text())
    assert tests["hash"] == digest(run / "balance.gguf")
    for case in tests["tests"][:2]:
        out = subprocess.run(
            [ROOT / "examples/try_gguf.sh", model, case["text"], run / "balance.gguf"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip() == tests["words"][case["expected"]] + " [end of text]"


def test_replay_published_paths():
    folder = ROOT / "docs/dynamics-results"
    s = dyn.Primitive(**json.loads((folder / "D-freeze.json").read_text())["spec"])
    a, b = [json.loads((folder / f"{n}-blind.json").read_text()) for n in ("D", "one")]

    def tracks(rows, key):
        return np.array(
            [
                [[r["input"] if key == "input" else r["state"][0] for r in p[:4]] for p in t["paths"]]
                for t in rows
            ]
        )

    x = tracks(a, "input")
    assert np.array_equal(x, tracks(b, "input"))
    r = dyn.characterize_hysteresis(s, x, tracks(a, "bit"), tracks(b, "bit"), boundary=5)
    assert r["status"] == "verified" and r["metrics"]["comparison_flips"] == 100
    x[0, 0, -1] += 0.001
    with pytest.raises(ValueError):
        dyn.characterize_hysteresis(s, x, tracks(a, "bit"), tracks(b, "bit"), boundary=5)
