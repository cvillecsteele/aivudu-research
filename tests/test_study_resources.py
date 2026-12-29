"""Study checks for the combined reproduction workspace."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aivudu.resources import ResourceMap, Target

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not os.getenv("AIVUDU_RESOURCES_INTEGRATION"), reason="requires local resource experiment"
)
def test_real_reloaded_allocation_and_stock_cli():
    env = dict(os.environ)
    env.setdefault("AIVUDU_COMPOSE_DIR", "adapters/composition/clean")
    result = subprocess.run(
        [sys.executable, "-B", "examples/resource_verify.py", "warm", "stock"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        check=True,
        text=True,
    )
    tests = json.loads(result.stdout)
    assert len(tests) == 2 and all(t["ok"] for t in tests)
    root = Path(env.get("AIVUDU_RESOURCES_DIR", ROOT / "adapters/resources"))
    summary = json.loads((root / "summary.json").read_text())
    graph = ResourceMap.load(root / "inventory", target=Target(**summary["target"]))
    adapter = summary["verification"]["adapter"]
    entry = graph.installations[adapter]
    assert entry["allocation"]["status"] == "verified"
    assert graph.paths(entry["registers"]["P"], entry["writers"]["W"], adapter=adapter)[-1].kind == "causal"
