"""Study checks for the combined reproduction workspace."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not os.getenv("AIVUDU_LATCH_INTEGRATION"),
    reason="requires local Qwen4, stock llama.cpp and built adapter",
)
def test_stock_latch():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([".venv/bin/python", "-B", "examples/check_latch.py"], cwd=root, check=True)
