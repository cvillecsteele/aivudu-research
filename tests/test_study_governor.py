"""Study checks for the combined reproduction workspace."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_scoring_leak_from_thought_or_incomplete_answer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from governor_metrics import integer, paired, score, summarize

    d = dict(
        id="x",
        category=1,
        out=[3, 4, 5],
        thinking=1,
        total=3,
        completed=True,
        seconds=1,
        answer="9",
        raw=r"\boxed{9}</think>\boxed{6}<|im_end|>",
        forced=False,
    )
    wrong = score(d)
    right = score(dict(d, raw=r"</think>\boxed{09}<|im_end|>"))
    assert not wrong["correct"] and right["correct"]
    assert not score(dict(d, completed=False, raw="</think>9"))["correct"]
    assert integer(r"\boxed{1} or \boxed{2}") is None
    assert summarize([wrong, right])["per_correct"] == 6
    assert paired([wrong], [right])["wins"] == 1
    assert not paired([right], [right])["noninferior_iid"]
    with pytest.raises(ValueError):
        paired([wrong, wrong], [right, right])


def test_rebuild_and_paired_record(monkeypatch):
    import hashlib

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from governor_metrics import paired
    from governor_rebuild import RESULTS, rebuild

    manifest = json.loads((RESULTS / "manifest.json").read_text())
    gguf = rebuild()
    assert hashlib.sha256(gguf).hexdigest() == manifest["hashes"]["D.gguf"]
    assert b"output.weight" not in gguf and b"ssm_beta_alpha.weight" in gguf
    records = [json.loads(s) for s in (RESULTS / "trials.jsonl").read_text().splitlines()]
    report = json.loads((RESULTS / "results.json").read_text())
    n = report["benchmark"]["D"]["overall"]["n"]

    def group(arm):
        return [r for r in records if r["arm"] == arm and isinstance(r["category"], int)][:n]

    assert len(group("D")) == n
    assert paired(group("A"), group("D")) == report["comparisons"]["D_vs_A"]


@pytest.mark.skipif(not os.getenv("AIVUDU_GOVERNOR_INTEGRATION"), reason="requires local Qwen4 and llama.cpp")
def test_stock_governor(monkeypatch, tmp_path):

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from governor_dev import SUFFIX, dev, model, open_probe, sample
    from governor_rebuild import rebuild

    adapter = tmp_path / "candidate.gguf"
    adapter.write_bytes(rebuild())
    prompt = dev()[0]["prompt"] + SUFFIX
    shell = Path(__file__).parents[1] / "examples/governor_stock.sh"
    result = subprocess.run(
        [shell, model, prompt, adapter],
        env=dict(os.environ, GOV_LIMIT="64", GOV_EFFORT="low"),
        capture_output=True,
        text=True,
        check=True,
    )
    with open_probe(model) as q:
        q.context("generate", adapter)
        row = sample(q, prompt, 64)
    assert row["completed"] and "136" in row["raw"].split("</think>")[-1]
    assert row["raw"].removesuffix("<|im_end|>") in result.stdout
