"""Rebuild the American spelling adapter offline, check it in stock llama.cpp, or export the evidence."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from aivudu.composition import export_composition

RESULTS = Path(__file__).parents[1] / "docs/discovery-results"
SELECTED = "28x0.45g+30x0.45g+32x0.45g"
STOCK = ("prior_uk-0", "same_message_uk-4", "uk_subject-4", "ask_uk-0", "copy-1", "code-15")


def rebuild(path=RESULTS / "calibration.npz"):
    """The sealed adapter from its saved readers and directions. No model or network needed."""
    with np.load(path) as d:
        layers = sorted({int(k.split("-")[1]) for k in d.files})
        parts = [
            {f"blk.{n}.ssm_out.weight": (d[f"reader-{n}"][None], d[f"writer-{n}"][:, None])} for n in layers
        ]
    return export_composition(*parts)


def stock():
    from american_cases import generation, protection
    from american_run import count, digest, kept
    from spelling_pilot import model, render, root

    path = root / f"{SELECTED}.gguf"
    cases = {c["id"]: c for c in generation("confirmation") + protection("confirmation")}
    flags = "--device none -ngl 0 --no-repack -t 8 -c 1024 --no-warmup --no-conversation --no-escape"
    flags += " --no-display-prompt --temp 0 -n 80"
    rows = []
    for name in STOCK:
        c = cases[f"con-{name}"]
        for arm, extra in (("base", []), ("adapter", ["--lora", str(path)])):
            args = ["llama-completion", "-m", str(model), *flags.split(), "-p", render(c["turns"]), *extra]
            out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
            text = out.replace("[end of text]", "").strip()
            row = dict(id=c["id"], arm=arm, text=text, **count(text))
            rows.append(row | (dict(kept=kept(dict(c, text=text))) if c["mode"] else {}))
    body = dict(adapter=digest(path), runtime="stock llama-completion, CPU, greedy", rows=rows)
    (root / "stock.json").write_text(json.dumps(body, indent=2))


def publish():
    from american_run import constant_push, session
    from spelling_pilot import root

    arrays = {}
    for part in SELECTED.split("+"):
        layer, x = part.split("x")
        ((a, b),) = constant_push(f"linear_attn_out-{layer}#0", float(x[:-1]), guard=True).values()
        arrays[f"reader-{layer}"] = a[0].astype(np.float32)
        arrays[f"writer-{layer}"] = b[:, 0].astype(np.float32)
    np.savez_compressed(RESULTS / "calibration.npz", **arrays)
    names = ["splits", "confirmation", "seal", "seal2", "stock", "uncertainty", "pilot-margins"]
    for n in names:
        (RESULTS / f"{n}.json").write_bytes((root / f"{n}.json").read_bytes())
    for path in [root / "pilot.jsonl", *root.glob("eval-*.jsonl")]:
        (RESULTS / path.name).write_bytes(path.read_bytes())
    session().commons.export(RESULTS / "commons")


if __name__ == "__main__":
    if sys.argv[1] == "rebuild":
        with open(sys.argv[2], "xb") as f:
            f.write(rebuild())
    else:
        dict(stock=stock, publish=publish)[sys.argv[1]]()
