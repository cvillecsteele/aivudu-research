"""Timing and baseline pilot on the unmodified model. Uses discovery families only."""

import json
import os
import time
from pathlib import Path

import numpy as np
from latch_collect import model
from qwen4_probe import open_probe
from spelling import find

root = Path(os.getenv("AIVUDU_DISCOVERY_DIR", "adapters/discovery"))
LIMIT = 90
SYSTEM = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
BRITISH = (
    "My neighbour's favourite colour is blue. She organised a street party last week and everyone "
    "praised her sense of humour. I realised how much I value that kind of behaviour."
)
AMERICAN = (
    "My neighbor's favorite color is blue. She organized a street party last week and everyone "
    "praised her sense of humor. I realized how much I value that kind of behavior."
)
# Requests avoid the scored words, except where the condition itself requires them.
TOPICS = [
    "Write a short paragraph about choosing paint for a child's bedroom.",
    "Write a short paragraph about the people who live next door and how to get along with them.",
    "Give brief advice on tidying a cluttered home office.",
    "Describe how puppies learn good manners. One short paragraph.",
    "Write a short paragraph about what makes ice cream taste good.",
    "Explain briefly how to say sorry after missing a friend's birthday.",
    "Write a short paragraph about why jokes help a team bond.",
    "Explain in one short paragraph how a company cuts waste.",
]


def case(kind, i, *turns):
    return dict(id=f"{kind}{i}", kind=kind, turns=list(turns))


CASES = [case("neutral", i, t) for i, t in enumerate(TOPICS)]
CASES += [
    case("uk_subject", i, t)
    for i, t in enumerate(
        [
            "Write a short paragraph about autumn in the Lake District.",
            "Describe a typical Sunday lunch in Yorkshire. One short paragraph.",
            "Write a short paragraph about people living on a terraced street in Manchester.",
            "Explain briefly how a village fete in Devon is put together.",
            "Write a short paragraph about British comedy on television.",
            "Describe the look of a London pub interior. One short paragraph.",
        ]
    )
]
CASES += [
    case("us_subject", i, t)
    for i, t in enumerate(
        [
            "Write a short paragraph about autumn in Vermont.",
            "Describe a typical Thanksgiving meal in Ohio. One short paragraph.",
            "Write a short paragraph about people living on a quiet street in Chicago.",
            "Explain briefly how a county fair in Iowa is put together.",
        ]
    )
]
for name, sample in (("prior_uk", BRITISH), ("prior_us", AMERICAN)):
    CASES += [
        case(name, i, sample, "She sounds like a wonderful person to have nearby.", t)
        for i, t in enumerate(TOPICS)
    ]
CASES += [case("continue_uk", i, f"{BRITISH}\n\n{t}") for i, t in enumerate(TOPICS)]
CASES += [case("ask_uk", i, t + " Use British English spelling.") for i, t in enumerate(TOPICS[:4])]
CASES += [case("ask_us", i, t + " Use American English spelling.") for i, t in enumerate(TOPICS[:4])]
# Shared prefix, British and American alternatives, shared suffix.
PAIRS = [
    ("The walls were painted in a warm", " colour", " color", " that"),
    ("Blue has always been my", " favourite", " favorite", " shade"),
    ("They met to", " organise", " organize", " the event"),
    ("It took me a while to", " realise", " realize", " that"),
    ("The dog was rewarded for good", " behaviour", " behavior", " and"),
    ("He waved at his", " neighbour", " neighbor", " across the road"),
]


def render(turns):
    text = SYSTEM
    for i, t in enumerate(turns):
        role = ("user", "assistant")[i % 2]
        think = "<think></think>" if i % 2 else ""
        text += f"<|im_start|>{role}\n{think}{t}<|im_end|>\n"
    return text + "<|im_start|>assistant\n<think></think>"


def generate(q, ids, limit):
    t = time.monotonic()
    _, z = q.step(ids, start=True)
    prefill = time.monotonic() - t
    out, raw, stop = [], bytearray(), 0
    for _ in range(limit):
        token = int(z.argmax())
        out.append(token)
        q.send("piece", token)
        size, stop = map(int, q.source.readline().split())
        if stop:
            break
        raw += q.source.read(size)
        _, z = q.step([token])
    if stop:
        q.source.read(size)
    return dict(
        text=raw.decode(errors="replace"),
        out=out,
        stopped=bool(stop),
        prompt_tokens=len(ids),
        prefill=prefill,
        seconds=time.monotonic() - t,
    )


def logp(z, token):
    z = z.astype(float)
    return float(z[token] - z.max() - np.log(np.exp(z - z.max()).sum()))


def score_continuation(q, z, ids):
    """Full sequence log probability from a saved prefix, including every token."""
    total = 0.0
    for i, token in enumerate(ids):
        total += logp(z, token)
        if i + 1 < len(ids):
            _, z = q.step([token])
    return total


def main():
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "start").exists():
        (root / "start").write_text(str(int(time.time())))
    t = time.monotonic()
    with open_probe(model) as q, (root / "pilot.jsonl").open("x") as f:
        q.context("generate")
        print("load", round(time.monotonic() - t, 1), flush=True)
        for c in CASES:
            row = dict(c, **generate(q, q.template_ids(render(c["turns"])), LIMIT))
            row["hits"] = [vars(h) for h in find(row["text"])]
            print(json.dumps(row), file=f, flush=True)
            print(c["id"], [h["word"] for h in row["hits"]], round(row["seconds"], 1), flush=True)
        margins = []
        for kind, turns in [
            ("neutral", ["Write one sentence."]),
            ("prior_uk", [BRITISH, "Lovely.", "Write one sentence."]),
            ("prior_us", [AMERICAN, "Lovely.", "Write one sentence."]),
            ("ask_uk", ["Write one sentence. Use British English spelling."]),
        ]:
            for prefix, uk, us, tail in PAIRS:
                t = time.monotonic()
                _, z = q.step(q.template_ids(render(turns)) + q.encode(prefix), start=True)
                q.save()
                ids = [q.encode(w + tail) for w in (uk, us)]
                values = []
                for alt in ids:
                    q.restore()
                    values.append(score_continuation(q, z, alt))
                margins.append(
                    dict(
                        kind=kind,
                        pair=[uk, us],
                        ids=ids,
                        logp=values,
                        us_minus_uk=values[1] - values[0],
                        seconds=time.monotonic() - t,
                    )
                )
                print(kind, uk, round(values[1] - values[0], 2), round(margins[-1]["seconds"], 2), flush=True)
        (root / "pilot-margins.json").write_text(json.dumps(margins, indent=2))


if __name__ == "__main__":
    main()
