"""Secondary experiment. Use the frozen transition mechanism to gate the arithmetic handshake."""

import hashlib
import json

from gguf_handshake import prompt
from latch_build import build
from latch_cases import RESET, SET
from latch_collect import model, root
from qwen4_probe import EOS, open_probe

from aivudu.handshake import compile_handshake

EXAMPLES = ((2, 3), (6, 7), (12, 14), (33, 17))
TEST = ((8, 9), (21, 46))


def request(event, pair):
    return event + "\n" + prompt(*pair)


def main():
    latch = build(True)
    memory = root / "arithmetic-memory.gguf"
    path = root / "arithmetic.gguf"
    with open_probe(model) as q:
        active = []
        quiet = []
        q.context("observe")
        q.layer(38)
        for pair in EXAMPLES:
            for event in (SET, RESET):
                q.step(q.encode(request(event, pair), prompt=True), start=True)
                x = q.dump()["hc_mixed"].reshape(-1, 2048)
                active.append(x[-1])
                quiet.extend(x[:-1])
        q.layer(-1)
        latch = latch.with_read_port(active, quiet)
        memory.write_bytes(latch.gguf(boost=0.08))
        q.context("observe", memory)

        def inputs(event):
            return [q.encode(request(event, p), prompt=True) for p in EXAMPLES]

        handoff = compile_handshake(
            q,
            [q.encode("Sum:"), q.encode("\nDouble:")],
            inputs(SET),
            protect=inputs(RESET),
            stop=EOS,
            breaks=q.encode("\n"),
            max_native=12,
        )
        path.write_bytes(latch.gguf(boost=0.08, output=(handoff.readers, handoff.writers)))
        report = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), construction=EXAMPLES, trials=[])
        for pair in TEST:
            for event in (SET, RESET):
                text = request(event, pair)
                q.context("generate")
                base = q.generate(text, limit=24)
                q.context("generate", path)
                actual = q.generate(text, limit=24)
                expected = f"Sum: {sum(pair)}\nDouble: {2 * sum(pair)}<|im_end|>"
                ok = actual[1] == expected if event == SET else actual[0] == base[0]
                print(text, base[1], actual[1], ok, flush=True)
                report["trials"].append(dict(prompt=text, base=base, actual=actual, ok=ok))
        (root / "arithmetic.json").write_text(json.dumps(report, indent=2) + "\n")


def audit():
    """Check the exported handshake via the CLI and transfer only its latch coordinate."""
    import os
    import subprocess

    from latch_verify import reg

    path = root / "arithmetic.gguf"
    report = json.loads((root / "arithmetic.json").read_text())
    if report["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("arithmetic adapter changed")
    for row in report["trials"]:
        result = subprocess.check_output(
            ["examples/try_gguf.sh", model, row["prompt"], path],
            env=dict(os.environ, AIVUDU_MAX_TOKENS="24"),
            text=True,
        ).rstrip("\n")
        row["stock"] = result
        row["stock_matches"] = result == row["actual"][1].replace("<|im_end|>", " [end of text]")
    with open_probe(model) as q:
        q.context("observe", path)
        q.layer(reg.layer)
        for i, pair in enumerate(TEST):
            prompts = [q.encode(request(event, pair), prompt=True) for event in (SET, RESET)]
            j = prompts[0].index(q.encode(prompt(*pair))[0])
            assert prompts[0][j:] == prompts[1][j:]
            state = []
            for ids in prompts:
                q.step(ids[:j], start=True)
                state.append(reg.read(q.dump()["new_state"]))
            for b, ids in enumerate(prompts):
                q.step(ids[:j], start=True)
                q.patch(reg.head, reg.value, reg.key, state[1 - b])
                tokens = []
                for k in range(24):
                    _, logits = q.step(ids[j:] if k == 0 else tokens[-1:])
                    tokens.append(int(logits.argmax()))
                    if tokens[-1] == EOS:
                        break
                row = report["trials"][2 * i + b]
                row.update(
                    original=state[b],
                    donor=state[1 - b],
                    swapped=tokens,
                    follows_donor=tokens == report["trials"][2 * i + 1 - b]["actual"][0],
                )
    (root / "arithmetic.json").write_text(json.dumps(report, indent=2) + "\n")
    for row in report["trials"]:
        print(row["ok"], row["stock_matches"], row["follows_donor"])


if __name__ == "__main__":
    import sys

    if "--audit" in sys.argv:
        audit()
    else:
        main()
