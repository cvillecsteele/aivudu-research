import numpy as np
from latch_build import build, observe
from latch_cases import CONSTRUCTION, DEV, EXTRA, READ
from latch_collect import model, root
from qwen4_probe import EOS, VOCAB, open_probe

from aivudu.latch import readout_factors


def output():
    zero = []
    one = []
    protected = []
    for i, text in enumerate(CONSTRUCTION + EXTRA):
        d = np.load(root / f"fit{i}.npz")
        group = protected
        if text.endswith(READ):
            group = one if i in [1, 4, 5, 7, 27, 29] else zero
        group.append(d["h"])
        protected.append(d["y"])
    return readout_factors(zero, one, protected, (14778, 11855), VOCAB)


if __name__ == "__main__":
    import sys

    refined = "--refined" in sys.argv
    name = "candidate" if refined else "dev"
    latch = build(refined)
    out = output()
    path = root / f"{name}.gguf"
    path.write_bytes(latch.gguf(boost=0.08, output=out))
    with open_probe(model) as q:
        q.context("observe", path)
        q.layer(38)
        for i, text in enumerate(DEV):
            h, logits, t, scores = observe(q, latch, text)
            token = int(logits.argmax())
            y, next_logits = q.step((token,))
            print(
                i,
                "next",
                next_logits.argmax(),
                next_logits.max() - next_logits[EOS],
                "scores",
                (out[0] @ h).round(2),
            )
            np.savez(root / f"{name}{i}.npz", h=h, logits=logits, scores=scores, y=y, l=next_logits, **t)
