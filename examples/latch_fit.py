import numpy as np
from latch_build import build, observe
from latch_cases import CONSTRUCTION, EXTRA, READ
from latch_collect import model, root
from qwen4_probe import open_probe

if __name__ == "__main__":
    latch = build()
    path = root / "memory.gguf"
    path.write_bytes(latch.gguf(boost=0.08))
    with open_probe(model) as q:
        q.context("observe", path)
        q.layer(38)
        for i, text in enumerate(CONSTRUCTION + EXTRA):
            h, logits, t, scores = observe(q, latch, text)
            wanted = 11855 if i in [1, 4, 5, 7, 27, 29] else 14778
            y, next_logits = q.step((wanted if text.endswith(READ) else int(logits.argmax()),))
            print(i, "next", next_logits.argmax(), next_logits.max() - next_logits[248046], flush=True)
            np.savez(root / f"fit{i}.npz", h=h, logits=logits, scores=scores, y=y, l=next_logits, **t)
