import numpy as np
from latch_cases import REFINEMENT
from latch_collect import model, root
from qwen4_probe import open_probe

if __name__ == "__main__":
    with open_probe(model) as q:
        q.context("observe")
        q.layer(38)
        for i, text in enumerate(REFINEMENT):
            ids = q.encode(text, prompt=True)
            q.step(ids, start=True)
            np.savez(root / f"r{i}.npz", ids=ids, hc_mixed=q.dump()["hc_mixed"])
