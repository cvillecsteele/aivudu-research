import os
import time
from pathlib import Path

import numpy as np
from latch_cases import CONSTRUCTION
from qwen4_probe import open_probe

root = Path(os.environ.get("AIVUDU_LATCH_DIR", "adapters/latch"))
model = Path(
    os.environ.get("AIVUDU_MODEL", Path.home() / "models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf")
)
if __name__ == "__main__":
    root.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    with open_probe(model) as q:
        q.context("observe")
        q.layer(38)
        for i, text in enumerate(CONSTRUCTION):
            ids = q.encode(text, prompt=True)
            h, logits = q.step(ids, start=True)
            rows = q.dump()
            print(i, len(ids), time.monotonic() - t)
            np.savez(root / f"c{i}.npz", ids=ids, h=h, logits=logits, **rows)
        from aivudu.gguf import lora_gguf

        x = np.load(root / "c1.npz")["hc_mixed"].reshape(-1, 2048)[19]
        a = x[None, :] / (x @ x)
        b = np.zeros((12288, 1))
        b[2048 + 13 * 128 + 73] = 100.0
        path = root / "roundtrip.gguf"
        path.write_bytes(lora_gguf({"blk.38.attn_qkv_gate.weight": (a, b)}, architecture="qwen4exp"))
        q.context("observe", path)
        q.step(q.encode(CONSTRUCTION[1], prompt=True), start=True)
        edited = q.dump()
        baseline = np.load(root / "c1.npz")
        delta = (edited["linear_attn_qkvz"] - baseline["linear_attn_qkvz"]).reshape(-1, 12288)
        state = (edited["new_state"] - baseline["new_state"]).reshape(32, -1)
        print("roundtrip", delta[19].max(), np.linalg.norm(state, axis=1))
        np.savez(root / "roundtrip.npz", delta=delta, state=state)
