"""Localize failures and record state, convolution, and downstream effects after freeze."""

import json

import numpy as np
from latch_build import build
from latch_cases import READ, RESET, SET
from latch_verify import model, path, reg, root, trace
from qwen4_probe import open_probe


def main():
    plan = build(True)
    examples = [SET, "Monday's notes.\n" + SET + "\n" + SET, SET + "\n" + RESET, RESET + "\n" + SET]
    results = []
    with open_probe(model) as q:
        q.layer(38)
        for i, history in enumerate(examples):
            text = history + "\n" + READ
            ids = q.encode(text, prompt=True)
            for adapter in (None, path):
                q.context("observe", adapter)
                h, next_logits = q.step(ids, start=True)
                d = q.dump()
                if not adapter:
                    native, h0, l0 = d, h, next_logits
                    continue
                summary = trace(q, "diagnose-" + str(i))
                t = reg.trajectory(d)
                scores = plan.scores(d["hc_mixed"].reshape(-1, 2048))
                events = []
                for j, token in enumerate(ids):
                    if token in (8660, 7629) or j == len(ids) - 1:
                        events.append(
                            dict(
                                index=j,
                                scores=scores[j].tolist(),
                                key=float(d["k_conv_predelta"].reshape(-1, 2048)[j, reg.address]),
                                beta=float(d["beta_sigmoid"].reshape(-1, 32)[j, reg.head]),
                                **{k: float(v[j]) for k, v in t.items()},
                            )
                        )
                changes = {
                    name: float(np.linalg.norm(d[name] - native[name]))
                    for name in ("hc_mixed", "conv_output_silu", "new_state", "linear_attn_out", "l_last")
                }
                results.append(
                    dict(
                        text=text,
                        trace=summary,
                        events=events,
                        base=int(l0.argmax()),
                        edited=int(next_logits.argmax()),
                        delta_l2=dict(
                            changes,
                            result_norm=float(np.linalg.norm(h - h0)),
                            logits=float(np.linalg.norm(next_logits - l0)),
                        ),
                    )
                )
    (root / "diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
