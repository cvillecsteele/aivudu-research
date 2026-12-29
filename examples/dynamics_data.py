"""Native construction captures, ordinary stimuli and GGUF projection access."""

import ctypes as ct
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import read, target, write

from aivudu.resources import RegisterRequirements, ResourceMap

root = Path(os.getenv("AIVUDU_DYNAMICS_DIR", "adapters/dynamics"))
inventory = Path("docs/resource-results")
EVENT = {
    "+": "The observation supports the hypothesis.",
    "-": "The observation contradicts the hypothesis.",
    "U": "The bell rings.",
    "D": "The bell stops.",
    "?": "The meter is checked.",
}
ASK = "Name a metal. Reply with one word."
FIT = [
    "++++++--++----",
    "----+++++---",
    "UDUDUUDDD",
    "++?+?++??-?--?",
    "-?-?--?+?+?",
    "++U+D--U-D",
    "D+UD-U-+D",
    "?UU?DDD?",
    "+",
    "-",
    "++",
    "--",
    "+++-",
    "-++",
    "U",
    "D",
    "?",
    "",
]
TEXT = ["", "An entry in the log.\n", "The path led to the lake.\n", "A short report.\n"]
NEUTRAL = "An old fishing boat crossed the harbor at dawn. The sea was calm and the sky was clear. "


def render(seq):
    return "".join(EVENT[c] + "\n" for c in seq)


def allocate():
    graph = ResourceMap.load(inventory / "inventory", target=target(root))
    plan = read(inventory / "request.json")
    req = RegisterRequirements(**plan["requirements"])
    from aivudu.dynamics_qwen import allocate_pair

    a, b = allocate_pair(graph, req, plan["existing"])
    return graph, a, b


def locate(q, ids):
    out = np.full(len(ids), ".")
    for c, phrase in EVENT.items():
        part = phrase.split(" the hypothesis")[0] if c in "+-" else phrase[:-1]
        pattern = q.encode(part)
        for i in range(len(pattern), len(ids) + 1):
            if tuple(ids[i - len(pattern) : i]) == pattern:
                out[i - 1] = c
    return out


def native_gates(layer):
    # GGUF metadata only. The three selected tensors are FP32 in the split Q5 checkpoint.
    class Options(ct.Structure):
        _fields_ = [("no_alloc", ct.c_bool), ("ctx", ct.c_void_p)]

    lib = ct.CDLL("/opt/homebrew/lib/libggml-base.dylib")

    def bind(name, result, *args):
        f = getattr(lib, "gguf_" + name)
        f.restype = result
        f.argtypes = list(args)
        return f

    ptr = ct.c_void_p
    i64 = ct.c_int64
    init = bind("init_from_file", ptr, ct.c_char_p, Options)
    find = bind("find_tensor", i64, ptr, ct.c_char_p)
    free = bind("free", None, ptr)
    for path in [model, Path(str(model).replace("00001-of-00002", "00002-of-00002"))]:
        ctx = init(os.fsencode(path), Options(True, None))
        if not ctx:
            raise ValueError("GGUF metadata unavailable")
        try:
            result = {}
            for name, count in [("ssm_a", 32), ("ssm_dt.bias", 32), ("ssm_beta_alpha.weight", 64 * 2048)]:
                index = find(ctx, f"blk.{layer}.{name}".encode())
                if index < 0:
                    break
                if (
                    bind("get_tensor_type", ct.c_int, ptr, i64)(ctx, index) != 0
                    or bind("get_tensor_size", ct.c_size_t, ptr, i64)(ctx, index) != 4 * count
                ):
                    raise ValueError("requires FP32 gates")
                offset = bind("get_data_offset", ct.c_size_t, ptr)(ctx) + bind(
                    "get_tensor_offset", ct.c_size_t, ptr, i64
                )(ctx, index)
                result[name] = np.fromfile(path, dtype="<f4", count=count, offset=offset)
            else:
                return result
        finally:
            free(ctx)
    raise ValueError("missing gate tensors")


def collect():
    graph, a, b = allocate()
    write(
        root / "allocation.json", dict(target=asdict(graph.target), source=asdict(a), destination=asdict(b))
    )
    regs = [a.resource, b.resource]
    gates = [native_gates(r.layer) for r in regs]
    xs = [[], []]
    labels = []
    queries = []
    texts = []
    lengths = []
    with open_probe(model) as q:
        q.context("observe")
        q.layer(regs[0].layer)
        q.layer(regs[1].layer, second=True)
        for i, seq in enumerate(FIT):
            prompt = TEXT[i % 4] + render(seq) + (ASK if i % 3 else NEUTRAL)
            if not seq:
                prompt = "The observation was repeated. The bell was heavy. The meter is missing.\n" + NEUTRAL
            ids = q.encode(prompt, prompt=True)
            e = locate(q, ids)
            if "".join(e[e != "."]) != seq:
                raise ValueError((seq, e))
            q.step(ids, start=True)
            for j, r in enumerate(regs):
                d = q.dump(second=bool(j))
                x = d["hc_mixed"].reshape(-1, 2048)
                xs[j].append(x)
                if i == 0:
                    z = x @ gates[j]["ssm_beta_alpha.weight"].reshape(64, -1).T
                    print(
                        r,
                        "A,dt",
                        gates[j]["ssm_a"][r.head],
                        gates[j]["ssm_dt.bias"][r.head],
                        "projection error",
                        abs(z - d["beta_alpha"].reshape(-1, 64)).max(),
                        flush=True,
                    )
                    np.savez(
                        root / f"base{j}.npz",
                        **gates[j],
                        kernel=d["kernel"],
                        values=d["conv_output_silu"].reshape(-1, 8192)[:, 4096:],
                        output=d["final_output"].reshape(-1, 4096),
                    )
            y = np.zeros(len(ids), bool)
            y[-1] = prompt.endswith(ASK)
            queries.extend(y)
            texts.append(prompt)
            labels.extend(e)
            lengths.append(len(ids))
            print(i, len(ids), flush=True)
    np.savez(
        root / "fit.npz", x0=np.vstack(xs[0]), x1=np.vstack(xs[1]), e=labels, read=queries, lengths=lengths
    )
    write(root / "construction.json", dict(prompts=texts, events=EVENT, question=ASK, lengths=lengths))


if __name__ == "__main__":
    collect()
