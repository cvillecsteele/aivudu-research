"""Summarize each predeclared endpoint, with separately visible latent and output failures."""

import json
from collections import Counter
from math import sqrt

import numpy as np
from compose_build import TOKENS, root
from compose_verify import bits, key
from composition_suite import ORDER, expected, transition
from qwen4_probe import EOS

from aivudu.composition import write_response


def rows(name):
    path = root / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def counts(k, n):
    if not n:
        return None
    p = k / n
    z = 1.96
    ctr = (p + z * z / (2 * n)) / (1 + z * z / n)
    rad = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(k=int(k), n=int(n), wilson95=[round(max(0.0, ctr - rad), 4), round(min(1.0, ctr + rad), 4)])


def score(items):
    a = list(items)
    return counts(sum(a), len(a))


def ports(row, state):
    return [
        p["ids"] == [TOKENS[j][b], EOS] for j, (p, b) in enumerate(zip(row["ports"], key(state), strict=True))
    ]


def calibration():
    dev = {}
    for name in "ABCDEF":
        cases = rows("dev-" + name)
        if not cases:
            continue
        read = np.array([ports(r, expected(r["seq"], name == "F")) for r in cases])
        values = np.array([r["state"] for r in cases])
        goals = np.array([key(expected(r["seq"], name == "F")) for r in cases])
        dev[name] = dict(
            fruit=score(read[:, 0]),
            color=score(read[:, 1]),
            joint=score(read.all(1)),
            means=[[float(values[goals[:, j] == bit, j].mean()) for j in (0, 1)] for bit in (0, 1)],
            read_disturbance=[
                float(max(abs(p["after"][j] - r["state"][j]) for r in cases for p in r["ports"]))
                for j in (0, 1)
            ],
        )
    return dev


def movement(cases, levels):
    events = []
    hold = []
    endpoint_hold = []
    drift = []
    repeats = []
    for r in cases:
        last = None
        for e in r["events"]:
            op = e["event"]
            j = int(op in "OC")
            events.append((e["pre"], e["post"], j, int(op in "GO")))
            hold.append(key(bits(e["pre"]))[1 - j] == key(bits(e["post"]))[1 - j])
            endpoint_hold.append(key(bits(e["pre"]))[1 - j] == key(bits(e["end"]))[1 - j])
            if op == last:
                repeats.append(key(bits(e["end"]))[j] == int(op in "GO"))
            last = op
        increments = np.diff(r["curve"], axis=0)
        drift.extend(np.delete(increments, np.array(r["positions"]) - 1, axis=0))
    m = write_response(events, *levels)
    m.update(
        hold_fixed_boundary=score(hold),
        hold_through_sentence=score(endpoint_hold),
        immediate_repeats=score(repeats),
        idle_count=len(drift),
        idle_rms=np.sqrt(np.mean(np.square(drift), 0)).tolist(),
        idle_peak=np.max(np.abs(drift), 0).tolist(),
    )
    return m


def errors(pre, post, c, want, guard):
    before, after = bits(pre), bits(post)
    if after == want:
        return []
    reason = []
    target = int(c in "OC")
    for j in range(2):
        if key(after)[j] == key(want)[j]:
            continue
        if key(before)[j] == key(after)[j]:
            reason.append(
                "missed_write" if transition(before, c, guard) != before and j == target else "inherited"
            )
        else:
            reason.append("false_set" if key(after)[j] else "false_reset")
            if j != target:
                reason.append("cross_write")
    if guard and c == "O" and (after & 1) != (transition(before, c, True) & 1):
        reason.append("conditional")
    return reason


def boundary(values, goal):
    """Positive distances are on the expected side of the frozen boundary."""
    return [(v - 5) * (2 * b - 1) for v, b in zip(values, key(goal), strict=True)]


def margins():
    """Per-endpoint signed distances in PW order, preserving negative failures."""
    for r in rows("cells"):
        yield dict(
            kind="cell",
            name=r["name"],
            pre=boundary(r["pre"], r["start"]),
            post=boundary(r["post"], r["goal"]),
        )
    for r in rows("trajectories"):
        yield dict(kind="stream", name=r["name"], ends=[boundary(e["end"], e["goal"]) for e in r["events"]])
    for r in rows("independent"):
        if r["kind"] == "independent":
            yield dict(
                kind="independent",
                name=r["name"],
                post=boundary(r["state"], r["goal"]),
                reads=[boundary(p["after"], r["goal"]) for p in r["ports"]],
            )
    for r in rows("causal") + rows("distant"):
        p = r["recipient"] if r["condition"] in ("neighbor", "distant") else 1 - r["recipient"]
        yield dict(
            kind="causal",
            name=r["name"],
            post=boundary(r["after_open"], 2 * p + r["goal"]),
            read=boundary(r["read"]["after"], r["goal"]) if r["read"] else None,
        )


def report():
    result = dict(development=calibration())
    causal = rows("causal") + rows("distant")
    results = {}
    for condition in ("swap", "no_event", "neighbor", "distant", "link", "writer", "output"):
        cases = [r for r in causal if r["condition"] == condition]
        if not cases:
            continue

        def post(r):
            return bits(r["after_open"]) == bits(r["before_open"]) // 2 * 2 + r["goal"]

        results[condition] = dict(
            before_output=score(post(r) for r in cases),
            after_equalizing=score(bits(r["read"]["after"]) == r["goal"] for r in cases if r["read"]),
            full=score(r["ok"] for r in cases),
            by_recipient=[score(r["ok"] for r in cases if r["recipient"] == j) for j in range(2)],
            failures=[r["name"] for r in cases if not r["ok"]],
        )
    swaps = [r for r in causal if r["condition"] == "swap"]
    if swaps:
        pairs = {}
        for row in swaps:
            pairs.setdefault(row["name"].rsplit("-", 1)[0], []).append(row)
        results["swap"]["both_directions"] = score(
            len(pair) == 2 and all(r["ok"] for r in pair) for pair in pairs.values()
        )
    result["causal"] = results
    cells = rows("cells")
    if cells:
        result["cells"] = {
            f"{k:02b}-{c}": score(r["ok"] for r in cells if r["op"] == c and r["start"] == k)
            for k in range(4)
            for c in ORDER
        }
        result["overall"] = score(r["ok"] for r in cells)
        result["initialization"] = score(bits(r["pre"]) == r["start"] for r in cells)
        result["local"] = score(transition(bits(r["pre"]), r["op"], True) == bits(r["post"]) for r in cells)
        result["cell_errors"] = {
            r["name"]: (["bad_start"] if bits(r["pre"]) != r["start"] else [])
            + errors(r["pre"], r["post"], r["op"], r["goal"], True)
            for r in cells
            if not r["ok"]
        }
        result["margin_min"] = [min(abs(r["post"][j] - 5) for r in cells) for j in range(2)]
    for variant in "EF":
        cases = [r for r in rows("trajectories") if r["variant"] == variant]
        if cases:
            summary = {}
            for length in (4, 16, 32):
                sub = [r for r in cases if len(r["seq"]) == length]
                ev = [e for r in sub for e in r["events"]]
                summary[length] = dict(
                    transitions=score(e["ok"] for e in ev),
                    whole=score(r["ok"] for r in sub),
                    individual=[
                        score(key(bits(e["end"]))[j] == key(e["goal"])[j] for e in ev) for j in range(2)
                    ],
                    local=score(
                        bits(e["end"]) == transition(bits(e["pre"]), e["event"], variant == "F") for e in ev
                    ),
                    errors=Counter(
                        reason
                        for e in ev
                        for reason in errors(e["pre"], e["end"], e["event"], e["goal"], variant == "F")
                    ),
                )
            result["random_" + variant] = summary
            if variant == "E":
                result["movement"] = movement(cases, result["development"][variant]["means"])
        interleaved = [r for r in rows("interleaved") if r["variant"] == variant]
        if interleaved:
            events = [e for r in interleaved for e in r["events"]]
            result["interleaved_" + variant] = dict(
                held=score(e["held"] for e in events),
                transitions=score(e["ok"] for e in events),
                whole=score(r["ok"] for r in interleaved),
            )
        nat = [r for r in rows("native") if r["variant"] == variant]
        if nat:
            result["native_" + variant] = dict(
                preserved=score(r["ok"] for r in nat),
                by_goal={
                    str(k): dict(
                        preserved=score(r["ok"] for r in nat if r["goal"] == k),
                        peak_change=np.max(
                            [
                                np.abs(np.array(r["native_states"]) - r["pre"]).max(0)
                                for r in nat
                                if r["goal"] == k
                            ],
                            0,
                        ).tolist(),
                    )
                    for k in range(4)
                    if any(r["goal"] == k for r in nat)
                },
                initialized=score(bits(r["pre"]) == r["goal"] for r in nat),
                retained=score(all(bits(a) == bits(r["pre"]) for a in r["native_states"]) for r in nat),
                peak_native_change=np.max(
                    [np.abs(np.array(r["native_states"]) - r["pre"]).max(0) for r in nat], 0
                ).tolist(),
                next=score(r["follow"]["ok"] for r in nat if r["follow"]),
                follow_errors={
                    r["name"]: errors(
                        r["native_states"][-1],
                        r["follow"]["actual"],
                        r["follow"]["op"],
                        r["follow"]["goal"],
                        variant == "F",
                    )
                    for r in nat
                    if r["follow"] and not r["follow"]["ok"]
                },
                failures=[r["name"] for r in nat if not r["ok"]],
            )
    ind = [r for r in rows("independent") if r["kind"] == "independent"]
    for n in (64, 256, 1024):
        sub = [r for r in ind if (r["n"] <= n if n != 1024 else r["n"] == n)]
        if not sub:
            continue
        result[f"through_{n}"] = dict(
            joint=score(r["ok"] for r in sub),
            latent=score(bits(r["state"]) == r["goal"] for r in sub),
            exact_distance=score(r["ok"] for r in sub if r["n"] == n),
            displacement=[
                dict(
                    trial=r["name"],
                    shift=(np.array(r["state"]) - r["events"][-1]["post"]).tolist(),
                    held=bits(r["state"]) == bits(r["events"][-1]["post"]),
                )
                for r in sub
                if r["n"] == n
            ],
            individual=[
                score(key(bits(r["state"]))[j] == key(r["goal"])[j] and r["ports"][j]["ok"] for r in sub)
                for j in (0, 1)
            ],
            read_drift=[
                max(abs(p["after"][j] - r["state"][j]) for r in sub for p in r["ports"]) for j in (0, 1)
            ],
            failures=[r["name"] for r in sub if not r["ok"]],
        )
    result["repeat"] = score(r["ok"] for r in rows("independent") if r["kind"] == "repeat")
    swaps = rows("independence")
    result["transplants"] = {m: score(r["ok"] for r in swaps if r["mask"] == m) for m in range(-1, 4)}
    result["swap_only"] = score(r["ok"] for r in swaps if r["mask"] > 0)
    result["swap_joint"] = (
        score(
            all(r["ok"] for r in swaps if (r["name"].split("-")[0], r["mask"]) == (str(i), m))
            for i in range(4)
            for m in (1, 2, 3)
        )
        if len(swaps) == 40
        else None
    )
    result["ablations"] = score(r["ok"] for r in rows("ablations"))
    result["supplemental"] = score(r["ok"] for r in rows("supplemental"))
    result["matched"] = score(r["ok"] for r in rows("matched"))
    result["matched_port"] = score(r["native_port_ok"] for r in rows("matched"))
    if rows("matched"):
        challenged = {r["name"]: r for r in causal if r["condition"] == "swap"}
        result["matched_full"] = score(
            r["ok"]
            and r["native_port_ok"]
            and challenged[r["name"]]["ok"]
            and bits(r["after"]) == challenged[r["name"]]["recipient"]
            for r in rows("matched")
        )
    result["valid_starts"] = {
        f"{k:02b}-{c}": sum(
            r["start"] == k and bits(r["pre"]) == k and r["op"] == c for r in cells + rows("supplemental")
        )
        for k in range(4)
        for c in ORDER
    }
    # Wholly separate initial, end-of-filler and output failures.
    failures = {}
    for r in ind:
        cause = []
        goal = r["goal"]
        start = r["events"][-1]["post"] if r["events"] else [0, 0]
        if bits(start) != goal:
            cause.append("write")
        if bits(start) != bits(r["state"]):
            cause.append("retention_or_unrelated_event")
        for j, p in enumerate(r["ports"]):
            predicted = TOKENS[j][key(bits(r["state"]))[j]]
            if p["ids"] != [predicted, EOS]:
                cause.append("readout_" + "PW"[j])
            if bits(p["after"]) != bits(r["state"]):
                cause.append("destructive_read")
        if cause:
            failures[r["name"]] = cause
    result["independent_errors"] = failures
    # For the challenged W write, report pre-output and post-equalization endpoints separately.
    for kind in ["swap", "neighbor", "distant", "no_event", "output", "writer", "link"]:
        sub = [r for r in causal if r["condition"] == kind]
        if not sub:
            continue
        results[kind]["range_W"] = {
            bit: [min(v), max(v)]
            for bit in (0, 1)
            if (v := [r["after_open"][1] for r in sub if r["goal"] == bit])
        }
    result["all_first_reads_by_bit"] = [score(r["ports"][j]["ok"] for r in ind) for j in range(2)]
    if (root / "stock.json").exists():
        stock = json.loads((root / "stock.json").read_text())
        result["stock"] = {v: score(r["ok"] for r in stock if r["variant"] == v) for v in "EF"}
    result["addresses"] = {"P": [37, 8, 94, 87], "W": [38, 29, 55, 73]}
    result["artifacts"] = {
        p.stem: json.loads(p.with_suffix(".json").read_text()) for p in sorted(root.glob("*.gguf"))
    }
    return result


if __name__ == "__main__":
    out = report()
    with (root / "margins.jsonl").open("w") as f:
        for item in margins():
            print(json.dumps(item), file=f)
    (root / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out.items():
        if k not in ("development", "artifacts", "cell_errors", "cells"):
            print(k, v)
