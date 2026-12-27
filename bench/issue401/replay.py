"""Replay #400's provisional heuristic against stored forced-arm samples, without a GPU."""
import json
from pathlib import Path
from statistics import median

from reloc_torch.compiler import CompilerClient
from reloc_torch.d2h import D2HPolicy, choose
from reloc_torch.recipe import D2HByteRecipe


HISTORICAL = Path(__file__).resolve().parents[2] / "docs/qualification/d2h-bytes/results.json"
CAP_MIB = {(3, 720, 1280): 12, (3, 1440, 2560): 48, (3, 2160, 3840): 96}


def replay(cases):
    compiler = CompilerClient.from_environment()
    results = []
    for case in cases:
        shape = tuple(case["shape"])
        arms = case["arms"]
        plan = compiler.compile(D2HByteRecipe(shape, 255, 0))
        default, rows = choose(plan, D2HPolicy(), triton=True)
        if default != arms["auto"]["selected"] or rows != arms["auto"]["candidates"]:
            raise ValueError(f"{shape} no longer reproduces the #400 heuristic")

        policy = D2HPolicy(max_device_bytes=CAP_MIB[shape] << 20, allow_triton=False)
        selected, rows = choose(plan, policy, triton=True)
        times = {}
        for row in rows:
            if row["reason"] is not None:
                continue
            cut = row["cut"]
            arm = arms[f"cut{cut}"]
            if (arm["selected"] != row or arm["fallbacks"] or arm["original_cut"] != 0
                    or arm["pinned"] or arm["d2h_bytes"] != row["expected_bytes"]):
                raise ValueError(f"{shape} mismatched forced arm cut{cut}")
            times[cut] = median(arm["conversion"]["ms"])
        if set(times) != set(range(5)) or selected is None:
            raise ValueError(f"{shape} expected eligible cuts 0–4")

        best = min(times, key=times.get)
        pick = selected["cut"]
        results.append(dict(shape=shape, cap_mib=CAP_MIB[shape], eligible_cuts=sorted(times),
                            selected_cut=pick, estimated_ms=selected["estimated_us"] / 1000,
                            selected_forced_ms=times[pick], best_cut=best, best_forced_ms=times[best],
                            path_regret_pct=100 * (times[pick] / times[best] - 1),
                            original_ms=median(arms["inductor_host"]["conversion"]["ms"])))
    return results


if __name__ == "__main__":
    print(json.dumps({"offline_forced_replay": replay(json.loads(HISTORICAL.read_text())["sizes"])},
                     indent=2))
