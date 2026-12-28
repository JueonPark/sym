"""Positive dispatch controls, exhaustive safety, Nsight and guard costs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from reloc_torch import D2HAdmission
from reloc_torch.cache import lookup_handle
from reloc_torch.compiler import CompilerClient
from reloc_torch.d2h_profile import D2HProfile, descriptors, digest
from reloc_torch.diagnostics import Diagnostics
from reloc_torch.recipe import D2HByteRecipe
from .admission import Observed
from .admission_report import check_action
from .benchmark import _check
from .calibrate import conversion, target
from .protocol import EXECUTION, OPTIONS


def synthetic(shape, scale, winner):
    # A test-only cost table exercises positive admission even when real
    # measurements favor keeping FX. Never mix it into quality results.
    artifact = CompilerClient.from_environment().compile(D2HByteRecipe(shape, scale, 0))
    rows = descriptors(artifact.program)
    for name, row in rows.items():
        cost = 15 if name == winner else 120
        row.update(cold=[cost]*7, warm=[cost]*7)
    case = dict(plan_hex=artifact.plan.hex(), graph=digest(torch.fx.symbolic_trace(conversion(0, scale)).code),
                shape=list(shape), strides=[shape[1], 1], scale=scale, original_cut=0, rows=rows)
    return D2HProfile.build(target=target(), execution=EXECUTION, cases=[case],
                            provenance={"rounds": list("abcdefg")})


def incremental(entry, x):
    stats = Diagnostics()
    key = "a"*32
    stats.record_decision(dict(decision_id=key, action="choose", decision_cache="miss",
                               observed=dict(row_id=None, executions=0, bytes=0, dispatches={}, fallbacks={})),
                          "miss", admission=True)
    row = entry.d2h_selection
    times = []
    for i in range(2020):
        pair = {}
        for enabled in (bool(i % 2), not i % 2):
            start = perf_counter_ns()
            if enabled and entry.d2h_guard.check(x, entry.runtime):
                raise RuntimeError("positive control failed guard")
            stats.record_d2h(row, row["expected_bytes"], key if enabled else None)
            pair["admit" if enabled else "compat"] = (perf_counter_ns() - start) / 1000
        times.append(pair)
    return times[20:]


def controls(trace):
    records = {}
    shape = (256, 256)
    for scale in (127, 255):
        torch._dynamo.reset()
        x = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.float16).reshape(shape)
        fn = conversion(0, scale)
        expected = fn(x)
        with ExitStack() as stack:
            for mode, winner in (("retained", None), ("triton", "triton_pack.v1@5/pageable"),
                                 ("staged", "torch_stages.v1@4/pageable"), ("transparent", None)):
                label = f"{mode}_{scale}"
                if mode == "transparent":
                    run = torch.compile(conversion(5, scale), **OPTIONS)
                else:
                    profile = synthetic(shape, scale, winner) if winner else None
                    backend = Observed(compute_backend="inductor", d2h_admission=D2HAdmission(
                        profile=profile, state="warm", context="isolated_inference"))
                    stack.callback(backend.close)
                    run = torch.compile(fn, **(OPTIONS | dict(backend=backend)))
                held = run(x)
                _check(label, held, expected)
                torch.cuda.synchronize()
                with torch.cuda.nvtx.range(label):
                    result = run(x)
                    torch.cuda.synchronize()
                _check(label, result, expected)
                _check(label, held, expected)
                if held.data_ptr() == result.data_ptr():
                    raise RuntimeError("output alias")
                item = records[label] = dict(output_sha256=hashlib.sha256(result.numpy().tobytes()).hexdigest(),
                    expected_bytes=x.numel()*dict(retained=2, triton=1, staged=4, transparent=1)[mode])
                if mode != "transparent":
                    item.update(backend.observation())
                    check_action(item, 2)
                    if item["decision"]["selected_id"] != winner:
                        raise RuntimeError("control row mismatch")
                    if not trace and winner:
                        item["pairs"] = incremental(lookup_handle(backend.handles[0]), x)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if args.trace:
            torch.cuda.cudart().cudaProfilerStart()
        try:
            result = controls(args.trace)
        finally:
            if args.trace:
                torch.cuda.cudart().cudaProfilerStop()
    with (args.directory / ("trace.json" if args.trace else "controls.json")).open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
