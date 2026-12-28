"""Compare CogVideoX row-scale uploads with the same intact Inductor graph."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from uuid import uuid4

import pyreloc
from reloc_torch.d2h_profile import digest
from .calibrate import target
from .placement import read, SAMPLES
from .protocol import ROUNDS, round_seed
from .shadow_report import distribution

FX = "intact_fx"
SYM = "typed.v1/h2d/cpu_stages_cuda_stages@0"
WARMUPS = 3
CHECKPOINT = "8fbb6a5e67c70885a8ed8e33df144ac61253e45977be5035fa18cfdf77d386c7"
MATCHED = "ff.net.0.proj"
WEIGHTS = {MATCHED: (7680, 1920), "ff.net.2": (1920, 7680),
           "attn1.to_q": (1920, 1920), "norm1.linear": (11520, 512)}
EXECUTION = dict(backend="inductor", fullgraph=True, dynamic=False, threads=8,
                 tokens=128, mode="inference", pinning="pinned", non_blocking=True,
                 stream="nondefault", completion="device_synchronized", state="warm")
COUNTERS = ("dispatches", "fallbacks", "typed_payload_bytes", "row_scale_kernel_launches",
            "row_scale_copy_calls", "row_scale_scratch_peak_bytes", "replaced_regions",
            "plan_compiles", "folded_executions", "native_executions")


def schedule(split):
    weights = (MATCHED,) if split == "fit" else WEIGHTS
    return {f"{endpoint}/{w}": WEIGHTS[w] for w in weights for endpoint in ("restore", "project")}


def payload(name):
    rows, cols = schedule("test")[name]
    return rows * (cols + 4)  # INT8 matrix and live FP32 scales.


def binding(name, identity):
    # The checkpoint and weight key fix the exact codes, scale revision and bias.
    return pyreloc.PlacementBinding(digest([name, schedule("test")[name]]), digest(identity))


def evidence_for(name, identity, prefix, medians):
    context = binding(name, identity).context("warm", payload(name))
    return [pyreloc.CompletedCost(context, row, f"{prefix}/{name}/{row}",
                                 lower_us=min(times), median_us=median(times), upper_us=max(times))
            for row, times in medians.items()]


def choose(name, identity, evidence):
    rows = [pyreloc.PlacementRow(row, "warm", payload(name)) for row in (FX, SYM)]
    return binding(name, identity).select(FX, rows, evidence)


def check_dispatch(name, stats):
    count = 1 + WARMUPS + SAMPLES
    if (stats["dispatches"] != {SYM.split("/")[-1]: count} or stats["fallbacks"]
            or stats["typed_payload_bytes"] != count * payload(name)
            or stats["row_scale_kernel_launches"] != count or stats["row_scale_copy_calls"] != 2*count
            or not 0 < stats["row_scale_scratch_peak_bytes"] <= 64 << 20
            or stats["replaced_regions"] != 1 or stats["plan_compiles"] != 1
            or stats["folded_executions"] != count or stats["native_executions"] != count):
        raise ValueError(f"unexpected row-scale execution in {name}: {stats}")


def check_blocks(blocks, test):
    keys = {FX, SYM, "eager"}
    if test:
        keys.add("auto")
    if (len(blocks) != SAMPLES or any(b.keys() != keys or not all(
            0 < t < math.inf for t in b.values()) for b in blocks)):
        raise ValueError("invalid completed samples")


def compare(cases, selected):
    if len(cases) != ROUNDS:
        raise ValueError("missing process")
    for c in cases:
        check_blocks(c["samples"], True)
        if not 0 < c["selection_us"] < math.inf:
            raise ValueError("invalid setup time")
    times, tails = {}, {}
    for arm in (FX, SYM, "auto", "eager"):
        stats = [distribution([b[arm] for b in c["samples"]]) for c in cases]
        times[arm] = distribution([s["median"] for s in stats])
        tails[arm] = [s["p95"] for s in stats]
    best = min((FX, SYM), key=lambda k: times[k]["median"])
    actual, fastest = times["auto"]["median"], times[best]["median"]
    # One static decision before compilation. Show its cost over an explicit horizon.
    amortized = median(median(b["auto"] for b in c["samples"]) + c["selection_us"]/SAMPLES
                       for c in cases)
    excess = {k: max(a-b-max(10, .05*b) for a, b in zip(tails["auto"], tails[k], strict=True))
              for k in (FX, SYM)}
    return dict(times_us=times, best=best, loss_us=actual-fastest, regret_pct=100*(actual/fastest-1),
                path_regret_pct=100*(times[selected]["median"]/fastest-1),
                selection_us=distribution([c["selection_us"] for c in cases]),
                amortized_regret_pct=100*(amortized/fastest-1), upper_tail_excess_us=excess)


def check_graphs(name, graphs, decision):
    paths = {FX: FX, SYM: SYM}
    if decision is not None:
        paths["auto"] = decision["selected_id"]
    if graphs.keys() != paths.keys():
        raise ValueError("missing compiled arm")
    original = graphs[FX]["before"]
    if "reloc_torch" in original or (".linear(" in original) != name.startswith("project/"):
        raise ValueError("wrong original graph or consumer")
    for arm, path in paths.items():
        graph = graphs[arm]
        if graph["before"] != original or graph["path"] != path:
            raise ValueError("graph or selected path mismatch")
        if path == SYM:
            if (graph["after"].count("reloc_torch.typed_transfer") != 1
                    or (".linear(" in graph["after"]) != name.startswith("project/")):
                raise ValueError("missing row-scale rewrite or changed consumer")
        elif graph["stats"] or graph["after"] != graph["before"]:
            raise ValueError("intact graph changed")


def verify_case(name, case, decision):
    if case["decision"] != decision or (decision is None and case["selection_us"] != 0):
        raise ValueError("admission decision mismatch")
    check_blocks(case["samples"], decision is not None)
    check_graphs(name, case["graphs"], decision)
    for graph in case["graphs"].values():
        if graph["path"] == SYM:
            check_dispatch(name, graph["stats"])
    for k in ("first_us", "peak_cuda_bytes"):
        if case[k].keys() != case["samples"][0].keys() or not all(0 < x < math.inf for x in case[k].values()):
            raise ValueError("invalid first call or allocation")


def fit(rounds):
    prefix = digest(rounds)
    identity = rounds[0]["identity"]
    if identity["checkpoint"] != CHECKPOINT or identity["execution"] != EXECUTION:
        raise ValueError("wrong checkpoint or execution")
    evidence = []
    for name in schedule("fit"):
        cases = [r["cases"][name] for r in rounds]
        for case in cases:
            verify_case(name, case, None)
        times = {row: [median(b[row] for b in c["samples"]) for c in cases] for row in (FX, SYM)}
        evidence.extend(evidence_for(name, identity, prefix, times))
    return evidence


def replay(directory):
    training, tests = [read(directory, split, cases=schedule) for split in ("fit", "test")]
    identity = training[0]["identity"]
    if tests[0]["identity"] != identity or len({r["id"] for r in training+tests}) != 2*ROUNDS:
        raise ValueError("mixed or repeated process")
    evidence = fit(training)
    results, held = {}, []
    for name in schedule("test"):
        decision = choose(name, identity, evidence)
        cases = [r["cases"][name] for r in tests]
        for case in cases:
            verify_case(name, case, decision)
        result = compare(cases, decision["selected_id"])
        result["first_us"] = {k: distribution([c["first_us"][k] for c in cases])
                              for k in cases[0]["first_us"]}
        result["peak_cuda_bytes"] = {k: max(c["peak_cuda_bytes"][k] for c in cases)
                                     for k in cases[0]["peak_cuda_bytes"]}
        result["scratch_bytes"] = max(c["graphs"][SYM]["stats"]["row_scale_scratch_peak_bytes"]
                                      for c in cases)
        results[name] = dict(result, decision=decision, payload_bytes=payload(name))
        if name not in schedule("fit"):
            held.append(result)
    return dict(cases=results, fit_sha256=digest(training), test_sha256=digest(tests),
                held={k: distribution([r[k] for r in held])
                      for k in ("loss_us", "regret_pct", "path_regret_pct", "amortized_regret_pct")})


def measure(name, args, identity, evidence, rng):
    import torch
    from bench.issue333.row_scale import project, restore
    from bench.issue333.padded_stack import timed
    from reloc_torch import RelocBackend, compat

    torch._dynamo.reset()
    fn = project if name.startswith("project/") else restore
    expected = fn(*args)
    paths = {FX: FX, SYM: SYM}
    decision, selection_us = None, 0
    if evidence is not None:
        start = perf_counter_ns()
        decision = choose(name, identity, evidence)
        selection_us = (perf_counter_ns()-start)/1000
        paths["auto"] = decision["selected_id"]

    graphs, owners, runs = {}, {}, {"eager": fn}
    first, peaks, samples = {}, {}, []
    with ExitStack() as stack:
        def compiler(arm, path):
            if path == SYM:
                owners[arm] = RelocBackend(compute_backend="inductor")
                stack.callback(owners[arm].close)

            def capture(gm, inputs):
                if arm in graphs:
                    raise RuntimeError("unexpected recompilation")
                before = gm.code
                if path == FX:
                    graphs[arm] = dict(path=path, before=before, after=before, stats={})
                    return compat.compile_inductor(gm, inputs, {})
                result = owners[arm](gm, inputs)
                graphs[arm] = dict(path=path, before=before, after=result.rewritten.code)
                return result
            return capture

        for arm, path in paths.items():
            runs[arm] = torch.compile(fn, backend=compiler(arm, path), fullgraph=True, dynamic=False)
        order = list(runs)
        for i in range(1 + WARMUPS + SAMPLES):
            rng.shuffle(order)
            block = {}
            for arm in order:
                if arm in owners:
                    owners[arm].stats()  # Retire the previous completed group.
                out, ms, peak = timed(lambda: runs[arm](*args))
                if (out.device != expected.device or out.dtype != expected.dtype
                        or out.stride() != expected.stride()
                        or not torch.equal(out.view(torch.int16), expected.view(torch.int16))):
                    raise ValueError(f"output mismatch in {name}/{arm}")
                del out
                if i == 0:
                    first[arm] = 1000*ms
                elif i > WARMUPS:
                    peaks[arm] = max(peak, peaks.get(arm, 0))
                    block[arm] = 1000*ms
            if block:
                samples.append(block)
        for arm, owner in owners.items():
            stats = owner.stats()
            graphs[arm]["stats"] = {key: stats[key] for key in COUNTERS}
        case = dict(graphs=graphs, decision=decision, selection_us=selection_us, first_us=first,
                    peak_cuda_bytes=peaks, samples=samples)
        verify_case(name, case, decision)
        return case


def worker(directory, checkpoint, split, index):
    import torch
    from safetensors import safe_open
    from bench.issue333.row_scale import quantize
    from bench.real_workloads.realesrgan import sha256

    seed = round_seed(split, index)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(EXECUTION["threads"])
    identity = dict(target=target(), execution=EXECUTION, checkpoint=sha256(checkpoint),
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    if identity["checkpoint"] != CHECKPOINT:
        raise ValueError("expected the pinned CogVideoX-2B transformer")
    evidence = None
    if split == "test":
        training = read(directory, "fit", cases=schedule)
        if training[0]["identity"] != identity:
            raise ValueError("changed target, revision or configuration")
        evidence = fit(training)
    tasks = list(schedule(split).items())
    rng.shuffle(tasks)
    cases = {}
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), safe_open(
            checkpoint, framework="pt", device="cpu") as weights:
        for name, shape in tasks:
            endpoint, layer = name.split("/")
            key = "transformer_blocks.0." + layer
            q, s = quantize(weights.get_tensor(key + ".weight"))
            if tuple(q.shape) != shape or not (q.is_pinned() and s.is_pinned()):
                raise ValueError("unexpected checkpoint shape or pinning")
            args = (q, s)
            if endpoint == "project":
                bias = weights.get_tensor(key + ".bias").to("cuda:0", dtype=torch.float16)
                x = torch.randn(1, EXECUTION["tokens"], shape[1], device="cuda:0", dtype=torch.float16)
                args += (x, bias)
            cases[name] = measure(name, args, identity, evidence, rng)
    with (directory / f"{split}-{index}.json").open("x") as f:
        json.dump(dict(identity=identity, split=split, index=index, id=uuid4().hex, seed=seed,
                       cases=cases), f, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "replay"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--worker", choices=("fit", "test"), help=argparse.SUPPRESS)
    parser.add_argument("--index", type=int, choices=range(ROUNDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == "replay":
        print(json.dumps(replay(args.directory), sort_keys=True, indent=2, allow_nan=False))
    elif not args.checkpoint:
        parser.error("collect requires --checkpoint")
    elif args.worker:
        worker(args.directory, args.checkpoint, args.worker, args.index)
    else:
        args.directory.mkdir(parents=True, exist_ok=True)
        for split in ("fit", "test"):
            for i in range(ROUNDS):
                print(split, i, flush=True)
                subprocess.run([sys.executable, "-m", "bench.issue401.row_scale", "collect",
                                str(args.directory), "--checkpoint", str(args.checkpoint),
                                "--worker", split, "--index", str(i)], check=True)


if __name__ == "__main__":
    main()
