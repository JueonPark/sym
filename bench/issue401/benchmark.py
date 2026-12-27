"""Matched Real-ESRGAN D2H decisions, including intact Inductor graphs."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median

import torch

from bench.issue333.d2h_bytes import device, host, pack
from bench.issue333.padded_stack import timed
from bench.real_workloads.realesrgan import forward, image_tensor, load_model, sha256
from reloc_torch import D2HPolicy, RelocBackend
from .replay import CAP_MIB


def _summarize(samples, peak):
    return dict(ms=samples, p50_ms=median(samples),
                p95_ms=sorted(samples)[math.ceil(.95 * len(samples)) - 1],
                peak_cuda_bytes=peak)


def _check(name, result, expected):
    if (result.device.type != "cpu" or result.dtype != torch.uint8 or result.is_pinned()
            or result.stride() != expected.stride() or not torch.equal(result, expected)):
        raise RuntimeError(f"{name} violated the pageable output contract")


def _check_execution(name, backend, calls, row):
    stats = backend.stats()
    d2h = stats["d2h_bytes"]
    if (stats["plan_compiles"] != 1 or stats["folded_executions"] != calls
            or stats["fallbacks"] or stats["dispatches"] != {row["implementation"]: calls}
            or d2h["observed_bytes"] != row["expected_bytes"] * calls):
        raise RuntimeError(f"{name} unexpected execution statistics {stats}")
    return dict(executions=calls, observed_bytes_per_call=d2h["observed_bytes"] // calls,
                dispatches=stats["dispatches"], fallbacks=stats["fallbacks"])


def measure(source, infer, cap_bytes, *, samples, requests, seed, trace=False):
    n = source.numel()
    expected = host(source)
    limited = D2HPolicy(max_device_bytes=cap_bytes, allow_triton=False)
    # The N-byte cap makes only the fused implementation feasible at cut 5.
    fused = D2HPolicy(force_cut=5, max_device_bytes=n)
    staged = D2HPolicy(force_cut=5, max_device_bytes=n, max_pinned_bytes=n)
    policies = {
        "auto_host": (host, D2HPolicy()),
        "auto_device": (device, D2HPolicy()),
        "limited_host": (host, limited),
        "limited_device": (device, limited),
        **{f"cut{i}": (host, D2HPolicy(force_cut=i, allow_triton=False)) for i in range(6)},
        "fused": (host, fused),
        "pinned_to_pageable": (host, staged),
    }
    compiled_pack = torch.compile(pack, fullgraph=True, dynamic=False)
    arms = {
        "inductor_host": torch.compile(host, fullgraph=True, dynamic=False),
        "inductor_device": torch.compile(device, fullgraph=True, dynamic=False),
        "split_pack": lambda x: compiled_pack(x).cpu(),
    }
    results, backends = {}, {}
    rng = random.Random(seed)
    # Many policies deliberately compile the same code object with distinct backends.
    with ExitStack() as stack, torch._dynamo.config.patch(recompile_limit=32):
        for name, (fn, policy) in policies.items():
            options = {"pinning": "pinned"} if name == "pinned_to_pageable" else None
            backend = RelocBackend(compute_backend="inductor", d2h_policy=policy,
                                   transfer_options=options)
            stack.callback(backend.close)
            backends[name] = backend
            arms[name] = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)

        for name, fn in arms.items():
            result, cold, peak = timed(lambda: fn(source))
            _check(name, result, expected)
            # Hold the first result across another call. Read the next result
            # immediately, before any additional explicit synchronization.
            other = fn(source)
            _check(name, other, expected)
            _check(name, result, expected)
            if result.untyped_storage().data_ptr() == other.untyped_storage().data_ptr():
                raise RuntimeError(f"{name} reused a live output")
            del result, other
            row = results[name] = dict(cold_ms=cold, cold_peak_cuda_bytes=peak)
            if name in backends:
                fn_original, policy = policies[name]
                decision = backends[name].stats()["d2h_bytes"]
                chosen = decision["selected"]
                if (not chosen or chosen["reason"] or chosen["device_bytes"] > policy.max_device_bytes
                        or chosen["pinned_bytes"] != policy.max_pinned_bytes
                        or decision["original_cut"] != (0 if fn_original is host else 5)
                        or (policy.force_cut is not None and chosen["cut"] != policy.force_cut)
                        or (not policy.allow_triton and chosen["implementation"] != "torch_stages")):
                    raise RuntimeError(f"{name} unexpected decision {decision}")
                cut = chosen["cut"]
                wire = n * (2 if cut == 0 else 1 if cut == 5 else 4)
                if chosen["expected_bytes"] != wire:
                    raise RuntimeError(f"{name} incorrect wire size")
                row.update(selected=chosen, policy=asdict(policy), original_cut=decision["original_cut"],
                           expected_bytes=wire)
            else:
                row["expected_bytes"] = source.nbytes if name == "inductor_host" else n

        calls = 2
        if trace:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for name, fn in arms.items():
                    with torch.cuda.nvtx.range(name):
                        out = fn(source)
                        torch.cuda.synchronize()
                    _check(name, out, expected)
                    del out
            finally:
                torch.cuda.cudart().cudaProfilerStop()
            calls += 1
        else:
            for endpoint, count in (("conversion", samples), ("request", requests)):
                times = {name: [] for name in arms}
                peaks = dict.fromkeys(arms, 0)
                names = list(arms)
                for _ in range(count):
                    rng.shuffle(names)
                    for name in names:
                        fn = arms[name]
                        out, ms, peak = timed(lambda: fn(infer() if endpoint == "request" else source))
                        _check(name, out, expected)
                        del out
                        times[name].append(ms)
                        peaks[name] = max(peaks[name], peak)
                for name in names:
                    results[name][endpoint] = _summarize(times[name], peaks[name])
                calls += count
        for name, backend in backends.items():
            row = results[name]
            row.update(_check_execution(name, backend, calls, row["selected"]))

    return dict(shape=list(source.shape), cap_bytes=cap_bytes, arms=results,
                output_sha256=hashlib.sha256(expected.numpy().tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--trace-height", type=int, choices=[s[1] for s in CAP_MIB])
    args = parser.parse_args()
    if min(args.samples, args.requests) < 1:
        parser.error("sample and request counts must be positive")
    torch.set_num_threads(8)
    torch.backends.cudnn.deterministic = True
    gpu = torch.device("cuda:0")
    model = load_model(torch, args.assets, gpu)
    report = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(gpu),
                  threads=torch.get_num_threads(), seed=args.seed, trace=bool(args.trace_height),
                  assets={name: sha256(args.assets / name) for name in
                          ("dog.jpg", "RealESRGAN_x4plus.pth", "arch_util.py", "rrdbnet_arch.py")},
                  sizes=[])
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for shape, cap in CAP_MIB.items():
            _, height, width = shape
            if args.trace_height and args.trace_height != height:
                continue
            torch._dynamo.reset()
            image = image_tensor(torch, args.assets / "dog.jpg", (width // 4, height // 4))

            def infer():
                return forward(model, image, gpu)

            source, model_ms, peak = timed(infer)
            if tuple(source.shape) != shape or not torch.isfinite(source).all():
                raise RuntimeError("unexpected model output")
            case = measure(source, infer, cap << 20, samples=args.samples, requests=args.requests,
                           seed=args.seed, trace=report["trace"])
            case.update(model_first_ms=model_ms, model_peak_cuda_bytes=peak)
            report["sizes"].append(case)
            print(height, "limited", case["arms"]["limited_host"]["selected"]["cut"], flush=True)
            del source
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
