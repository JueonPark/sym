"""Run the reserved split with compatibility and observational arms."""
import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from reloc_torch import D2HPolicy, D2HShadow, RelocBackend
from reloc_torch.d2h_profile import D2HProfile, digest
from .benchmark import _check, _check_execution
from .calibrate import conversion, measure, worker
from .protocol import OPTIONS, ROUNDS, SAMPLES, SEED, cases


class ObservedBackend(RelocBackend):
    def __call__(self, gm, example_inputs):
        run = super().__call__(gm, example_inputs)
        handle, = run.handles
        self.rewrite = digest(run.rewritten.code.replace(handle, "HANDLE"))
        return run

    def observation(self):
        result = dict(rewrite=self.rewrite)
        stats = self.stats()
        if "d2h_shadow" in stats:
            result["decision"], = stats["d2h_shadow"]["decisions"]
        return result


def arms(shape, *, profile):
    n = math.prod(shape)
    policies = dict(full=D2HPolicy(5*n, 4*n), limited=D2HPolicy(4*n, 0, allow_triton=False))
    if shape == (3, 2160, 3840):
        policies = dict(cap96=D2HPolicy(96 << 20, 0, allow_triton=False))
        profile = None
    config = D2HShadow(profile=profile, state="warm", context="isolated_inference")
    return {f"{mode}_{label}": partial(ObservedBackend, compute_backend="inductor",
                                       d2h_policy=policy, d2h_shadow=shadow)
            for label, policy in policies.items() for mode, shadow in (("compat", None), ("shadow", config))}


def trace(profile):
    """Collect a separate NVTX range per warmed call, outside timed trials."""
    results = {}
    schedule = [*cases("test"), ((3, 2160, 3840), 255, 0, 8)]
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.cudart().cudaProfilerStart()
        try:
            for i, (shape, scale, original, threads) in enumerate(schedule):
                torch._dynamo.reset()
                torch.set_num_threads(threads)
                src = torch.rand(shape, device="cuda", dtype=torch.float16,
                                 generator=torch.Generator(device="cuda").manual_seed(SEED + i))
                fn = conversion(original, scale)
                expected = fn(src)
                for name, make in arms(shape, profile=profile).items():
                    label = f"case{i}_{name}"
                    backend = make()
                    try:
                        run = torch.compile(fn, **(OPTIONS | {"backend": backend}))
                        _check(name, run(src), expected)
                        torch.cuda.synchronize()
                        with torch.cuda.nvtx.range(label):
                            result = run(src)
                            torch.cuda.synchronize()
                        _check(name, result, expected)
                        chosen = backend.stats()["d2h_bytes"]["selected"]
                        results[label] = dict(**chosen, **backend.observation(),
                            **_check_execution(name, backend, 2, chosen), shape=shape, scale=scale,
                            original_cut=original, threads=threads,
                            output_sha256=hashlib.sha256(result.numpy().tobytes()).hexdigest())
                    finally:
                        backend.close()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
    return results


def overhead():
    """Isolate the only incremental warm work, the in-lock diagnostic join."""
    from time import perf_counter_ns
    from reloc_torch.diagnostics import Diagnostics

    stats = Diagnostics()
    key = "1" * 32
    row = dict(implementation="torch_stages", id="torch_stages.v1@4/pageable")
    stats.record_shadow(dict(decision_id=key, observed=dict(
        row_id=None, executions=0, bytes=0, dispatches={}, fallbacks={})), "miss")
    modes = [("compat", None), ("shadow", key)]

    def measure_pairs(count, calls):
        pairs = []
        for _ in range(count + 20):
            batch = {}
            modes.reverse()
            for label, decision_id in modes:
                start = perf_counter_ns()
                for _ in range(calls):
                    stats.record_d2h(row, 49152, decision_id)
                batch[label] = (perf_counter_ns() - start) / (calls * 1000)
            pairs.append(batch)
        return pairs[20:]

    return dict(single=measure_pairs(2000, 1), batched=measure_pairs(200, 100))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("test", "trace", "control", "overhead"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--worker", type=int, choices=range(ROUNDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    profile = D2HProfile.load(args.directory / "profile.json", sha256=args.sha256)
    factories = partial(arms, profile=profile)
    if args.action == "test":
        if args.worker is not None:
            worker("test", args.worker, args.directory / f"test-{args.worker}.json", extra_arms=factories)
            return
        for i in range(ROUNDS):
            subprocess.run([sys.executable, "-m", "bench.issue401.shadow", "test", str(args.directory),
                            "--sha256", args.sha256, "--worker", str(i)], check=True)
        return
    if args.action == "overhead":
        result = overhead()
    elif args.action == "trace":
        result = trace(profile)
    else:
        shape = (3, 32, 32)
        torch.set_num_threads(8)
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            result = measure(shape, 127, 5, seed=SEED, samples=SAMPLES, extra=factories(shape))
    with (args.directory / f"{args.action}.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
