"""Randomized, process-paired blocking D2H calibration on synthetic inputs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns
from uuid import uuid4

from .protocol import EXECUTION, OPTIONS, ROUNDS, SAMPLES, cases, round_seed


def target():
    from reloc_torch.compiler import CompilerClient
    from reloc_torch.d2h_profile import current_target
    return current_target("cuda", CompilerClient.from_environment())


def conversion(original, scale):
    import torch

    def convert(x):
        if original == 0:
            x = x.cpu()
        out = (x.float().clamp(0, 1) * scale).round().to(torch.uint8)
        return out.cpu() if original else out

    return convert


def measure(shape, scale, original, *, seed, samples, extra=None):
    import torch
    from reloc_torch import D2HPolicy, RelocBackend
    from reloc_torch.compiler import CompilerClient
    from reloc_torch.d2h_profile import BASELINE, descriptors, digest
    from reloc_torch.recipe import D2HByteRecipe
    from .benchmark import _check, _check_execution
    from bench.issue333.padded_stack import timed

    torch._dynamo.reset()
    rng = random.Random(seed)
    source = torch.rand(shape, device="cuda", dtype=torch.float16,
                        generator=torch.Generator(device="cuda").manual_seed(seed))
    artifact = CompilerClient.from_environment().compile(D2HByteRecipe(shape, scale, original))
    fn = conversion(original, scale)
    graph = digest(torch.fx.symbolic_trace(fn).code)
    expected = fn(source)
    arms = descriptors(artifact.program)
    extra = extra or {}
    arms.update({name: {} for name in extra})
    names = sorted(arms)
    runs, order, backends = {}, [], {}
    with ExitStack() as stack, torch._dynamo.config.patch(recompile_limit=32):
        rng.shuffle(names)
        order.append(names.copy())
        for name in names:
            row = arms[name]
            start = perf_counter_ns()
            backend = OPTIONS["backend"]
            if name in extra:
                backend = extra[name]()
            elif name != BASELINE:
                pinned = bool(row["pinned_bytes"])
                fused = row["implementation"] == "triton_pack"
                # At the last cut the N-byte budget admits only fused Triton.
                policy = D2HPolicy(force_cut=row["cut"], allow_triton=fused,
                                   max_device_bytes=row["device_bytes"],
                                   max_pinned_bytes=row["pinned_bytes"])
                backend = RelocBackend(compute_backend=backend, d2h_policy=policy,
                                       transfer_options={"pinning": "pinned" if pinned else "pageable"})
            if name != BASELINE:
                stack.callback(backend.close)
                backends[name] = backend
            run = runs[name] = torch.compile(fn, **(OPTIONS | {"backend": backend}))
            row["setup_us"] = (perf_counter_ns() - start) / 1000
            first, ms, peak = timed(lambda: run(source))
            row.update(first_us=1000 * ms, first_peak_bytes=peak, warm_us=[], warm_peak_bytes=0)
            _check(name, first, expected)
            other = run(source)
            _check(name, other, expected)
            _check(name, first, expected)
            if first.data_ptr() == other.data_ptr():
                raise RuntimeError("live CPU output was reused")
            del first, other
            if name != BASELINE:
                report = backend.stats()["d2h_bytes"]
                chosen = report["selected"]
                if name in extra:
                    if chosen is None and "d2h_admission" in backend.stats():
                        continue
                    if chosen:
                        row.update(chosen)
                if (report["original_cut"] != original or not chosen or chosen["reason"] or
                        any(chosen[k] != row[k] for k in ("implementation", "cut", "wire_dtype",
                                                         "expected_bytes", "device_bytes", "pinned_bytes"))):
                    raise RuntimeError(f"mismatched forced implementation {name}")

        for _ in range(samples):
            rng.shuffle(names)
            order.append(names.copy())
            for name in names:
                row = arms[name]
                run = runs[name]
                result, ms, peak = timed(lambda: run(source))
                row["warm_us"].append(ms * 1000)
                row["warm_peak_bytes"] = max(peak, row["warm_peak_bytes"])
                _check(name, result, expected)
                del result
        for name, backend in backends.items():
            if name in extra:
                arms[name].update(backend.observation())
                if arms[name].get("intact"):
                    continue
            arms[name].update(_check_execution(name, backend, samples + 2, arms[name]))
    return dict(shape=list(shape), strides=list(source.stride()), scale=scale, original_cut=original,
                graph=graph, plan_hex=artifact.plan.hex(), seed=seed, arms=arms, order=order,
                output_sha256=hashlib.sha256(expected.numpy().tobytes()).hexdigest())


def worker(split, index, output, *, extra_arms=None):
    import torch
    seed = round_seed(split, index)
    rng = random.Random(seed)
    schedule = list(cases(split))
    rng.shuffle(schedule)
    report = dict(format="sym.d2h-round/1", split=split, index=index, round_id=uuid4().hex,
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  execution=EXECUTION, seed=seed, targets={}, cases=[])
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for shape, scale, original, threads in schedule:
            torch.set_num_threads(threads)
            if str(threads) not in report["targets"]:
                report["targets"][str(threads)] = target()
            extra = extra_arms(shape) if extra_arms else None
            case = measure(shape, scale, original, seed=rng.randrange(2**32), samples=SAMPLES, extra=extra)
            report["cases"].append(dict(case, threads=threads))
            print(split, index, shape, scale, original, threads, flush=True)
    with output.open("x") as f:
        json.dump(report, f, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("fit", "validation"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--worker", type=int, choices=range(ROUNDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        worker(args.split, args.worker, args.directory / f"{args.split}-{args.worker}.json")
        return
    for i in range(ROUNDS):
        subprocess.run([sys.executable, "-m", "bench.issue401.calibrate", args.split,
                        str(args.directory), "--worker", str(i)], check=True)


if __name__ == "__main__":
    main()
