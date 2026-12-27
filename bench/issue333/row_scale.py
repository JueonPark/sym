"""Replay CogVideoX-2B block-zero weight uploads and a feed-forward projection."""
import argparse
import json
from statistics import median

import torch
from safetensors import safe_open

from reloc_torch import RelocBackend
from .padded_stack import timed


def restore(q, s):
    a = q.to("cuda:0", non_blocking=True)
    b = s.to("cuda:0", non_blocking=True)
    return (a.float() * b[:, None]).half()


def project(q, s, x, bias):
    return torch.nn.functional.linear(x, restore(q, s), bias)


def quantize(weight):
    # Same per-row quantization as bench.real_workloads.cogvideo.layer_sources.
    weight = weight.float()
    maxima = weight.abs().amax(dim=1)
    scale = torch.where(maxima == 0, torch.ones_like(maxima), maxima / 127)
    codes = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return codes.pin_memory(), scale.pin_memory()


def compare(fn, args, profile):
    torch._dynamo.reset()
    expected = fn(*args)
    backend = RelocBackend(compute_backend="inductor")
    graphs, arms, rows = [], {}, {}

    def capture(gm, inputs):
        result = backend(gm, inputs)
        graphs.append(dict(before=gm.code, after=result.rewritten.code))
        return result

    def first(name, impl):
        arms[name] = fn if impl is None else torch.compile(fn, backend=impl, fullgraph=True, dynamic=False)
        return arms[name](*args)

    def check(output):
        torch.testing.assert_close(output, expected, rtol=0, atol=0, check_stride=True)
        if fn is restore:
            assert torch.equal(output.view(torch.int16), expected.view(torch.int16))

    try:
        for name, impl in (("eager", None), ("inductor", "inductor"), ("sym", capture)):
            output, cold, _ = timed(lambda: first(name, impl))
            check(output)
            del output
            rows[name] = dict(cold_ms=cold, samples_ms=[], peak_cuda_bytes=0)
        names = list(arms)
        for i in range(23):
            shift = i % len(names)
            for name in names[shift:] + names[:shift]:
                # Poll completed owner leases outside the measurement. No
                # previous result can contribute to the allocation baseline.
                backend.stats()
                output, ms, peak = timed(lambda: arms[name](*args))
                check(output)
                del output
                if i >= 3:
                    row = rows[name]
                    row["samples_ms"].append(ms)
                    row["peak_cuda_bytes"] = max(peak, row["peak_cuda_bytes"])
        for row in rows.values():
            times = row["samples_ms"]
            row.update(p50_ms=median(times), p95_ms=sorted(times)[18])
        stats = backend.stats()
        assert stats["replaced_regions"] == stats["dynamo_compiles"] == len(graphs) == 1, stats
        assert stats["folded_executions"] == stats["native_executions"] == 24, stats
        assert stats["dispatches"] == {"cpu_stages_cuda_stages@0": 24} and not stats["fallbacks"], stats
        assert stats["typed_payload_bytes"] == 24 * (args[0].nbytes + args[1].nbytes)
        assert stats["row_scale_kernel_launches"] == 24 and stats["row_scale_copy_calls"] == 48
        print(json.dumps(dict(case=fn.__name__, arms=rows, stats=stats, graphs=graphs)), flush=True)
        if profile:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for name, run in arms.items():
                with torch.cuda.nvtx.range(name):
                    run(*args)
                    torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
    finally:
        backend.close()


def validate(weights):
    """Compare FP16 bits across all three arms, including values absent from the checkpoint."""
    backend = RelocBackend(compute_backend="inductor")
    torch._dynamo.reset()
    try:
        run = torch.compile(restore, backend=backend, fullgraph=True, dynamic=False)
        inductor = torch.compile(restore, backend="inductor", fullgraph=True, dynamic=False)
        checked = {}

        def check(key, q, s):
            expected = restore(q, s).view(torch.int16)
            for name, arm in (("inductor", inductor), ("sym", run)):
                torch.cuda.synchronize()
                actual = arm(q, s)
                assert actual.dtype == torch.float16 and actual.stride() == expected.stride()
                assert torch.equal(actual.view(torch.int16), expected), (key, name)
            checked[key] = list(q.shape)

        for key in weights.keys():
            if not key.startswith("transformer_blocks.0.") or not key.endswith(".weight"):
                continue
            if len(weights.get_slice(key).get_shape()) != 2:
                continue
            check(key, *quantize(weights.get_tensor(key)))
        assert len(checked) == 8
        # Four checkpoint shapes across two backends fill Dynamo's static cache.
        torch._dynamo.reset()
        check("signed_extremes_and_ties", torch.arange(-128, 128, dtype=torch.int8).repeat(8, 1).pin_memory(),
              torch.tensor([1., 1 + 2**-11, 1 + 3*2**-11, 2**-25, 3*2**-25,
                            65504., .1, 2**-126], pin_memory=True))
        stats = backend.stats()
        assert stats["row_scale_kernel_launches"] == len(checked) and not stats["fallbacks"], stats
        print(json.dumps(dict(checked=checked, dispatches=stats["dispatches"])), flush=True)
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="CogVideoX-2B transformer diffusion_pytorch_model.safetensors")
    parser.add_argument("--profile", action="store_true", help="trace a warm restore per arm")
    args = parser.parse_args()
    torch.manual_seed(337)
    torch.set_num_threads(8)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), safe_open(
            args.checkpoint, framework="pt", device="cpu") as weights:
        key = "transformer_blocks.0.ff.net.0.proj"
        q, s = quantize(weights.get_tensor(key + ".weight"))
        bias = weights.get_tensor(key + ".bias").to("cuda:0", dtype=torch.float16)
        x = torch.randn(1, 128, q.shape[1], device="cuda:0", dtype=torch.float16)
        print(json.dumps(dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                              key=key, shape=list(q.shape), code_bytes=q.nbytes, scale_bytes=s.nbytes)))
        compare(restore, (q, s), args.profile)
        if not args.profile:
            compare(project, (q, s, x, bias), False)
            validate(weights)


if __name__ == "__main__":
    main()
