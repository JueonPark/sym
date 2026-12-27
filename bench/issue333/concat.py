"""Measure split CPU key transfers and GPU-only cat controls independently."""
import argparse
from functools import partial
import json

import torch
from torch.nn.functional import scaled_dot_product_attention

from reloc_torch import RelocBackend
from reloc_torch.fx_import import import_graph

from .padded_stack import device_events, timed, warm


def restore(a, b):
    return torch.concat([a.to("cuda:0"), b.to("cuda:0")], dim=-2)


def attention(a, b, q, v):
    return scaled_dot_product_attention(q, restore(a, b), v)


def resident(a, b):
    return torch.cat([a, b], dim=-2)


def features(a, b):
    return torch.concatenate([a.relu(), b.relu()], dim=1)


def compare(fn, args, *, transfer, profile):
    expected = fn(*args)
    wire = sum(x.nbytes for x in args if x.device.type == "cpu")
    arms = ("eager", "inductor", "separate", "sym") if transfer else ("eager", "inductor", "sym")
    for arm in arms:
        torch._dynamo.reset()
        backend = RelocBackend(compute_backend="inductor",
                               importer=partial(import_graph, fold_concats=arm == "sym"))
        graphs = []

        def capture(gm, inputs):
            run = backend(gm, inputs)
            graphs.append([gm.code, run.rewritten.code])
            return run

        def first():
            nonlocal run
            run = fn if arm == "eager" else torch.compile(
                fn, backend="inductor" if arm == "inductor" else capture,
                dynamic=False, fullgraph=True)
            return run(*args)

        run = None
        try:
            result, cold, _ = timed(first)
            torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)
            del result
            measurements = warm(lambda: run(*args))
            stats = backend.stats()
            count = {"sym": 1, "separate": 2}.get(arm, 0) if transfer else 0
            assert stats["replaced_regions"] == count
            assert stats["folded_executions"] == count * 24 and not stats["fallbacks"]
            events = device_events(lambda: run(*args)) if profile else None
            print(json.dumps(dict(case=fn.__name__, arm=arm, cold_ms=cold, **measurements,
                                  wire_bytes=wire, cuda_events=events, graphs=graphs, stats=stats)),
                  flush=True)
        finally:
            backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(339)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        def sample(*shape, device="cuda:0"):
            return torch.randn(shape, device=device, dtype=torch.float16)

        a = sample(2, 8, 768, 128, device="cpu")
        b = sample(2, 8, 256, 128, device="cpu")
        q, v = sample(2, 8, 1, 128), sample(2, 8, 1024, 128)
        compare(restore, (a, b), transfer=True, profile=args.profile)
        compare(attention, (a, b, q, v), transfer=True, profile=args.profile)
        compare(resident, (a.cuda(), b.cuda()), transfer=False, profile=args.profile)
        compare(features, (sample(1, 64, 128, 128), sample(1, 32, 128, 128)),
                transfer=False, profile=args.profile)


if __name__ == "__main__":
    main()
