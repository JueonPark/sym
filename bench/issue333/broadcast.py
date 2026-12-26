"""Compare compact and expanded H2D copies with the same dense output."""
import argparse
import json

import torch

from reloc_torch import RelocBackend

from .padded_stack import device_events, timed, warm


def transfer(x):
    return x.expand(16, -1, -1).to("cuda:0")


def source_side(x):
    return x.expand(16, -1, -1).contiguous().to("cuda:0")


def destination_side(x):
    return x.to("cuda:0").expand(16, -1, -1).contiguous()


def request(x, bias):
    return (transfer(x) + bias).relu()


def compare(fn, args, profile):
    expected = fn(*args)
    arms = ["eager", "inductor", "sym"]
    if fn is transfer:
        arms.extend(["source", "destination"])
    for arm in arms:
        torch._dynamo.reset()
        backend = RelocBackend(compute_backend="inductor")
        graphs = []

        def capture(gm, inputs):
            run = backend(gm, inputs)
            graphs.append([gm.code, run.rewritten.code])
            return run

        def first():
            nonlocal run
            if arm in ("inductor", "sym"):
                run = torch.compile(fn, backend="inductor" if arm == "inductor" else capture,
                                    dynamic=False, fullgraph=True)
            else:
                run = {"eager": fn, "source": source_side, "destination": destination_side}[arm]
            return run(*args)

        run = None
        try:
            result, cold, _ = timed(first)
            torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)
            assert result.is_contiguous() and result.storage_offset() == 0
            del result
            measurements = warm(lambda: run(*args))
            stats = backend.stats()
            if arm == "sym":
                assert stats["dynamo_compiles"] == stats["replaced_regions"] == 1
                assert stats["folded_executions"] == stats["broadcast_transfers"] == 24
                assert stats["broadcast_payload_bytes"] == 24 * args[0].nbytes
                assert not stats["fallbacks"]
            events = device_events(lambda: run(*args)) if profile else None
            print(json.dumps(dict(case=fn.__name__, arm=arm, cold_ms=cold, **measurements,
                                  source_bytes=args[0].nbytes, output_bytes=expected.nbytes,
                                  cuda_events=events, graphs=graphs, stats=stats)), flush=True)
        finally:
            backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(346)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(1, 1024, 64)
        bias = torch.randn(16, 1024, 64, device="cuda:0")
        compare(transfer, (x,), args.profile)
        compare(request, (x, bias), args.profile)


if __name__ == "__main__":
    main()
