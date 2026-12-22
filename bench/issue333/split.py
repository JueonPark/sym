"""Partial split transfers, alone and feeding two branches of GPU compute."""
import argparse
import json

import torch

from reloc_torch import RelocBackend

from .padded_stack import device_events, timed, warm


def transfer(x):
    pieces = torch.split(x, 1536, dim=1)
    return pieces[-1].to("cuda:0"), pieces[0].to("cuda:0")


def request(x, weight):
    tail, head = transfer(x)
    return (tail @ weight).relu(), tail.square(), head @ weight


def compare(fn, args, profile):
    expected = fn(*args)
    payload = sum(t.nbytes for t in transfer(args[0]))
    for arm in ("eager", "inductor", "sym"):
        torch._dynamo.reset()
        backend = RelocBackend(compute_backend="inductor")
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
            if arm == "sym":
                assert stats["dynamo_compiles"] == stats["replaced_regions"] == 1
                assert stats["folded_executions"] == 24 and not stats["fallbacks"]
                assert stats["split_transfers"] == 48
                assert stats["split_payload_bytes"] == 24 * payload
            events = device_events(lambda: run(*args)) if profile else None
            print(json.dumps(dict(case=fn.__name__, arm=arm, cold_ms=cold, **measurements,
                                  selected_bytes=payload, source_bytes=args[0].nbytes,
                                  cuda_events=events, graphs=graphs, stats=stats)), flush=True)
        finally:
            backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(343)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(8, 4096, 128, dtype=torch.float16)
        weight = torch.randn(128, 64, device="cuda:0", dtype=x.dtype)
        compare(transfer, (x,), args.profile)
        compare(request, (x, weight), args.profile)


if __name__ == "__main__":
    main()
