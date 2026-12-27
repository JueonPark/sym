"""Partial split and chunk transfers, alone and feeding two branches of GPU compute."""
import argparse
import json

import torch

from reloc_torch import RelocBackend

from .padded_stack import device_events, timed, warm


def transfer(x):
    pieces = torch.split(x, 1536, dim=1)
    return pieces[-1].to("cuda:0"), pieces[0].to("cuda:0")


def chunk_transfer(x):
    pieces = torch.chunk(x, 6, dim=-3)
    return pieces[-1].to("cuda:0"), pieces[0].to("cuda:0")


def request(x, weight, move):
    tail, head = move(x)
    return (tail @ weight).relu(), tail.square(), head @ weight


def compare(fn, args, profile, payload):
    expected = fn(*args)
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
    parser.add_argument("--chunk", action="store_true", help="Request six chunks and consume two of five")
    args = parser.parse_args()
    torch.manual_seed(343)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if args.chunk:
            x = torch.randn(8, 13, 128, 256, dtype=torch.float16)
            parts = x.chunk(6, dim=1)
            assert tuple(p.size(1) for p in parts) == (3, 3, 3, 3, 1)
            assert all(p.untyped_storage().data_ptr() == x.data_ptr() for p in parts)
            move = chunk_transfer
        else:
            x = torch.randn(8, 4096, 128, dtype=torch.float16)
            parts = x.split(1536, dim=1)
            move = transfer
        weight = torch.randn(x.size(-1), 64, device="cuda:0", dtype=x.dtype)
        tail, head = move(x)
        assert tail.data_ptr() != head.data_ptr()
        torch.testing.assert_close((tail.cpu(), head.cpu()), (parts[-1], parts[0]), rtol=0, atol=0)
        payload = parts[-1].nbytes + parts[0].nbytes
        del tail, head
        compare(move, (x,), args.profile, payload)
        compare(request, (x, weight, move), args.profile, payload)


if __name__ == "__main__":
    main()
