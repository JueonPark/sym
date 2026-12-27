"""Compare repeated H2D reads with the same dense output."""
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


def repeat_transfer(x):
    return x.repeat(2, 4, 4).to("cuda:0")


def repeat_destination(x):
    return x.to("cuda:0").repeat(2, 4, 4)


def interleave_transfer(x):
    return torch.repeat_interleave(x, 32, dim=-2, output_size=4096).to("cuda:0")


def interleave_destination(x):
    return x.to("cuda:0").repeat_interleave(32, dim=-2, output_size=4096)


def request(x, bias, move):
    return (move(x) + bias).relu()


def compare(fn, args, profile, kind):
    expected = fn(*args)
    arms = ["eager", "inductor", "sym"]
    if fn is transfer:
        arms.extend(["source", "destination"])
    elif fn in (repeat_transfer, interleave_transfer):
        # Both eager operations already materialize the CPU control.
        arms.append("destination")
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
                destination = {"repeat": repeat_destination, "broadcast": destination_side,
                               "interleave": interleave_destination}[kind]
                run = {"eager": fn, "source": source_side, "destination": destination}[arm]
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
                assert stats["folded_executions"] == stats[kind + "_transfers"] == 24
                assert stats[kind + "_payload_bytes"] == 24 * args[0].nbytes
                assert not stats["fallbacks"]
            events = device_events(lambda: run(*args)) if profile else None
            print(json.dumps(dict(case=fn.__name__, kind=kind, arm=arm, cold_ms=cold, **measurements,
                                  source_bytes=args[0].nbytes, output_bytes=expected.nbytes,
                                  cuda_events=events, graphs=graphs, stats=stats)), flush=True)
        finally:
            backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--repeat", action="store_true", help="Tile two axes and prepend a batch axis")
    modes.add_argument("--interleave", action="store_true", help="Repeat each row consecutively")
    args = parser.parse_args()
    torch.manual_seed(350 if args.interleave else 349 if args.repeat else 346)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if args.interleave:
            x = torch.randn(2, 128, 128)
            bias = torch.randn(2, 4096, 128, device="cuda:0")
            move, kind = interleave_transfer, "interleave"
        elif args.repeat:
            x = torch.randn(512, 64)
            bias = torch.randn(2, 2048, 256, device="cuda:0")
            move, kind = repeat_transfer, "repeat"
        else:
            x = torch.randn(1, 1024, 64)
            bias = torch.randn(16, 1024, 64, device="cuda:0")
            move, kind = transfer, "broadcast"
        compare(move, (x,), args.profile, kind)
        compare(request, (x, bias, move), args.profile, kind)


if __name__ == "__main__":
    main()
