"""Byte-preserving layout transfers and a token lookup with resident weights."""
import argparse
import json

import torch

from reloc_torch import RelocBackend
from reloc_torch.backend import identity_recipe
from reloc_torch.resources import TransferResources
from reloc_torch.transport import execute_transfer, prepare_transfer
from .padded_stack import device_events, timed, warm


def upload(x):
    return x.t().contiguous().cuda()


def download(x):
    return x.t().contiguous().cpu()


def lookup(x, weight):
    return torch.nn.functional.embedding(upload(x), weight)


def inputs(dtype):
    return torch.randint(2 if dtype == torch.bool else 256, (256, 513), dtype=dtype)


def direct(x, direction):
    """Time an explicit v0 identity as a control for automatic pass-through."""
    name = str(x.dtype).removeprefix('torch.')
    device = torch.device('cuda:0' if direction == 'h2d' else 'cpu')
    backend = RelocBackend()
    resources = TransferResources()
    try:
        recipe = identity_recipe(x.dim(), name, direction)
        a, compile_ms, _ = timed(lambda: backend.compile_recipe(recipe))

        def explicit():
            return execute_transfer(prepare_transfer(a, x, device), resources=resources)

        torch.testing.assert_close(explicit(), x.to(device), rtol=0, atol=0, check_stride=True)
        print(json.dumps(dict(case='identity', dtype=name, direction=direction, bytes=x.nbytes,
                              compile_ms=compile_ms, direct=warm(lambda: x.to(device)),
                              explicit=warm(explicit))), flush=True)
    finally:
        resources.close()
        backend.close()


def compare(fn, args, profile):
    x = args[0]
    expected = fn(*args)
    for arm in ('eager', 'inductor', 'sym'):
        torch._dynamo.reset()
        backend = RelocBackend(compute_backend='inductor')
        graphs = []

        def capture(gm, values):
            run = backend(gm, values)
            graphs.append([gm.code, run.rewritten.code])
            return run

        def first():
            nonlocal run
            run = fn if arm == 'eager' else torch.compile(
                fn, backend='inductor' if arm == 'inductor' else capture,
                dynamic=False, fullgraph=True)
            return run(*args)

        run = None
        try:
            result, cold, _ = timed(first)
            torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)
            del result
            measurements = warm(lambda: run(*args))
            stats = backend.stats()
            if arm == 'sym':
                assert stats['replaced_regions'] == stats['plan_compiles'] == 1, stats
                assert stats['folded_executions'] == stats['native_executions'] == 24, stats
                assert not stats['fallbacks']
            events = device_events(lambda: run(*args)) if profile else None
            print(json.dumps(dict(case=fn.__name__, dtype=str(x.dtype).removeprefix('torch.'),
                                  arm=arm, cold_ms=cold, **measurements, bytes=x.nbytes,
                                  cuda_events=events, graphs=graphs, stats=stats)), flush=True)
        finally:
            backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', action='store_true')
    options = parser.parse_args()
    torch.manual_seed(355)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (torch.int32, torch.int64, torch.uint8, torch.bool):
            x = inputs(dtype)
            y = x.cuda()
            direct(x, 'h2d')
            direct(y, 'd2h')
            compare(upload, (x,), options.profile)
            compare(download, (y,), options.profile)
            if dtype in (torch.int32, torch.int64):
                table = torch.randn(256, 32, device='cuda:0')
                compare(lookup, (x, table), options.profile)


if __name__ == '__main__':
    main()
