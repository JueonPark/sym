"""Compare host staging with moving the predicate and with fully resident inputs."""
import argparse
import json

import torch

from reloc_torch import RelocBackend
from .gather_rows import compare
from .padded_stack import device_events, timed, warm


def case(x, mask):
    return x.masked_fill(mask, -10000.).cuda()


def request(x, mask, bias):
    return (case(x, mask) + bias).relu()


def move(x, mask, bias):
    return (x.cuda().masked_fill(mask.cuda(), -10000.) + bias).relu()


def resident(x, mask, bias):
    return (x.masked_fill(mask, -10000.) + bias).relu()


def inputs():
    return torch.randn(512, 512), torch.rand(512, 1) < .3


def control(fn, inputs, expected, profile, *, approximate=False):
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
            return run(*inputs)

        run = None
        try:
            result, cold, _ = timed(first)
            tol = dict(atol=1e-5, rtol=1e-4) if approximate else dict(atol=0, rtol=0)
            torch.testing.assert_close(result, expected, check_stride=True, **tol)
            del result
            measurements = warm(lambda: run(*inputs))
            stats = backend.stats()
            if arm == 'sym':
                assert 'masked_fill' in graphs[0][1] and 'masked_fill_transfer' not in graphs[0][1]
                assert stats['masked_fill_mask_bytes'] == 0
            print(json.dumps(dict(case=type(fn).__name__ if approximate else fn.__name__, arm=arm,
                                  cold_ms=cold, **measurements, stats=stats, graphs=graphs,
                                  cuda_events=device_events(lambda: run(*inputs)) if profile else None)),
                  flush=True)
        finally:
            backend.close()


def detr_attention(profile):
    # Exercise the segmentation head's actual CUDA-only fill without downloading weights.
    from transformers.models.detr.modeling_detr import DetrMHAttentionMap

    model = DetrMHAttentionMap(256, 256, 8).eval().cuda()
    args = (torch.randn(1, 100, 256, device='cuda'),
            torch.randn(1, 256, 25, 38, device='cuda'),
            torch.rand(1, 25, 38, device='cuda') < .2)
    control(model, args, model(*args), profile, approximate=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--detr', action='store_true')
    options = parser.parse_args()
    torch.manual_seed(354)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        x, mask = inputs()
        bias = torch.randn_like(x, device='cuda:0')
        compare(case, (x, mask), options.profile, cpu_allocations=True, operand_bytes='mask_bytes')
        compare(request, (x, mask, bias), options.profile, operand_bytes='mask_bytes')
        expected = request(x, mask, bias)
        control(move, (x, mask, bias), expected, options.profile)
        control(resident, (x.cuda(), mask.cuda(), bias), expected, options.profile)
        if options.detr:
            detr_attention(options.profile)


if __name__ == '__main__':
    main()
