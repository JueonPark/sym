"""Real-ESRGAN x4plus, matched conversion and image-to-host request timings."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch

from bench.real_workloads.realesrgan import forward, image_tensor, load_model, sha256
from reloc_torch import D2HPolicy, RelocBackend, _rgb8
from reloc_torch.fast import FastTransfers
from .padded_stack import timed


def host(x):
    return (x.cpu().float().clamp(0, 1) * 255).round().to(torch.uint8)


def pack(x):
    return (x.float().clamp(0, 1) * 255).round().to(torch.uint8)


def device(x):
    return pack(x).cpu()


def pinned(x):
    return torch.empty(x.shape, dtype=torch.uint8, device='cpu', pin_memory=True).copy_(x)


def measure(model, image, owner, samples, full_samples, trace=False):
    def infer():
        return forward(model, image, owner.device)

    source, model_first_ms, model_peak = timed(infer)
    expected = host(source)
    assert torch.isfinite(source).all()
    compiled = torch.compile(pack, fullgraph=True, dynamic=False)
    arms = {
        'host': host,
        'inductor_host': torch.compile(host, fullgraph=True, dynamic=False),
        'gpu': device,
        'inductor_gpu': lambda x: compiled(x).cpu(),
        'gpu_pin': lambda x: pinned(pack(x)),
        'inductor_pin': lambda x: pinned(compiled(x)),
        'triton_pin': lambda x: _rgb8.download(torch, x),
        'explicit_pin': owner.download_rgb8,
    }
    backends = {}
    for name, fn, policy in [
        ('auto', host, D2HPolicy()),
        ('auto_device', device, D2HPolicy()),
        *[(f'cut{i}', host, D2HPolicy(force_cut=i, allow_triton=False)) for i in range(6)],
    ]:
        backend = RelocBackend(compute_backend='inductor', d2h_policy=policy)
        backends[name] = backend
        arms[name] = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)

    def check(name, result):
        if (not torch.equal(result, expected) or result.stride() != expected.stride()
                or result.dtype != torch.uint8 or result.is_pinned() != name.endswith('_pin')):
            raise RuntimeError(f'{name} returned a different output')

    results = {}
    # Include lazy preparation in the first call. Later arms can reuse code.
    for name, fn in arms.items():
        result, cold, peak = timed(lambda: fn(source))
        check(name, result)
        del result
        row = results[name] = dict(cold_ms=cold, cold_peak=peak, pinned=name.endswith('_pin'))
        if name in backends:
            stats = backends[name].stats()
            assert stats['plan_compiles'] == stats['folded_executions'] == 1, stats
            choice = stats['d2h_bytes']
            row.update(selected=choice['selected'], original_cut=choice['original_cut'],
                       d2h_bytes=choice['observed_bytes'])
            if name == 'auto':
                row['candidates'] = choice['candidates']
        else:
            row['d2h_bytes'] = source.nbytes if name in ('host', 'inductor_host') else expected.nbytes

    if trace:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for name, fn in arms.items():
            with torch.cuda.nvtx.range(name):
                out = fn(source)
                torch.cuda.synchronize()
            check(name, out)
            del out
        torch.cuda.cudart().cudaProfilerStop()
        for backend in backends.values():
            backend.close()
        return dict(shape=list(expected.shape), arms=results)

    names = list(arms)
    for full, count, key in [(False, samples, 'conversion'), (True, full_samples, 'request')]:
        for name in names:
            fn = arms[name]
            out, first, peak = timed(lambda: fn(infer() if full else source))
            check(name, out)
            del out
            results[name][key] = dict(first_ms=first, first_peak=peak, ms=[], peak_cuda_bytes=0)
        for i in range(count):
            shift = (i * 5) % len(names)
            for name in names[shift:] + names[:shift]:
                fn = arms[name]
                out, elapsed, peak = timed(lambda: fn(infer() if full else source))
                check(name, out)
                del out
                row = results[name][key]
                row['ms'].append(elapsed)
                row['peak_cuda_bytes'] = max(row['peak_cuda_bytes'], peak)
        for name in names:
            row = results[name][key]
            row.update(p50_ms=median(row['ms']), p95_ms=sorted(row['ms'])[math.ceil(.95 * count) - 1])
        print(list(expected.shape), key, results['auto'][key]['p50_ms'], flush=True)

    for name, backend in backends.items():
        stats = backend.stats()
        calls = samples + full_samples + 3
        assert stats['folded_executions'] == calls and not stats['fallbacks']
        assert stats['d2h_bytes']['observed_bytes'] == results[name]['d2h_bytes'] * calls
        results[name].update(executions=calls, fallbacks=stats['fallbacks'], dispatches=stats['dispatches'])
        backend.close()
    return dict(shape=list(expected.shape), model_first_ms=model_first_ms, model_peak=model_peak,
                output_sha256=hashlib.sha256(expected.numpy().tobytes()).hexdigest(), arms=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--full-samples', type=int, default=8)
    parser.add_argument('--trace-height', type=int, choices=(720, 1440, 2160))
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.deterministic = True
    device_id = torch.device('cuda:0')
    model = load_model(torch, args.assets, device_id)
    report = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device_id), threads=8,
                  assets={n: sha256(args.assets / n) for n in
                          ('dog.jpg', 'RealESRGAN_x4plus.pth', 'arch_util.py', 'rrdbnet_arch.py')}, sizes=[])
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), FastTransfers(device_id) as owner:
        for size in ((320, 180), (640, 360), (960, 540)):
            if args.trace_height and size[1] * 4 != args.trace_height:
                continue
            torch._dynamo.reset()
            image = image_tensor(torch, args.assets / 'dog.jpg', size)
            report['sizes'].append(measure(model, image, owner, args.samples, args.full_samples,
                                           trace=bool(args.trace_height)))
            args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
