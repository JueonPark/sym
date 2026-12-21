"""DETR COCO boundary and complete requests, including an unfused Sym control."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import pad

from bench.real_workloads.detr import MODEL, load_requests
from reloc_torch import RelocBackend
from reloc_torch.fx_import import import_graph


def pixels(a, b):
    h = max(a.shape[1], b.shape[1])
    w = max(a.shape[2], b.shape[2])
    return torch.stack([pad(x.to("cuda:0"), (0, w - x.shape[2], 0, h - x.shape[1]))
                        for x in (a, b)])


def copy_pixels(a, b):
    h = max(a.shape[1], b.shape[1])
    w = max(a.shape[2], b.shape[2])
    dst = torch.zeros((2, 3, h, w), dtype=a.dtype, device="cuda:0")
    dst[0, :, :a.shape[1], :a.shape[2]].copy_(a)
    dst[1, :, :b.shape[1], :b.shape[2]].copy_(b)
    return dst


def timed(call):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    output = call()
    torch.cuda.synchronize()
    return output, 1000 * (perf_counter() - start), torch.cuda.max_memory_allocated() - baseline


def warm(call):
    for _ in range(3):
        call()
    samples, peaks = [], []
    for _ in range(20):
        result, ms, peak = timed(call)
        samples.append(ms)
        peaks.append(peak)
        del result
    return dict(p50_ms=median(samples), p95_ms=sorted(samples)[18], peak_cuda_bytes=max(peaks))


def device_events(call):
    """Count device activity for a single warm boundary outside timed runs."""
    with torch.profiler.profile() as trace:
        call()
        torch.cuda.synchronize()
    return Counter(e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA)


def main():
    from transformers import AutoImageProcessor, DetrForObjectDetection

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--revision", default="1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b")
    parser.add_argument("--profile", action="store_true", help="Collect CUDA copy and kernel counts")
    parser.add_argument("--copy-regions", action="store_true",
                        help="Compare explicit destination writes against eager and Inductor")
    args = parser.parse_args()
    args.batches = 1
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=args.revision)
    device = torch.device("cuda:0")
    model = DetrForObjectDetection.from_pretrained(MODEL, revision=args.revision).eval().to(device)
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        batch, = load_requests(torch, processor, args, device)
        images = batch.images
        mask = batch.mask.clone()

        def detect(x):
            result = model(pixel_values=x, pixel_mask=batch.mask)
            return result.logits, result.pred_boxes

        expected = pixels(*images)
        reference = detect(expected)
        source = sum(x.nbytes for x in images)
        print(json.dumps(dict(ids=batch.ids, shapes=[list(x.shape) for x in images],
                              source_bytes=source, batch_bytes=expected.nbytes,
                              padded_bytes=expected.nbytes - source,
                              pinned=[x.is_pinned() for x in images],
                              gpu=torch.cuda.get_device_name(), torch=torch.__version__)))
        assemble = copy_pixels if args.copy_regions else pixels
        arms = ("eager", "inductor", "copy") if args.copy_regions else ("eager", "inductor", "separate", "stack")
        for arm in arms:
            torch._dynamo.reset()
            graphs, staging = [], []
            backend = RelocBackend(compute_backend="inductor",
                                   importer=partial(import_graph, fold_stacks=arm == "stack"))
            record = backend.diagnostics.record_staging

            def observe(rows):
                if len(staging) < len(images):
                    staging.extend(rows)
                record(rows)

            backend.diagnostics.record_staging = observe

            def capture(gm, inputs):
                compiled = backend(gm, inputs)
                graphs.append([gm.code, compiled.rewritten.code])
                return compiled

            def compile_and_run():
                nonlocal fn
                fn = assemble if arm == "eager" else torch.compile(
                    assemble, fullgraph=True, dynamic=False,
                    backend="inductor" if arm == "inductor" else capture)
                return fn(*images)

            fn = None
            result, cold, _ = timed(compile_and_run)
            torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)
            if args.copy_regions:
                untouched = ~mask[:, None].expand_as(result)
                assert torch.equal(result[untouched].view(torch.uint8), expected[untouched].view(torch.uint8))
            torch.testing.assert_close(detect(result), reference, rtol=1e-4, atol=1e-4)
            assert torch.equal(batch.mask, mask)
            del result
            boundary = warm(lambda: fn(*images))
            request = warm(lambda: detect(fn(*images)))
            stats = backend.stats()
            if arm in ("stack", "separate", "copy"):
                assert stats["replaced_regions"] == (2 if arm == "separate" else 1)
                assert stats["folded_executions"] == 47 * stats["replaced_regions"]
                assert not stats["fallbacks"]
            events = device_events(lambda: fn(*images)) if args.profile else None
            print(json.dumps(dict(arm=arm, cold_boundary_ms=cold, boundary=boundary, request=request,
                                  cuda_events=events,
                                  graphs=graphs, staging=staging, stats=stats)), flush=True)
            backend.close()


if __name__ == "__main__":
    main()
