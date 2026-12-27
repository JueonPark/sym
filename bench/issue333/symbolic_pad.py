"""Compare static padding and dynamic padding to a second image's dimensions."""
import json

import torch
from torch.nn.functional import pad

from reloc_torch import RelocBackend
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir

from .measure import measure


def transfer(image, target):
    widths = (0, target.size(1) - image.size(1), 0, target.size(0) - image.size(0))
    return pad(image.to("cuda:0"), widths, value=3.5)


def request(image, target):
    return torch.relu(transfer(image, target))


def inputs(h, w, height, width):
    image = torch.arange(h * w, dtype=torch.float32).reshape(h, w) - h * w // 2
    return image, torch.empty(height, width)


def reuse():
    backend = RelocBackend(compute_backend="inductor")

    reports = []
    record = backend.diagnostics.record_staging

    def record_staging(rows):
        reports.extend(rows)
        record(rows)

    backend.diagnostics.record_staging = record_staging

    def capture(gm, args):
        region, = import_graph(gm, args).candidates
        print(json.dumps({"mlir": emit_mlir(region.recipe)}))
        return backend(gm, args)

    try:
        torch._dynamo.reset()
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(transfer, backend=capture, fullgraph=True, dynamic=True)
            for dims in [(721, 1279, 800, 1344), (989, 655, 1024, 672), (743, 1189, 743, 1189),
                         (721, 1279, 720, 1344)]:
                reports.clear()
                args = inputs(*dims)
                out = run(*args)
                torch.testing.assert_close(out, transfer(*args), rtol=0, atol=0, check_stride=True)
                keys = ("dynamo_compiles", "plan_compiles", "replaced_regions", "runtime_executions",
                        "fallbacks", "staging_decisions")
                stats = backend.stats()
                print(json.dumps(dict(dims=dims, staging=reports, input_bytes=args[0].nbytes, output_bytes=out.nbytes,
                                      **{k: stats[k] for k in keys})))
    finally:
        backend.close()


if __name__ == "__main__":
    args = inputs(721, 1279, 800, 1344)
    for fn, dynamic in [(transfer, True), (request, True), (transfer, False)]:
        print(json.dumps({"case": fn.__name__, "dynamic": dynamic}))
        measure(fn, args, dynamic=dynamic)
    reuse()
