"""Run each case in inference mode on a stream with completed wall times."""
import json
import math
import statistics
import time

import torch

from reloc_torch import RelocBackend


def measure(fn, args, *, prepare=None, dynamic=False, check=None, rounds=20, options=None, controls=None):
    def exact(actual, expected):
        torch.testing.assert_close(actual, expected, check_stride=True, rtol=0, atol=0, equal_nan=True)

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        def invoke(function):
            return function(*args) if prepare is None else function(prepare(*args))
        expected = invoke(fn)
        torch.cuda.synchronize()
        for name, call in {"eager": fn, "inductor": fn, "sym": fn, **(controls or {})}.items():
            torch._dynamo.reset()
            backend = RelocBackend(compute_backend="inductor", **(options or {}))
            graphs = []

            def capture(gm, inputs):
                compiled = backend(gm, inputs)
                graphs.append([gm.code, compiled.rewritten.code])
                return compiled

            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if name in ("inductor", "sym"):
                call = torch.compile(fn, backend=capture if name == "sym" else "inductor",
                                     fullgraph=True, dynamic=dynamic)
            result = invoke(call)
            torch.cuda.synchronize()
            cold = 1000 * (time.perf_counter() - start)
            (check or exact)(result, expected)
            del result
            for _ in range(3):
                invoke(call)
            torch.cuda.synchronize()
            samples = []
            for _ in range(rounds):
                start = time.perf_counter()
                result = invoke(call)
                torch.cuda.synchronize()
                samples.append(1000 * (time.perf_counter() - start))
                del result
            stats = backend.stats()
            keys = ("dynamo_compiles", "replaced_regions", "runtime_executions", "dispatches",
                    "fallbacks", "exclusions", "typed_payload_bytes", "region_bytes", "plans", "index_prepare_ns", "index_bytes")
            print(json.dumps(dict(arm=name, cold_ms=cold, samples_ms=samples,
                                  p50_ms=statistics.median(samples),
                                  p95_ms=sorted(samples)[math.ceil(.95 * rounds) - 1],
                                  peak_cuda_bytes=torch.cuda.max_memory_allocated() - baseline,
                                  graphs=graphs, **{k: stats[k] for k in keys if k in stats})))
            backend.close()
