"""Replay the #298 ogbn-products trace with a dynamic GraphSAGE graph."""
import argparse
import json
from math import ceil
from statistics import median

import torch

from bench.real_workloads.graphsage import make_model
from reloc_torch import RelocBackend
from .padded_stack import timed


def lookup(features, ids):
    return features.index_select(0, ids).half().cuda()


def compare(fn, features, trace, *, case, profile=False):
    full = case != "lookup"
    differences = []

    def args(batch):
        pair = features, batch["node_ids"]
        return (*pair, batch["edges"], batch["seeds"]) if full else pair

    def check(outputs):
        # Isolate the rewrite from differences in downstream Inductor math.
        eager, compiled = outputs["eager"], outputs["inductor"]
        torch.testing.assert_close(outputs["sym"], compiled, check_stride=True, rtol=0, atol=0)
        if not full:
            torch.testing.assert_close(compiled, eager, check_stride=True, rtol=0, atol=0)
            return
        differences.append(dict(
            logits_outside_tolerance=int((~torch.isclose(compiled, eager, rtol=.003, atol=.003)).sum()),
            label_changes=int((compiled.argmax(1) != eager.argmax(1)).sum())))
        if case == "request_preserve_casts":
            torch.testing.assert_close(compiled, eager, check_stride=True, rtol=.003, atol=.003)
            torch.testing.assert_close(compiled.argmax(1), eager.argmax(1))

    torch._dynamo.reset()
    backend = RelocBackend(compute_backend="inductor")
    graphs = []

    def capture(gm, inputs):
        compiled = backend(gm, inputs)
        graphs.append(dict(before=gm.code, after=compiled.rewritten.code))
        return compiled

    arms, results = {}, {}

    def first(name, impl):
        arms[name] = fn if name == "eager" else torch.compile(
            fn, backend=impl, dynamic=True, fullgraph=True)
        return arms[name](*args(trace[0]))

    try:
        outputs = {}
        for name, impl in (("eager", None), ("inductor", "inductor"), ("sym", capture)):
            outputs[name], cold, peak = timed(lambda: first(name, impl))
            results[name] = dict(cold_ms=cold, cold_peak=peak, samples_ms=[], peak_cuda_bytes=0)
        check(outputs)
        del outputs
        for run in arms.values():
            for _ in range(3):
                run(*args(trace[0]))
        names = list(arms)
        for i, batch in enumerate(trace):
            outputs = {}
            shift = i % len(names)
            for name in names[shift:] + names[:shift]:
                result, ms, peak = timed(lambda: arms[name](*args(batch)))
                outputs[name] = result
                row = results[name]
                row["samples_ms"].append(ms)
                row["peak_cuda_bytes"] = max(peak, row["peak_cuda_bytes"])
                del result
            check(outputs)
            del outputs
        for row in results.values():
            times = row["samples_ms"]
            row.update(p50_ms=median(times), p95_ms=sorted(times)[ceil(.95 * len(times)) - 1])
        stats = backend.stats()
        calls = len(trace) + 4
        rows = [batch["node_ids"].numel() for batch in trace]
        wire = [n * features.size(1) * 2 for n in rows]
        assert stats["native_executions"] == stats["folded_executions"] == calls, stats
        assert stats["typed_payload_bytes"] == sum(wire) + 4 * wire[0], stats
        assert not stats["fallbacks"] and stats["replaced_regions"] == len(graphs), stats
        print(json.dumps(dict(case=case, arms=results, stats=stats, eager_differences=differences,
                              graphs=graphs, rows=rows, feature_bytes=wire,
                              edge_bytes=[b["edges"].nbytes for b in trace] if full else [])), flush=True)
        if profile:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for name, run in arms.items():
                with torch.cuda.nvtx.range(name):
                    run(*args(trace[0]))
                    torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", help="graphsage-products.pt from bench.real_workloads.graphsage")
    parser.add_argument("--profile", action="store_true", help="capture one warmed request per arm")
    args = parser.parse_args()
    torch.set_num_threads(8)
    data = torch.load(args.artifact, weights_only=True, map_location="cpu")
    features = data["features"]
    model = make_model(torch, features.size(1), data["hidden"], data["classes"])
    model.load_state_dict(data["weights"])
    model.eval().to(device="cuda", dtype=torch.float16)

    def request(features, ids, edges, seeds):
        x = lookup(features, ids)
        return model(x, edges.cuda(), seeds)

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        compare(lookup, features, data["trace"], case="lookup")
        compare(request, features, data["trace"], case="request", profile=args.profile)
        # Also validate eager predictions without Inductor's MM + add rewrite.
        with torch._inductor.config.patch(pattern_matcher=False, emulate_precision_casts=True):
            compare(request, features, data["trace"], case="request_preserve_casts")


if __name__ == "__main__":
    main()
