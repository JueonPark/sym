"""Inspect a complete packed restore and forward using the #302 v2 inputs."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter_ns

import torch
from transformers import DynamicCache

import common as workload  # #302 Wiki helper
from bench.real_workloads.qwen import pack_cache, restore_cache
from reloc_torch import RelocBackend, analyze_consumer_reads, analyze_uploads


def measure(model, request, rounds):
    def step(host, suffix):
        packed = host.to('cuda:0', non_blocking=True)
        cache = restore_cache(DynamicCache, list(packed.transpose(1, 2).contiguous().unbind(0)))
        out = workload.forward(model, suffix.to('cuda:0'), cache)
        return out.logits, out.past_key_values

    backend = RelocBackend()
    captures = []

    def capture(gm, inputs):
        captures.append((gm, inputs))
        return backend(gm, inputs)

    def snapshot():
        logits, cache = run(host, request['tail'])
        return [(x.cpu(), x.stride()) for x in (logits, *workload.all_kv(cache))]

    try:
        host = pack_cache(torch, workload.forward(model, request['prefix'].cuda()).past_key_values)
        run = torch.compile(step, backend=capture, dynamic=False, fullgraph=True)
        reference = snapshot()
        (gm, inputs), = captures
        before = backend.stats()
        code = gm.code, str(gm.graph)
        baseline = analyze_uploads(gm, inputs)
        reports = analyze_consumer_reads(gm, inputs)
        assert tuple(r.upload for r in reports) == baseline.uploads
        samples = []
        for i in range(-2, rounds):
            times = {}
            pair = [('movement', analyze_uploads, baseline), ('reads', analyze_consumer_reads, reports)]
            for name, fn, expected in (pair if i % 2 else reversed(pair)):
                start = perf_counter_ns()
                result = fn(gm, inputs)
                times[name] = perf_counter_ns() - start
                assert result == expected
            if i >= 0:
                times['change_pct'] = 100 * (times['reads'] / times['movement'] - 1)
                samples.append(times)

        assert code == (gm.code, str(gm.graph)) and before == backend.stats()
        for (x, sx), (y, sy) in zip(reference, snapshot(), strict=True):
            assert sx == sy and x.dtype == y.dtype and torch.equal(x, y)
        after = backend.stats()
        assert len(captures) == 1 and before['dispatches']['async_h2d'] == 1
        assert after['dispatches'] == {k: 2 * v for k, v in before['dispatches'].items()}

        packed, = [r for r in reports if r.reads]
        reads = [r for r in packed.reads if r.kind == 'consumer']
        assert len(reads) == host.size(0) and not packed.exclusions
        attention = [i for i, n in enumerate(gm.graph.nodes) if 'scaled_dot_product' in str(n.target)]
        assert len(attention) * 2 == len(reads)
        for i, read in enumerate(reads):
            assert read.span == (i * host.stride(0), (i + 1) * host.stride(0))
            assert read.region.shape == (1, host.size(2), host.size(1), host.size(3))
            assert read.region.strides[1:] == (host.stride(2), host.stride(1), 1)
            assert len(read.copies) == 2 and sum(p < read.position for p in attention) == i // 2
        return dict(length=host.size(1), prompt=request['prompt_sha'], nodes=len(gm.graph.nodes),
                    attention=attention, reports=[asdict(r) for r in reports], samples_ns=samples,
                    dispatches=[before['dispatches'], after['dispatches']], checked_outputs=len(reference))
    finally:
        backend.close()
        torch._dynamo.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rounds', type=int, default=20)
    args = parser.parse_args()
    workload.config()
    requests = workload.requests([2048, 16384], n=1)
    model = workload.load_model()
    data = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), model=workload.REV)
    with torch.inference_mode():
        data['cases'] = [measure(model, items[0], args.rounds) for items in requests.values()]
    with args.output.open('x') as file:
        json.dump(data, file, indent=2)


if __name__ == '__main__':
    main()
