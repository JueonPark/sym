"""Charge the intact and split Inductor graphs separately. No asynchronous driver."""
import argparse
import copy
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import torch

from reloc_torch import RelocBackend, analyze_consumer_reads, compat


def packed(host, tail):
    x = host.to('cuda:0', non_blocking=True)
    pieces = x.transpose(1, 2).contiguous().unbind(0)
    cache = [torch.cat((torch.tensor([], dtype=host.dtype, device='cuda:0'),
                        part.unsqueeze(0)), dim=2) for part in pieces]
    return tuple(torch.cat((part, tail), dim=2) for part in cache)


def strided(host):
    x = host.to('cuda:0', non_blocking=True)[1::2].T
    return torch.sin(x[:, :3]), torch.relu(x[:, 3:])


def timed(fn, *args):
    start = perf_counter_ns()
    value = fn(*args)
    return value, perf_counter_ns() - start


def compile_graph(label, graph, args):
    print('COMPILING', label, file=sys.stderr, flush=True)
    return timed(compat.compile_inductor, copy.deepcopy(graph), list(args), {'triton.cudagraphs': False})


def measure(fn, inputs, backend):
    captures = []

    def capture(gm, examples):
        captures.append((gm, examples))
        return gm.forward

    expected = torch.compile(fn, backend=capture, dynamic=False, fullgraph=True)(*inputs)
    (gm, examples), = captures
    torch.cuda.synchronize()
    plans, lowering = timed(backend.consumer_partitions, gm, examples)
    if plans.rejection:
        raise AssertionError(plans.rejection)
    reports, analysis = timed(analyze_consumer_reads, gm, examples)
    assert reports == plans.reports
    intact, base = compile_graph(fn.__name__ + '.intact', gm, examples)
    torch.testing.assert_close(intact(*examples), expected, rtol=0, atol=0, check_stride=True)
    torch.cuda.synchronize()
    costs, actual, slots = [], [], []
    for i, (group, graph) in enumerate(zip(plans.partitions, plans.regions, strict=True)):
        # Reference only. Each region takes a fresh flat backing followed
        # by its unchanged append operand, if present.
        slot = inputs[0].flatten()[group.begin:group.end].cuda()
        args = (slot, *inputs[1:])
        call, cost = compile_graph(f'{fn.__name__}.region{i}', graph, args)
        costs.append(cost)
        actual.extend(call(*args))
        slot.fill_(float('nan'))
        slots.append([group.begin, group.end])
        torch.cuda.synchronize()
    torch.testing.assert_close(tuple(actual), expected, rtol=0, atol=0, check_stride=True)
    return dict(variants=[v.plan_id for v in plans.variants], slots=slots,
                peak_bytes=[v.peak_destination_bytes for v in plans.variants],
                nodes=len(gm.graph.nodes), elided=plans.elided, outputs=len(expected),
                analysis_ns=analysis, lowering_ns=lowering, intact_ns=base, regions_ns=costs,
                extra_setup_pct=100 * (lowering + sum(costs)) / base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.manual_seed(478)
    backend = RelocBackend(compute_backend='inductor')
    data = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name())
    try:
        with torch.inference_mode():
            host = torch.randn(72, 2048, 8, 128, dtype=torch.bfloat16, pin_memory=True)
            tail = torch.randn(1, 8, 32, 128, dtype=host.dtype, device='cuda:0')
            data['packed'] = measure(packed, (host, tail), backend)
            data['strided'] = measure(strided, (torch.randn(13, 8, pin_memory=True),), backend)
    finally:
        backend.close()
    with args.output.open('x') as f:
        json.dump(data, f, indent=2)


if __name__ == '__main__':
    main()
