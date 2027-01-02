"""Measure conditional FX lowering and charge every distinct compilation."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from bench.issue470.capture import independent, join_pair, qwen_restore
from reloc_torch import RelocBackend, compat


def timed(fn, *args):
    start = perf_counter_ns()
    result = fn(*args)
    return result, perf_counter_ns() - start


def compile_graph(gm, inputs):
    clone = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
    compiled, elapsed = timed(compat.compile_inductor, clone, inputs, {'triton.cudagraphs': False})
    actual = compiled(*inputs)
    torch.testing.assert_close(actual, gm(*inputs), check_stride=True)
    torch.cuda.synchronize()
    return elapsed


def measure(backend, fn, inputs):
    captures = []

    def capture(gm, examples):
        captures.append((gm, examples))
        return gm.forward

    torch.compile(fn, backend=capture, dynamic=False, fullgraph=True)(*inputs)
    (gm, examples), = captures
    torch.cuda.synchronize()
    plans, first = timed(backend.prefetch_schedules, gm, examples)
    graphs = {v.plan_id: str(v.graph) for v in plans.variants}
    samples = []
    for i in range(55):
        repeat, elapsed = timed(backend.prefetch_schedules, gm, examples)
        assert graphs == {v.plan_id: str(v.graph) for v in repeat.variants}
        assert repeat.rejection == plans.rejection
        if i >= 5:
            samples.append(elapsed)

    row = dict(graphs=graphs, rejection=plans.rejection, first_ns=first, lowering_ns=samples,
               regions=[region.code for region in plans.regions])
    if fn is join_pair:
        assert len(plans.variants) == 3 and len(plans.regions) == 2
        # Both host programs call the same two pure regions. The join
        # fixture has one direct upload argument per region, in FX order.
        row['intact_ns'] = compile_graph(gm, examples)
        row['transfer_ns'] = []
        row['region_ns'] = []
        for transfer, region, source in zip(plans.transfers, plans.regions, inputs, strict=True):
            _, elapsed = timed(backend.compile_recipe, transfer.recipe)
            row['transfer_ns'].append(elapsed)
            row['region_ns'].append(compile_graph(region, [source.cuda()]))
        row['plan_compiles'] = backend.stats()['plan_compiles']
    else:
        assert len(plans.variants) == 1 and plans.rejection is not None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.manual_seed(471)
    data = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), cases={})
    backend = RelocBackend(compute_backend='inductor')
    try:
        with torch.inference_mode():
            for fn, count, shape in ((join_pair, 2, (512, 512)), (independent, 2, (512, 512)),
                                     (qwen_restore, 1, (72, 2048, 8, 128))):
                inputs = [torch.randn(shape, dtype=torch.bfloat16, pin_memory=True) for _ in range(count)]
                data['cases'][fn.__name__] = measure(backend, fn, inputs)
    finally:
        backend.close()
    with args.output.open('x') as file:
        json.dump(data, file, indent=2)


if __name__ == '__main__':
    main()
