"""Collect one side of a #461 process pair on the pinned #424 checkpoint."""
import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import random
from time import perf_counter_ns as clock
from unittest.mock import patch

import pyreloc
import torch
from safetensors import safe_open

from bench.issue333.row_scale import project, quantize, restore
from bench.issue401 import row_scale as study
from bench.issue457.probe import count_work
from bench.real_workloads.realesrgan import sha256
from reloc_torch import RelocBackend, compat
from reloc_torch import row_scale
from reloc_torch.fast import _load_native_views

NEW = hasattr(row_scale.RowUploads, '_submit_bound')
EXTRA = ('row_scale_bindings', 'row_scale_rebinds', 'row_scale_evictions', 'row_scale_one_shots')
ARMS = (study.FX, study.SYM)


def profile(stack):
    """Only installed after compilation, in the separate trace process."""
    from reloc_torch import dispatch, group

    def watch(obj, name, tag):
        original = getattr(obj, name)

        def wrapper(*args, **kwargs):
            with torch.cuda.nvtx.range(tag):
                return original(*args, **kwargs)
        stack.enter_context(patch.object(obj, name, wrapper))

    watch(row_scale, 'guard', 'guard')
    watch(torch.cuda.Stream, 'query', 'producer')
    watch(row_scale.RowUploads, 'submit', 'row_submit')
    watch(row_scale.RowUploads, '_retire', 'retire')
    watch(dispatch, '_parameter_snapshot', 'snapshot')
    watch(dispatch, 'prepare_typed_transfer', 'prepare')
    watch(group, 'prepare_transfer_group', 'python_group')
    watch(pyreloc, 'prepare_dispatch_group', 'native_group')
    watch(_load_native_views().PreparedTensorGroup, 'rebind', 'rebind')
    watch(torch, 'empty_strided', 'allocation')
    watch(pyreloc, 'submit_dispatch_group', 'native')
    watch(pyreloc.DispatchCompletion, 'wait_stream', 'order')


def measure(name, tensors, rng, trace):
    torch._dynamo.reset()
    fn = project if name.startswith('project/') else restore
    ref = fn(*tensors)
    graphs, samples, first, memory = {}, [], {}, {}
    backend = RelocBackend(compute_backend='inductor')

    def capture(arm):
        def compile_graph(gm, inputs):
            assert arm not in graphs, 'unexpected recompile'
            before = gm.code
            if arm == study.FX:
                run, after = compat.compile_inductor(gm, inputs, {}), before
            else:
                run = backend(gm, inputs)
                after = run.rewritten.code
            graphs[arm] = dict(before=before, after=after, path=arm, stats={})
            return run
        return compile_graph

    def check(out):
        assert out.shape == ref.shape and out.dtype == ref.dtype and out.stride() == ref.stride()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), name

    with ExitStack() as stack:
        stack.callback(backend.close)
        runs = {a: torch.compile(fn, backend=capture(a), dynamic=False, fullgraph=True) for a in ARMS}
        order = list(ARMS)
        for i in range(-1 - study.WARMUPS, study.SAMPLES):
            if i == 0 and trace:
                profile(stack)
            rng.shuffle(order)
            block = {}
            for arm in order:
                if arm == study.SYM:
                    backend.stats()  # retire the preceding completed transfer
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                label = 'sym' if arm == study.SYM else 'fx'
                nvtx = torch.cuda.nvtx.range
                with nvtx(f'461:{name}:{label}:{i}') if trace and i >= 0 else nullcontext():
                    start = clock()
                    out = runs[arm](*tensors)
                    submitted = clock()
                    torch.cuda.synchronize()
                    done = clock()
                block[arm] = [(submitted-start)/1000, (done-start)/1000]
                if i >= 0:
                    memory[arm] = max(memory.get(arm, 0), torch.cuda.max_memory_allocated()-base)
                check(out)
                del out
            if i >= 0:
                samples.append(block)
            elif not first:
                first = block
        stats = backend.stats()
        study.check_graphs(name, graphs, None)
        study.check_dispatch(name, stats)
        if NEW:
            assert stats['row_scale_bindings'] == 1 and stats['row_scale_rebinds'] == len(samples) + study.WARMUPS
        fields = study.COUNTERS + (EXTRA if NEW else ())
        result = dict(first_us=first, samples_us=samples, peak_cuda=memory, graphs=graphs,
                      stats={k: stats[k] for k in fields})
        if not trace:
            uploads = backend._row_uploads
            resources = uploads._resources.stats()['typed']
            result['scratch'] = {k: resources[k] for k in ('peak_live_bytes', 'retained_bytes')}
            with count_work() as counts:
                for _ in range(10):
                    torch.cuda.synchronize()
                    check(runs[study.SYM](*tensors))
                    backend.stats()
            result['work'] = counts
            if NEW:
                binder, _ = next(iter(uploads._idle.values()))
                result['native'] = binder.stats()
                assert result['native']['group_constructions'] == 1
                assert counts['rebinds'] == 10 and counts['parameter_snapshots'] == 10
                assert not any(counts[k] for k in ('python_requests', 'python_groups', 'native_groups', 'full_views'))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('pair', type=int)
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()
    assert sha256(args.checkpoint) == study.CHECKPOINT
    torch.set_num_threads(8)
    seed = 461 + args.pair
    torch.manual_seed(seed)
    rng = random.Random(seed)
    result = dict(candidate=NEW, seed=seed, checkpoint=study.CHECKPOINT,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cases={})
    cases = list(study.schedule('test').items())
    rng.shuffle(cases)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), safe_open(
            args.checkpoint, framework='pt', device='cpu') as weights:
        for name, shape in cases:
            print(name, flush=True)
            endpoint, layer = name.split('/')
            key = 'transformer_blocks.0.' + layer
            q, s = quantize(weights.get_tensor(key + '.weight'))
            assert tuple(q.shape) == shape and q.is_pinned() and s.is_pinned()
            tensors = (q, s)
            if endpoint == 'project':
                bias = weights.get_tensor(key + '.bias').cuda().half()
                x = torch.randn(1, 128, shape[1], device='cuda:0', dtype=torch.float16)
                tensors += (x, bias)
            result['cases'][name] = measure(name, tensors, rng, args.trace)
    args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
