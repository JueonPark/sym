"""Run one side of a paired #457 weight transfer comparison."""
import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from time import perf_counter_ns as clock
from unittest.mock import patch

import pyreloc
import torch
from reloc_torch import FastTransfers, FastWeights, PreparedWireWeights
from reloc_torch.fast import _load_native_views

from bench.issue457.probe import count_work
from bench.issue457.submission import SCRATCH, SHAPES


def profile(stack):
    """Isolate nested host phases from uninstrumented timing."""
    def watch(obj, name, label):
        original = getattr(obj, name)

        def wrapped(*args, **kwargs):
            with torch.cuda.nvtx.range(label):
                return original(*args, **kwargs)
        stack.enter_context(patch.object(obj, name, wrapped))

    from reloc_torch.asynchronous import TransferQueue
    watch(TransferQueue, '_fits' if hasattr(TransferQueue, '_fits') else 'can_submit', 'admit')
    watch(FastTransfers, '_retire', 'retire')
    watch(torch, 'empty_strided', 'allocate')
    watch(_load_native_views().PreparedTensorGroup, 'rebind', 'rebind')
    watch(pyreloc, 'submit_dispatch_group', 'native')
    watch(pyreloc.DispatchCompletion, 'wait', 'wait')


def measure(case, arm, trace):
    gen = torch.Generator().manual_seed(264)
    pairs = [(torch.randint(-127, 128, shape, dtype=torch.int8, generator=gen),
              torch.linspace(.001, .01, shape[1])) for shape in SHAPES[case]]
    refs = [(q.float() * s).t().contiguous().half().cuda() for q, s in pairs]
    names = tuple(map(str, range(len(pairs))))
    opts = {}
    if arm == 'direct' and hasattr(PreparedWireWeights, 'prepare_group'):
        opts['max_prepared_groups'] = 0
    with ExitStack() as stack:
        torch.cuda.synchronize()
        t = clock()
        w = stack.enter_context(PreparedWireWeights(dtype='float16', max_in_flight=2,
                                gather_threads=1, max_scratch_bytes=SCRATCH, **opts))
        fast = None
        if arm == 'fast':
            fast = stack.enter_context(FastTransfers(contexts=1, gather_threads=1, max_scratch_bytes=SCRATCH))
        loader = FastWeights(fast, w) if fast else w
        setup = clock() - t
        t = clock()
        for name, pair in zip(names, pairs):
            w.prepare(name, *pair)
        pack = clock() - t
        group = None
        bind = 0
        if arm == 'bound':
            t = clock()
            group = stack.enter_context(w.prepare_group(names))
            bind = clock() - t
            assert group.native

        def submit():
            return group.submit() if group else loader.submit(names)

        def finish(handle):
            if fast:
                return handle.wait()
            with handle:
                return handle.wait().tensors

        def check(outputs):
            for actual, ref in zip(outputs, refs, strict=True):
                assert actual.dtype == ref.dtype and actual.stride() == ref.stride()
                assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))

        def sample(label=None):
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(label) if label else nullcontext():
                start = clock()
                handle = submit()
                returned = clock()
                outputs = finish(handle)
                torch.cuda.synchronize()
                completed = clock()
            check(outputs)
            return returned - start, completed - start

        first = sample()
        for _ in range(10):
            sample()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        if trace:
            profile(stack)
        samples = [sample(f'460:{arm}:{i}' if trace else None) for i in range(100 if trace else 200)]
        peak = torch.cuda.max_memory_allocated() - base
        stats = w.stats()
        resources = fast.stats()['resources'] if fast else stats['queue']['resources']
        memory = dict(prepared=stats['prepared_bytes'], pinned=stats['pinned_bytes'],
                      torch_peak=peak, scratch_peak=resources['peak_live_bytes'],
                      scratch_retained=resources['retained_bytes'])
        if trace:
            return
        extra = None
        if group:
            with group.submit() as a:
                start = clock()
                b = group.submit()
                extra = clock() - start
                check(finish(b))
                check(a.wait().tensors)
            assert group.stats()['group_constructions'] == 2
        with count_work(fast) as work, patch.object(torch, 'empty_strided', wraps=torch.empty_strided) as alloc:
            for _ in range(10):
                handles = [submit() for _ in range(2 if group else 1)]
                for h in handles:
                    check(finish(h))
            work['empty_strided'] = alloc.call_count
        if group:
            assert group.stats()['group_constructions'] == 2
            assert work['rebinds'] == 20 and not any(work[k] for k in
                ('python_requests', 'python_groups', 'native_groups', 'full_views', 'parameter_snapshots'))
        return dict(setup=setup, pack=pack, bind=bind, first=first, extra=extra,
                    samples=samples, memory=memory, work=work, slots=group.stats() if group else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--rotate', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.cuda.set_device(0)
    arms = ['fast', 'direct']
    if hasattr(PreparedWireWeights, 'prepare_group'):
        arms += ['bound', 'named']
    if args.rotate % 2:
        arms[:2] = reversed(arms[:2])
    cases = ['decode'] if args.trace else SHAPES
    with torch.inference_mode():
        result = {case: {arm: measure(case, arm, args.trace) for arm in arms} for case in cases}
    libs = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                   if 'libreloc_runtime.so' in line})
    args.output.write_text(json.dumps(dict(results=result, libs=libs, torch=torch.__version__,
                                          device=torch.cuda.get_device_name())))
