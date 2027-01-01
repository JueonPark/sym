"""Matched direct and prepared weight submissions. Diagnostics use fresh owners."""
from contextlib import ExitStack
from time import perf_counter_ns as clock

from .probe import count_work


SHAPES = {'small': [(64, 128)] * 2,
          'decode': [(1024, 1024)] * 4 + [(1024, 4096), (4096, 1024)]}
WARMUPS, SAMPLES, DIAGNOSTICS = 5, 50, 10
SCRATCH = 64 << 20


def measure(case, path):
    import torch
    from reloc_torch import PreparedWireWeights, FastTransfers, FastWeights

    if path not in ('direct', 'prepared'):
        raise ValueError(path)
    rng = torch.Generator().manual_seed(264)
    pairs = [(torch.randint(-127, 128, shape, dtype=torch.int8, generator=rng),
              torch.linspace(.001, .01, shape[1])) for shape in SHAPES[case]]
    expected = [(q.float() * s).t().contiguous().half().cuda() for q, s in pairs]
    names = tuple(map(str, range(len(pairs))))

    def owners(stack):
        weights = stack.enter_context(PreparedWireWeights(
            dtype='float16', gather_threads=1, max_in_flight=1, max_scratch_bytes=SCRATCH,
            **({'max_prepared_groups': 0} if hasattr(PreparedWireWeights, 'prepare_group') else {})))
        if path == 'direct':
            return weights, None, weights
        fast = stack.enter_context(FastTransfers(contexts=1, gather_threads=1, max_scratch_bytes=SCRATCH))
        if not fast.native_views:
            raise RuntimeError('prepared control requires RELOC_ENABLE_TORCH_EXT')
        return weights, fast, FastWeights(fast, weights)

    def bind(weights):
        for name, (codes, scales) in zip(names, pairs, strict=True):
            weights.prepare(name, codes, scales)

    def finish(handle):
        if path == 'direct':
            with handle:
                return handle.wait().tensors
        return handle.wait()

    def check(outputs):
        for actual, ref in zip(outputs, expected, strict=True):
            if (actual.dtype != ref.dtype or actual.stride() != ref.stride() or
                    not torch.equal(actual.view(torch.int16), ref.view(torch.int16))):
                raise ValueError('weight output mismatch')

    def sample(*, submit_only=False):
        torch.cuda.synchronize()
        start = clock()
        handle = loader.submit(names)
        if submit_only:
            elapsed = clock() - start
        outputs = finish(handle)
        torch.cuda.synchronize()
        if not submit_only:
            elapsed = clock() - start
        check(outputs)
        return elapsed

    torch.cuda.synchronize()
    with ExitStack() as stack:
        start = clock()
        weights, fast, loader = owners(stack)
        setup = clock() - start
        start = clock()
        bind(weights)
        binding = clock() - start
        first = sample()
        for _ in range(WARMUPS):
            sample()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        completed = [sample() for _ in range(SAMPLES)]
        peak = torch.cuda.max_memory_allocated() - base
        submit = [sample(submit_only=True) for _ in range(SAMPLES)]
        stats = weights.stats()
        resources = fast.stats()['resources'] if fast else stats['queue']['resources']
        memory = dict(prepared_bytes=stats['prepared_bytes'], pinned_bytes=stats['pinned_bytes'],
                      torch_peak_delta=peak, scratch_peak=resources['peak_live_bytes'],
                      scratch_retained=resources['retained_bytes'])

    work = {}
    with ExitStack() as stack:
        weights, fast, loader = owners(stack)
        with count_work(fast) as work['bind']:
            bind(weights)
        for phase, count in [('first', 1), ('warm', DIAGNOSTICS)]:
            with count_work(fast) as work[phase]:
                for _ in range(count):
                    check(finish(loader.submit(names)))
    return dict(setup_ns=setup, bind_ns=binding, first_ns=first, completed_ns=completed,
                submit_ns=submit, memory=memory, work=work)
