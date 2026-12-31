"""Single-thread diagnostics for the Python → libreloc boundary of a submission."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from unittest.mock import patch


@contextmanager
def count_work(fast=None):
    """Patch only a diagnostic span. Sample the native counters outside it."""
    import pyreloc
    from reloc_torch import dispatch, group, transport
    from reloc_torch.fast import _load_native_views

    bridge = _load_native_views()
    before = fast.stats() if fast else None
    calls = Counter()
    work = dict(python_requests=0, python_groups=0, parameter_snapshots=0,
                full_views=0, native_groups=0, rebinds=0, reports=0, native_calls=calls)

    def watch(owner, name, counter=None, *, native=True):
        original = getattr(owner, name)
        label = name if owner is pyreloc else f'{owner.__name__}.{name}'
        getter = isinstance(original, property)
        fn = original.fget if getter else original

        def counted(*args, **kwargs):
            result = fn(*args, **kwargs)
            if native:
                calls[label] += 1
            if counter:
                work[counter] += 1
            return result

        stack.enter_context(patch.object(owner, name, property(counted) if getter else counted))

    with ExitStack() as stack:
        for cls in (dispatch.PreparedTypedTransfer, transport.PreparedTransfer):
            watch(cls, '__init__', 'python_requests', native=False)
        watch(group.PreparedTransferGroup, '__init__', 'python_groups', native=False)
        watch(dispatch, '_parameter_snapshot', 'parameter_snapshots', native=False)

        for name in ('bind_typed', 'prepare_dispatch_template', 'submit_dispatch_group'):
            watch(pyreloc, name)
        for name in ('selection', 'capability'):
            watch(pyreloc.DispatchTemplate, name)
        watch(pyreloc.BufferView, '__init__', 'full_views')
        watch(pyreloc.TransferResourceCache, 'closed')
        watch(pyreloc.TransferResourceCache, '__init__')
        watch(pyreloc.DispatchResources, '__init__')
        watch(pyreloc, 'prepare_dispatch_group', 'native_groups')
        watch(pyreloc, 'rebind_dispatch_group', 'rebinds')
        if bridge:
            watch(bridge.PreparedTensorGroup, '__init__')
            watch(bridge.PreparedTensorGroup, 'prepare', 'native_groups')
            watch(bridge.PreparedTensorGroup, 'rebind', 'rebinds')
        for name in ('wait', 'query', 'wait_stream'):
            watch(pyreloc.DispatchCompletion, name)
        watch(pyreloc.GroupCounters, 'capture')
        watch(pyreloc.DispatchGroup, 'report', 'reports')
        watch(pyreloc.GroupReportSnapshot, 'report', 'reports')
        watch(pyreloc.PlacementLayout, 'execute')
        try:
            yield work
        finally:
            work['crossings'] = sum(calls.values())

    if fast:
        after = fast.stats()
        # The native bridge constructs full views inside prepare(), bypassing
        # Python BufferView.__init__. Use its real delta, as in #264.
        def delta(key):
            return after['prepared_groups'][key] - before['prepared_groups'][key]

        work['full_views'] += delta('view_descriptors')
        if (work['native_groups'] != delta('group_constructions') or
                work['rebinds'] != delta('rebinds') or
                work['reports'] != after['report_materializations'] - before['report_materializations']):
            raise ValueError('probe disagrees with prepared native counters')
