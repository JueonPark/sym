"""Reusable checked bindings for owned, immutable wire snapshots."""
from .prepared_group import _PreparedSlots


class _WeightBinding(_PreparedSlots):
    def __init__(self, bridge, entries, device):
        import torch
        from .runtime import ConcreteDescriptor

        self.device = device
        self.sources = tuple(e.source for e in entries)
        self.dtype = getattr(torch, entries[0].info['output_dtype'])
        self.destinations = tuple(ConcreteDescriptor(e.info['shape'], tuple(e.source.stride()),
                                  e.info['output_dtype'], device) for e in entries)
        super().__init__(bridge, [
            (e.template, 'h2d', 'int8', d.dtype, d.shape, d.strides, -1,
             d.shape, d.strides, device.index)
            for e, d in zip(entries, self.destinations)
        ])

    def _launch(self, queue):
        import pyreloc
        import torch

        outputs = tuple(torch.empty_strided(d.shape, d.strides, dtype=self.dtype, device=self.device)
                        for d in self.destinations)
        slot = self._acquire(self.sources, outputs)
        try:
            completion = pyreloc.submit_dispatch_group(slot, caller_stream=queue._stream.cuda_stream,
                gather_threads=queue.gather_threads, pinning=queue.pinning,
                max_scratch_bytes=queue.max_scratch_bytes, resources=queue._resources.native_typed,
                owners=(self.sources, outputs))
        except BaseException as error:
            self._recycle(slot, failed=True)
            if isinstance(error, pyreloc.TransferError):
                raise RuntimeError(f'transfer group failed: {error}') from error
            raise
        return completion, outputs, slot


class PreparedWeightGroup:
    """Ordered revision snapshot returned by PreparedWireWeights.prepare_group.

    Submission uses the parent's queue. Close drops this handle's references
    without cancelling outstanding work. Closing the parent drains the queue.
    """

    def __init__(self, owner, entries, binding, size):
        self._owner = owner
        self._revisions = tuple(e.info['revision'] for e in entries)
        self._binding = binding
        self._entries = entries if binding is None else None
        self._size = size

    @property
    def revisions(self):
        return self._revisions

    @property
    def native(self):
        return self._binding is not None

    def _check(self):
        self._owner._open()
        if self._binding is None and self._entries is None:
            raise RuntimeError('prepared weight group is closed')

    def submit(self):
        """Return a new TransferCompletion for the captured revisions."""
        self._owner._check()
        with self._owner._lock:
            self._check()
            return self._owner._submit_group(self._binding, self._entries, self._size)

    def stats(self):
        """Native construction and rebind counts, empty on the one-shot path."""
        self._owner._check()
        with self._owner._lock:
            self._check()
            with self._owner._queue._lock:
                return self._binding._binder.stats() if self.native else {}

    def close(self):
        self._owner._check()
        with self._owner._lock:
            self._binding = self._entries = None
            self._owner._handles.discard(self)

    def __enter__(self):
        self._owner._check()
        with self._owner._lock:
            self._check()
            return self

    def __exit__(self, *exc):
        self.close()
