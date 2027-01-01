"""Bounded, append-only offload of a single packed KV prefix."""
from contextlib import contextmanager
from threading import RLock, get_ident

import torch

from .compat import storage_span
from .memory import MemoryBudgetError


class LayerwiseKV:
    """One ordered request. Construct through KVCacheSwap.layerwise()."""

    def __init__(self, swap, prefix, group_layers, max_new_tokens, max_pinned_bytes, prefetch):
        self._owner = owner = swap.owner
        self._device = owner.device
        self._lock = RLock()
        self._closed = self._failed = False
        self._active = None
        if (type(prefix) is not torch.Tensor or prefix.device.type != "cpu" or
                prefix.layout != torch.strided or prefix.is_nested or prefix.requires_grad or
                prefix.is_neg() or prefix.is_conj() or prefix.dtype != swap.dtype or
                prefix.ndim != 4 or min(prefix.shape) <= 0 or prefix.shape[0] % 2 or
                prefix.shape[2:] != (swap.heads, swap.head_dim) or not prefix.is_contiguous() or
                not prefix.is_pinned() or prefix.storage_offset() * prefix.element_size() +
                prefix.nbytes > prefix.untyped_storage().nbytes()):
            raise ValueError("expected a packed pinned [2*layers, sequence, heads, dim] KV prefix")
        layers = prefix.size(0) // 2
        if type(group_layers) is not int or group_layers <= 0 or layers % group_layers:
            raise ValueError("group_layers must be a positive divisor of the layer count")
        if type(prefetch) is not bool:
            raise ValueError("prefetch must be a bool")
        for limit in (max_new_tokens, max_pinned_bytes):
            if type(limit) is not int or limit <= 0:
                raise ValueError("expected positive token and pinned memory limits")

        self._width = group_layers
        self._groups = layers // group_layers
        self._capacity = max_new_tokens
        self._used = 0
        self._prefix_length = prefix.size(1)
        slots = min(2, self._groups)
        tail_bytes = prefix.nbytes // prefix.size(1) * max_new_tokens
        device_bytes = (prefix.nbytes + tail_bytes) // self._groups * slots
        pinned_bytes = prefix.untyped_storage().nbytes() + tail_bytes
        if device_bytes > owner.contexts * owner.max_scratch_bytes or pinned_bytes > max_pinned_bytes:
            raise MemoryBudgetError("layerwise KV exceeds device scratch or pinned memory limit")
        self._counts = dict(device_bytes=device_bytes, pinned_bytes=pinned_bytes, slots=slots,
                            h2d_copies=0, d2h_copies=0, h2d_bytes=0, d2h_bytes=0, steps=0)

        # Bind all contiguous spans and allocate the complete window before DMA.
        self._prefixes = prefix.chunk(self._groups)
        self._span = storage_span(self._prefixes[0])
        self._shape = (swap.heads, swap.head_dim)
        self._dtype = swap.dtype
        tail_shape = (max_new_tokens, group_layers * 2, *self._shape)
        self._journal = torch.empty((self._groups, *tail_shape), pin_memory=True, dtype=swap.dtype)
        self._blocks = [torch.empty_like(self._prefixes[0], device=self._device) for _ in range(slots)]
        self._tails = [torch.empty(tail_shape, device=self._device, dtype=swap.dtype) for _ in range(slots)]
        self._ready = [torch.cuda.Event() for _ in range(slots)]
        self._side = torch.cuda.Stream(device=self._device) if prefetch else None
        self._io = self._main = torch.cuda.current_stream(self._device)

    @property
    def length(self):
        return self._prefix_length + self._used

    def _load(self, group):
        slot = group % len(self._blocks)
        with torch.cuda.stream(self._io):
            self._blocks[slot].copy_(self._prefixes[group], non_blocking=True)
            self._counts["h2d_copies"] += 1
            self._counts["h2d_bytes"] += self._blocks[slot].nbytes
            if self._used:
                previous = self._journal[group, :self._used]
                self._tails[slot][:self._used].copy_(previous, non_blocking=True)
                self._counts["h2d_copies"] += 1
                self._counts["h2d_bytes"] += previous.nbytes
            if self._side is not None:
                self._ready[slot].record(self._io)

    @contextmanager
    def step(self, tokens):
        """Append a common number of tokens to each layer on one caller stream."""
        self._owner._check_process()
        with self._lock:
            if self._closed or self._failed or self._active is not None:
                raise RuntimeError("closed, failed or already active KV request")
            self._owner._check_open()
            if type(tokens) is not int or tokens <= 0:
                raise ValueError("tokens must be positive")
            if self._used + tokens > self._capacity:
                raise MemoryBudgetError("KV append capacity exceeded")
            if storage_span(self._prefixes[0]) != self._span:
                raise ValueError("KV prefix storage changed after preparation")
            self._main = torch.cuda.current_stream(self._device)
            self._active = get_ident()
            self._next = 0
            self._tokens = tokens
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("closed KV request")
                io = self._side or self._main
                # Include allocation-stream work and previous serial steps.
                if io != self._io:
                    io.wait_stream(self._io)
                self._io = io
                self._load(0)
            # Never hold the request lock across arbitrary model computation.
            yield self
            with self._lock:
                if self._next != self._groups * self._width or self._closed or self._failed:
                    raise RuntimeError("incomplete KV step")
                self._used += tokens
                self._counts["steps"] += 1
        except BaseException:
            with self._lock:
                self._failed = True
                self.drain()
            raise
        finally:
            with self._lock:
                self._active = None

    def update(self, layer, key, value):
        """Return fresh [H, S, D] tensors, safe to hold after slot reuse."""
        self._owner._check_process()
        with self._lock:
            if self._active != get_ident() or self._closed or self._failed:
                raise RuntimeError("expected an active KV step on this thread")
            try:
                return self._append(layer, key, value)
            except BaseException:
                self._failed = True
                raise

    def _append(self, layer, key, value):
        if type(layer) is not int or layer != self._next or layer >= self._groups * self._width:
            raise ValueError("expected the next KV layer in order")
        if torch.cuda.current_stream(self._device) != self._main:
            raise RuntimeError("KV step changed caller stream")
        for x in (key, value):
            if (type(x) is not torch.Tensor or x.device != self._device or x.dtype != self._dtype or
                    x.layout != torch.strided or x.is_nested or x.requires_grad or x.is_neg() or x.is_conj()
                    or x.shape != (self._shape[0], self._tokens, self._shape[1])):
                raise ValueError("expected matching inference KV updates on the caller device")
            # Attention projections can be noncontiguous views of packed QKV.
            _, capacity, offset = storage_span(x)
            last = sum((n - 1) * stride for n, stride in zip(x.shape, x.stride()))
            if offset + (last + 1) * x.element_size() > capacity:
                raise ValueError("KV update exceeds its storage")
        group, index = divmod(layer, self._width)
        slot = group % len(self._blocks)
        if index == 0:
            if self._side is not None:
                self._main.wait_event(self._ready[slot])
                if group + 1 < self._groups:
                    self._load(group + 1)
            elif group:
                self._load(group)

        end = self._used + self._tokens
        tail = self._tails[slot]
        prefix = self._blocks[slot]
        out = []
        for j, new in enumerate((key, value), 2 * index):
            tail[self._used:end, j].copy_(new.transpose(0, 1))
            out.append(torch.cat((prefix[j].transpose(0, 1), tail[:end, j].transpose(0, 1)), dim=1))
        if index + 1 == self._width:
            # Both cats have consumed this slot. The same I/O stream writes
            # the new rows back before reusing the slot or reading the journal.
            if self._side is not None:
                self._io.wait_stream(self._main)
            with torch.cuda.stream(self._io):
                changed = tail[self._used:end]
                self._journal[group, self._used:end].copy_(changed, non_blocking=True)
                self._counts["d2h_copies"] += 1
                self._counts["d2h_bytes"] += changed.nbytes
        self._next += 1
        return tuple(out)

    def drain(self):
        self._owner._check_process()
        with self._lock:
            if not self._closed:
                try:
                    self._io.synchronize()
                    if (self._failed or self._active is not None) and self._main != self._io:
                        self._main.synchronize()
                except BaseException:
                    self._failed = True
                    raise

    def close(self):
        self._owner._check_process()
        with self._lock:
            self.drain()
            self._closed = True
            self._blocks = self._tails = self._prefixes = self._journal = None

    def stats(self):
        return dict(self._counts, closed=self._closed, failed=self._failed)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if getattr(self, "_io", None) is not None:
            try:
                self.close()
            except Exception:
                pass
