"""R2 tensor, stream and lifetime adapter (issue #146).

``prepare_transfer`` validates a compiled layout recipe against a real source
tensor without allocating or launching: frontend metadata guards, exact symbol
binding, the standalone binder, the destination descriptor, storage identity
(allocation base, capacity and offset from the tensor's storage, never from
``data_ptr()``/``numel()``), CUDA device ownership through pointer attributes,
and the native span/plan-fit proof. ``execute_transfer`` allocates the fresh
dense destination on the caller's device, orders the runtime's private streams
after the caller's current CUDA stream, runs the blocking forward transfer, and
returns the destination once this request's work has completed.

Expected exclusions raise ``UnsupportedRecipe`` (T3 runs the original region
once). Failures after the launch decision are errors, never fallback signals.
Requests are single-use and recheck the source immediately before execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock

import pyreloc

from . import compat
from .artifact import UnsupportedRecipe
from .runtime import (
    ConcreteDescriptor,
    bind_plan,
    bind_symbols,
    destination_descriptor,
    source_reason,
    _validated_preparation,
    _prepared_destination,
)


CAPABILITY_IDENTITY = f"blocking-v1/{'cuda' if pyreloc.cuda_enabled else 'host'}"

_DIRECTIONS = {"h2d": ("cpu", "cuda"), "d2h": ("cuda", "cpu")}


def _code(error):
    return str(error).split(":", 1)[0].strip() or "invalid_view"


def _storage_view(tensor, kind, device):
    """Describe `tensor`'s allocation and logical view for the native validator."""
    base, capacity, offset = compat.storage_span(tensor)
    return pyreloc.BufferView(
        base=base,
        capacity_bytes=capacity,
        offset_bytes=offset,
        extents=[int(d) for d in tensor.shape],
        strides=[int(s) for s in tensor.stride()],
        element_size=tensor.element_size(),
        kind=kind,
        device=device,
    )


@dataclass
class PreparedTransfer:
    """A validated invocation retained until completion; contains no original callable."""

    compiled: object
    source: object
    bindings: dict
    bound: object
    destination: ConcreteDescriptor
    direction: str
    device: object
    source_view: object
    source_span_bytes: int
    non_blocking: bool = False
    request: object = None
    consumed: bool = False
    staging: tuple = field(default=(), init=False)
    _snapshot: tuple = field(init=False, repr=False)
    _execution_lock: object = field(default_factory=Lock, init=False, repr=False, compare=False)

    def __post_init__(self):
        self._snapshot = compat.storage_snapshot(self.source)

    def recheck(self):
        if compat.storage_snapshot(self.source) != self._snapshot:
            raise RuntimeError(
                "stale transfer request: source storage or metadata changed after preflight"
            )


def prepare_transfer(compiled, source, device, *, non_blocking=False):
    import torch

    if non_blocking:
        raise UnsupportedRecipe("nonblocking_unavailable", "blocking transfers only")
    device = torch.device(device)
    shared = _validated_preparation(compiled, source)
    if shared is None:
        reason = source_reason(source)
        if reason is not None:
            raise UnsupportedRecipe(reason, f"source tensor rejected: {reason}")
    direction = compiled.recipe.direction
    expected = _DIRECTIONS.get(direction)
    if expected is None or (source.device.type, device.type) != expected:
        raise UnsupportedRecipe(
            "direction_mismatch",
            f"{direction} recipe cannot move {source.device} -> {device}",
        )
    bindings = shared[0] if shared is not None else bind_symbols(compiled, source)
    if direction == "h2d":
        if not pyreloc.cuda_enabled or not torch.cuda.is_available():
            raise UnsupportedRecipe("cuda_unavailable", "no CUDA-capable runtime")
        index = device.index if device.index is not None else torch.cuda.current_device()
        target = torch.device("cuda", index)
        view = _storage_view(source, "host", -1)
    else:
        if not pyreloc.cuda_enabled:
            raise UnsupportedRecipe("cuda_unavailable", "pyreloc built without CUDA")
        target = torch.device("cpu")
        index = source.device.index
        base, _, _ = compat.storage_span(source)
        try:
            owner = pyreloc.cuda_pointer_device(base)
        except pyreloc.TransferError as error:
            raise UnsupportedRecipe("device_mismatch", str(error)) from error
        if owner != index:
            raise UnsupportedRecipe(
                "device_mismatch",
                f"source storage belongs to cuda:{owner}, tensor declares cuda:{index}",
            )
        view = _storage_view(source, "cuda", index)
    if compiled.recipe.windowed:
        bound, view = bind_plan(compiled, bindings, window_source=view)
    else:
        bound = bind_plan(compiled, bindings)
    destination = _prepared_destination(compiled, bindings, target, shared)
    try:
        span = pyreloc.validate_transfer_source(bound, view, direction)
    except pyreloc.TransferError as error:
        raise UnsupportedRecipe(_code(error), str(error)) from error
    return PreparedTransfer(
        compiled, source, bindings, bound, destination, direction, target,
        view, span, non_blocking,
    )


def execute_transfer(request, *, n_buffers=4, n_streams=2, gather_threads=1,
                     gather_pool=None, resources=None, pinning="auto",
                     min_pinned_bytes=None):
    """Allocate a fresh output and complete; optionally reuse explicit resources.

    Omission/None uses a fresh native context for this call. In both cases the
    source and output are strongly owned through cleanup or quarantine.
    """
    from .resources import TransferResources, _transfer_configuration

    _transfer_configuration(resources, {"pinning": pinning, "min_pinned_bytes": min_pinned_bytes})

    if resources is not None and not isinstance(resources, TransferResources):
        raise TypeError("resources must be TransferResources or None")
    native_resources = None if resources is None else resources.native
    import torch

    # Guard preflight/output allocation too: those operations can release the
    # GIL before a native request exists. Distinct requests remain concurrent.
    if not request._execution_lock.acquire(blocking=False):
        raise RuntimeError("transfer request was already executed or is executing")
    try:
        if request.consumed:
            raise RuntimeError("transfer request was already executed")
        request.recheck()
        destination = request.destination
        out = torch.empty_strided(
            destination.shape, destination.strides,
            dtype=getattr(torch, destination.dtype), device=destination.device,
        )
        if request.direction == "h2d":
            dst_view = _storage_view(out, "cuda", out.device.index)
            cuda_device = out.device
        else:
            dst_view = _storage_view(out, "host", -1)
            cuda_device = request.source.device
        try:
            native = pyreloc.make_transfer(request.bound, request.source_view, dst_view, request.direction)
        except pyreloc.TransferError as error:
            raise RuntimeError(f"transfer request rejected at execution: {error}") from error
        request.request = native
        # Consumed only once work can be launched: an allocation or validation
        # failure above leaves the request reusable, the native request itself
        # is single-use, and the source/destination owners stay referenced
        # through the blocking call.
        request.consumed = True
        try:
            pyreloc.execute_transfer(
                native,
                caller_stream=compat.cuda_stream_handle(cuda_device),
                n_buffers=n_buffers,
                n_streams=n_streams,
                gather_threads=gather_threads,
                gather_pool=gather_pool,
                resources=native_resources,
                owners=(request.source, out),
                pinning=pinning, min_pinned_bytes=min_pinned_bytes,
            )
        except pyreloc.TransferError as error:
            raise RuntimeError(f"{request.direction} transfer failed: {error}") from error
        finally:
            request.staging = tuple(getattr(native, "staging", ()))
        return out
    finally:
        request._execution_lock.release()


def execute_copies(entry, dst, sources):
    """Check the entire group before touching the original destination."""
    import torch
    from .runtime import _fallback, suspend_interception

    if entry.closed:
        raise RuntimeError("execution entry is closed")
    artifact = entry.compiled
    slots = artifact.recipe.slots
    if artifact.copies is None or len(sources) + 1 != len(slots):
        raise RuntimeError("copy signature mismatch")
    with suspend_interception():
        for i, (tensor, slot) in enumerate(zip((dst, *sources), slots, strict=True)):
            reason = source_reason(tensor)
            if (reason or tensor.device.type != ("cpu" if i else "cuda") or
                    compat.dtype_name(tensor.dtype) != slot.source.dtype or
                    tuple(tensor.shape) != tuple(d.value for d in slot.source.shape) or
                    tensor.is_neg() or tensor.is_conj()):
                _fallback(entry, dst, (), reason or "copy_descriptor", parameters=sources)
                return
        entry.runtime._require_open()
        views = [_storage_view(t, "host", -1) for t in sources]
        output = _storage_view(dst, "cuda", dst.device.index)
        entry.diagnostics.increment("runtime_executions")
        artifact.copies.execute(views, output, compat.cuda_stream_handle(dst.device),
                                (*sources, dst))
        # Raw DMA bypasses Torch. Match one version bump per original
        # copy_ on ordinary tensors. The fallback performs its own bumps.
        for _ in sources:
            torch.autograd.graph.increment_version(dst)
        entry.diagnostics.record_execution("native", fx_region=entry.fx_region)


def execute_split(entry, source, axis, sizes, device, drop_axis=False):
    """Bind one live allocation and complete the selected copies as one group."""
    import torch
    from .group import prepare_transfer_group, execute_transfer_group
    from .runtime import _fallback, suspend_interception

    if entry.closed:
        raise RuntimeError("execution entry is closed")
    artifact = entry.compiled
    recipe = artifact.recipe
    spec = recipe.source
    if (device.type != "cuda" or axis != recipe.axis or drop_axis != recipe.drop_axis or
            list(sizes) != [recipe.sizes[i] for i in recipe.pieces]):
        raise RuntimeError("split signature mismatch")
    with suspend_interception():
        reason = source_reason(source)
        if (reason or source.device.type != "cpu" or compat.dtype_name(source.dtype) != spec.dtype
                or tuple(source.shape) != tuple(d.value for d in spec.shape)
                or tuple(source.stride()) != tuple(d.value for d in spec.strides)
                or source.is_neg() or source.is_conj()):
            return _fallback(entry, source, (), reason or "split_source")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        runtime = entry.runtime
        runtime._require_open()
        views = artifact.window._program.bind_sources(_storage_view(source, "host", -1))
        requests = []
        for dst, (plan, view) in zip(recipe.destinations, views, strict=True):
            descriptor = ConcreteDescriptor(tuple(d.value for d in dst.shape),
                                            tuple(s.value for s in dst.strides), dst.dtype, device)
            span = pyreloc.validate_transfer_source(plan, view, "h2d")
            requests.append(PreparedTransfer(artifact, source, {}, plan, descriptor,
                                             "h2d", device, view, span))
        group = prepare_transfer_group(requests)
        options = {k: v for k, v in runtime._transfer_options.items()
                   if k in ("gather_threads", "gather_pool", "pinning", "min_pinned_bytes")}
        entry.diagnostics.increment("runtime_executions")
        result = execute_transfer_group(group, resources=runtime._prepared_resources(), **options)
        report = result.report
        entry.diagnostics.increment("split_transfers", report["logical_transfers"])
        entry.diagnostics.increment("split_payload_bytes", report["output_bytes"])
        entry.diagnostics.increment("split_copy_calls", report["payload_copy_calls"])
        entry.diagnostics.record_staging(report["staging"])
        entry.diagnostics.record_execution("native", fx_region=entry.fx_region)
        return list(result.tensors)


def prepare_compact(artifact, device, scratch_bytes):
    """Bind once per handle. An unindexed device follows Torch at invocation."""
    from .fast import _load_native_views

    bridge = getattr(_load_native_views(), "CompactPlacement", None)
    if bridge is None or device.index is None:
        return None
    # The option accepts arbitrary Python integers. Only the required bytes
    # need to cross the size_t boundary for a larger budget.
    budget = min(scratch_bytes, artifact.compact_stack.pitch)
    return bridge(artifact.compact_stack, device.index, budget), artifact.compact_shape, device


def execute_placement(entry, sources, out_shape, device):
    """Validate every slot before submitting the first blocking H2D."""
    import torch
    from .runtime import suspend_interception

    if entry.closed:
        raise RuntimeError("execution entry is closed")
    if entry.compact_layout is not None:
        shape, expected_device, launch = entry.compact_layout
        if tuple(out_shape) != shape or device != expected_device:
            raise RuntimeError("placement signature mismatch")
        with suspend_interception(), torch.cuda.device(device):
            # Allocate both tensors on the launch stream before the first H2D.
            # Its allocator orders reuse of the backing after the layout read.
            result = torch.empty(shape, dtype=torch.float32, device=device)
            backing = _place(entry, sources, entry.compiled.compact_shape, device)
            launch(backing, result)
            return result
    return _place(entry, sources, out_shape, device)


def _place(entry, sources, out_shape, device):
    import torch
    from .recipe import RepeatedReadRecipe, UnbindRecipe
    from .runtime import _fallback, suspend_interception

    artifact = entry.compiled
    if entry.compact_placement is not None:
        placement, shape, expected_device = entry.compact_placement
        if tuple(out_shape) != shape or device != expected_device:
            raise RuntimeError("placement signature mismatch")
        entry.runtime._require_open()
        with suspend_interception():
            out = torch.empty(shape, dtype=torch.float32, device=device)
            entry.diagnostics.increment("runtime_executions")
            placement.execute(sources, out)
            entry.diagnostics.increment("compact_stack_payload_bytes", out.nbytes)
            entry.diagnostics.increment("compact_stack_copy_calls", len(sources))
            entry.diagnostics.record_execution("native", fx_region=entry.fx_region)
            return out

    recipe = artifact.recipe
    packed = isinstance(recipe, (RepeatedReadRecipe, UnbindRecipe))
    kind = recipe.kind if isinstance(recipe, RepeatedReadRecipe) else "unbind"
    spec = recipe.source if packed else recipe.destination
    inputs = (spec,) if packed else tuple(slot.source for slot in recipe.slots)
    compact = not packed and artifact.compact_stack is not None
    direct = artifact.layout if packed else artifact.compact_stack or artifact.direct_stack or artifact.concat
    shape = artifact.compact_shape if compact else tuple(d.value for d in spec.shape)
    if (len(sources) != len(inputs) or tuple(out_shape) != shape or
            device.type != "cuda"):
        raise RuntimeError("placement signature mismatch")
    strides = (1,) if compact else tuple(s.value for s in spec.strides)
    promised = ConcreteDescriptor(shape, strides, spec.dtype, device)
    with suspend_interception():
        for source, desc in zip(sources, inputs):
            reason = source_reason(source)
            if (reason or source.device.type != "cpu" or compat.dtype_name(source.dtype) != spec.dtype
                    or tuple(source.shape) != tuple(d.value for d in desc.shape)
                    or source.is_neg() or source.is_conj()):
                mismatch = (kind + "_source" if packed else
                            "concat_source" if artifact.concat is not None else "stack_source")
                return _fallback(entry, sources[0], (), reason or mismatch, promised, sources[1:])

        runtime = entry.runtime
        runtime._require_open()
        out = torch.empty(shape, dtype=sources[0].dtype, device=device)
        if direct is not None:
            # The binder proves full coverage by copies or by a leading
            # zero fill. Once submitted, errors propagate without replay.
            views = [_storage_view(src, "host", -1) for src in sources]
            destination = _storage_view(out, "cuda", out.device.index)
            entry.diagnostics.increment("runtime_executions")
            direct.execute(views, destination, compat.cuda_stream_handle(out.device), (*sources, out))
            if packed:
                entry.diagnostics.increment(kind + "_transfers")
                entry.diagnostics.increment(kind + "_payload_bytes", out.nbytes)
            elif compact:
                entry.diagnostics.increment("compact_stack_payload_bytes", out.nbytes)
                entry.diagnostics.increment("compact_stack_copy_calls", len(sources))
            elif artifact.direct_stack is not None:
                entry.diagnostics.record_direct_stack(sum(src.nbytes for src in sources), direct.stack_plan)
            entry.diagnostics.record_execution("native", fx_region=entry.fx_region)
            return out

        owner = runtime._prepared_resources()
        requests = []
        for source, bound, offset in zip(sources, artifact.layouts, artifact.offsets, strict=True):
            view = pyreloc.BufferView(
                base=out.data_ptr(), capacity_bytes=out.nbytes, offset_bytes=offset,
                extents=shape[1:], strides=out.stride()[1:], element_size=out.element_size(),
                kind="cuda", device=out.device.index,
            )
            requests.append(pyreloc.make_transfer(
                bound, _storage_view(source, "host", -1), view, "h2d"))

        # Never replay Torch after a native launch, including on late failure.
        stream = compat.cuda_stream_handle(out.device)
        entry.diagnostics.increment("runtime_executions")
        for source, request in zip(sources, requests):
            pyreloc.execute_transfer(
                request, caller_stream=stream, owners=(source, out),
                resources=owner.native if owner is not None else None,
                **runtime._transfer_options,
            )
            entry.diagnostics.record_staging(request.staging)
        entry.diagnostics.record_execution("native", fx_region=entry.fx_region)
        return out


__all__ = ("CAPABILITY_IDENTITY", "PreparedTransfer", "execute_transfer", "prepare_transfer")
