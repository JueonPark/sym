"""Relocation custom ops with exact, metadata-only fake kernels.

``reloc_torch::transfer`` (T3) is the layout-only op: output dtype equals the
source dtype. ``reloc_torch::typed_transfer`` (C4, issue #144) carries a
typed program: its output dtype is an explicit ``ScalarType`` argument and
its runtime parameters (scales, zero points) travel as an explicit
``Tensor[]`` operand so the fake kernel never consults process-local
runtime objects and the graph keeps every parameter dependency visible.
Both are registered once at module initialization through
``torch.library.custom_op``; outputs never alias inputs and have storage
offset zero.
"""

import torch
from torch import library

from . import compat
from .cache import lookup_handle
from .runtime import ConcreteDescriptor, execute_or_fallback


QUALIFIED_NAME = "reloc_torch::transfer"
SCHEMA = (
    "(Tensor src, str handle, SymInt[] symbols, SymInt[] out_shape, "
    "SymInt[] out_strides, Device device) -> Tensor"
)
TYPED_QUALIFIED_NAME = "reloc_torch::typed_transfer"
TYPED_SCHEMA = (
    "(Tensor src, Tensor[] parameters, str handle, SymInt[] symbols, "
    "SymInt[] out_shape, SymInt[] out_strides, Device device, ScalarType dtype) -> Tensor"
)


_AUTOGRAD_MESSAGE = (
    "reloc_torch custom ops do not implement autograd; T3 entry points fall "
    "back to the original region before reaching the op for gradient-requiring inputs"
)


def _reject_autograd(ctx, inputs, output):
    # Runs only when autograd is recording (grad mode on, an input requires
    # grad), after the kernel already ran below autograd with grad disabled;
    # the kernel cannot tell that redispatch from a user's no_grad scope, in
    # which requires_grad parameters are legitimately eligible. The produced
    # result is discarded and the call fails here instead of in a deferred
    # backward. T3's entry points never reach the op with autograd live: the
    # graph callable runs the original graph and the eager mode redispatches.
    raise RuntimeError(_AUTOGRAD_MESSAGE)


def _no_backward(ctx, grad):
    raise RuntimeError(_AUTOGRAD_MESSAGE)


def _execute(src, handle, symbols, out_shape, out_strides, device):
    entry = lookup_handle(handle)
    device = torch.device(device)
    declared = ConcreteDescriptor(
        tuple(int(dim) for dim in out_shape),
        tuple(int(dim) for dim in out_strides),
        compat.dtype_name(src.dtype),
        device,
    )
    return execute_or_fallback(entry, src, list(symbols), device, declared=declared)


def _execute_typed(src, parameters, handle, symbols, out_shape, out_strides, device, dtype):
    entry = lookup_handle(handle)
    device = torch.device(device)
    declared = ConcreteDescriptor(
        tuple(int(dim) for dim in out_shape),
        tuple(int(dim) for dim in out_strides),
        compat.dtype_name(dtype),
        device,
    )
    return execute_or_fallback(
        entry, src, list(symbols), device, declared=declared, parameters=list(parameters)
    )


def _define():
    # Registration is process-global and happens once: a reload or duplicate
    # import reuses the live definition, because re-registering would replace
    # the dispatcher entry and invalidate OpOverload objects already captured
    # in FX graphs.
    existing = compat.existing_custom_op(QUALIFIED_NAME)
    if existing is not None:
        return existing

    @library.custom_op(QUALIFIED_NAME, mutates_args=(), schema=SCHEMA)
    def transfer(src, handle, symbols, out_shape, out_strides, device):
        return _execute(src, handle, symbols, out_shape, out_strides, device)

    @transfer.register_fake
    def transfer_fake(src, handle, symbols, out_shape, out_strides, device):
        return torch.empty_strided(out_shape, out_strides, dtype=src.dtype, device=device)

    transfer.register_autograd(_no_backward, setup_context=_reject_autograd)
    return transfer


def _define_typed():
    existing = compat.existing_custom_op(TYPED_QUALIFIED_NAME)
    if existing is not None:
        return existing

    @library.custom_op(TYPED_QUALIFIED_NAME, mutates_args=(), schema=TYPED_SCHEMA)
    def typed_transfer(src, parameters, handle, symbols, out_shape, out_strides, device, dtype):
        return _execute_typed(src, parameters, handle, symbols, out_shape, out_strides, device, dtype)

    @typed_transfer.register_fake
    def typed_transfer_fake(src, parameters, handle, symbols, out_shape, out_strides, device, dtype):
        # The declared dtype is the recipe's destination dtype (C3 logical
        # descriptor); the real kernel verifies the produced tensor against it.
        return torch.empty_strided(out_shape, out_strides, dtype=dtype, device=device)

    typed_transfer.register_autograd(_no_backward, setup_context=_reject_autograd)
    return typed_transfer


transfer = _define()
typed_transfer = _define_typed()


def _define_index_select():
    name = 'reloc_torch::index_select_transfer'
    existing = compat.existing_custom_op(name)
    if existing is not None:
        return existing

    @library.custom_op(name, mutates_args=(), schema=(
        '(Tensor src, Tensor index, str handle, SymInt[] symbols, '
        'SymInt[] out_shape, SymInt[] out_strides, Device device, ScalarType dtype) -> Tensor'
    ))
    def index_select_transfer(src, index, handle, symbols, out_shape, out_strides, device, dtype):
        return _execute_typed(src, [index], handle, symbols, out_shape, out_strides, device, dtype)

    @index_select_transfer.register_fake
    def index_select_fake(src, index, handle, symbols, out_shape, out_strides, device, dtype):
        return torch.empty_strided(out_shape, out_strides, dtype=dtype, device=device)

    index_select_transfer.register_autograd(_no_backward, setup_context=_reject_autograd)
    return index_select_transfer


def _define_async_h2d():
    name = 'reloc_torch::async_h2d'
    existing = compat.existing_custom_op(name)
    if existing is not None:
        return existing

    @library.custom_op(name, mutates_args=(), schema='(Tensor src, str handle, Device device) -> Tensor')
    def upload(src, handle, device):
        from .async_h2d import execute
        return execute(lookup_handle(handle), src, device)

    @upload.register_fake
    def upload_fake(src, handle, device):
        return torch.empty(src.shape, dtype=src.dtype, device=device)

    upload.register_autograd(_no_backward, setup_context=_reject_autograd)
    return upload


def _define_d2h():
    name = 'reloc_torch::d2h_bytes'
    existing = compat.existing_custom_op(name)
    if existing is not None:
        return existing

    @library.custom_op(name, mutates_args=(), schema='(Tensor src, str handle) -> Tensor')
    def download(src, handle):
        from .d2h import execute
        return execute(lookup_handle(handle), src)

    @download.register_fake
    def download_fake(src, handle):
        return torch.empty(src.shape, dtype=torch.uint8, device='cpu')

    download.register_autograd(_no_backward, setup_context=_reject_autograd)
    return download


def _define_masked_fill():
    name = 'reloc_torch::masked_fill_transfer'
    existing = compat.existing_custom_op(name)
    if existing is not None:
        return existing

    @library.custom_op(name, mutates_args=(), schema=(
        '(Tensor src, Tensor mask, str handle, Device device) -> Tensor'
    ))
    def masked_fill(src, mask, handle, device):
        from .masked_fill import execute_masked_fill
        return execute_masked_fill(lookup_handle(handle), src, mask, torch.device(device))

    @masked_fill.register_fake
    def masked_fill_fake(src, mask, handle, device):
        return torch.empty(src.shape, dtype=src.dtype, device=device)

    masked_fill.register_autograd(_no_backward, setup_context=_reject_autograd)
    return masked_fill


def _define_split():
    name = 'reloc_torch::split_transfer'
    existing = compat.existing_custom_op(name)
    if existing is not None:
        return existing

    @library.custom_op(name, mutates_args=(), schema=(
        '(Tensor src, str handle, int axis, int[] sizes, Device device, bool drop_axis=False) -> Tensor[]'
    ))
    def split(src, handle, axis, sizes, device, drop_axis=False):
        from .transport import execute_split
        return execute_split(lookup_handle(handle), src, axis, sizes, torch.device(device), drop_axis)

    @split.register_fake
    def split_fake(src, handle, axis, sizes, device, drop_axis=False):
        shape = list(src.shape)
        outputs = []
        for size in sizes:
            shape[axis] = size
            result = shape[:axis] + shape[axis + 1:] if drop_axis else shape
            outputs.append(torch.empty(result, dtype=src.dtype, device=device))
        return outputs

    split.register_autograd(_no_backward, setup_context=_reject_autograd)
    return split


def _define_placement(name):
    existing = compat.existing_custom_op(name)
    if existing is not None:
        return existing

    @library.custom_op(name, mutates_args=(), schema=(
        '(Tensor[] sources, str handle, SymInt[] out_shape, Device device) -> Tensor'
    ))
    def placement(sources, handle, out_shape, device):
        from .transport import execute_placement
        return execute_placement(lookup_handle(handle), sources, out_shape, torch.device(device))

    @placement.register_fake
    def placement_fake(sources, handle, out_shape, device):
        return torch.empty(out_shape, dtype=sources[0].dtype, device=device)

    placement.register_autograd(_no_backward, setup_context=_reject_autograd)
    return placement


# Declare the mutation explicitly and let the implementation own version
# increments. custom_op would add one extra bump to replayed Torch copies.
if not hasattr(torch.ops.reloc_torch, 'copy_regions_'):
    library.define('reloc_torch::copy_regions_', '(Tensor(a!) dst, Tensor[] sources, str handle) -> ()')

    @library.impl('reloc_torch::copy_regions_', 'default')
    def _copy_regions(dst, sources, handle):
        from .transport import execute_copies
        execute_copies(lookup_handle(handle), dst, sources)

    @library.register_fake('reloc_torch::copy_regions_')
    def _copy_fake(dst, sources, handle):
        return None


copy_regions = torch.ops.reloc_torch.copy_regions_
COPY_OP = torch.ops.reloc_torch.copy_regions_.default
async_h2d = _define_async_h2d()
ASYNC_H2D_OP = torch.ops.reloc_torch.async_h2d.default
d2h_bytes = _define_d2h()
D2H_OP = torch.ops.reloc_torch.d2h_bytes.default
masked_fill_transfer = _define_masked_fill()
MASKED_FILL_OP = torch.ops.reloc_torch.masked_fill_transfer.default
split_transfer = _define_split()
SPLIT_OP = torch.ops.reloc_torch.split_transfer.default
broadcast_backing = _define_placement('reloc_torch::broadcast_backing')
BROADCAST_OP = torch.ops.reloc_torch.broadcast_backing.default
unbind_backing = _define_placement('reloc_torch::unbind_backing')
UNBIND_OP = torch.ops.reloc_torch.unbind_backing.default
stack_transfer = _define_placement('reloc_torch::stack_transfer')
compact_stack = _define_placement('reloc_torch::compact_stack')
COMPACT_STACK_OP = torch.ops.reloc_torch.compact_stack.default
concat_transfer = _define_placement('reloc_torch::concat_transfer')
CONCAT_OP = torch.ops.reloc_torch.concat_transfer.default
STACK_OP = torch.ops.reloc_torch.stack_transfer.default
index_select_transfer = _define_index_select()
INDEX_SELECT_OP = torch.ops.reloc_torch.index_select_transfer.default
OP = torch.ops.reloc_torch.transfer.default
TYPED_OP = torch.ops.reloc_torch.typed_transfer.default


__all__ = ("OP", "QUALIFIED_NAME", "SCHEMA", "TYPED_OP", "TYPED_QUALIFIED_NAME", "TYPED_SCHEMA",
           "transfer", "typed_transfer", "INDEX_SELECT_OP", "index_select_transfer",
           "COMPACT_STACK_OP", "compact_stack",
           "BROADCAST_OP", "broadcast_backing", "MASKED_FILL_OP", "masked_fill_transfer",
           "UNBIND_OP", "unbind_backing", "SPLIT_OP", "split_transfer", "STACK_OP", "stack_transfer", "CONCAT_OP", "concat_transfer", "COPY_OP", "copy_regions")
