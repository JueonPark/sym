"""Conservative, read-only FX region discovery.

Candidates are provisional recipes: compiler folding is a separate acceptance
gate, and neither discovery nor normalization enables runtime execution.

C4 (issue #144) admits the value transforms C1 defines and Torch 2.14.0's
audited operators implement bit for bit: casts between f32 and f16 carried by
``aten._to_copy`` (``ieee_rne`` narrowing, ``exact`` widening) and
``quantized_decomposed.dequantize_per_tensor`` / ``dequantize_per_channel``
(C1 ``affine``). Scale and zero-point operands stay what the graph supplies:
Python scalars become exact inline bits, tensor inputs become runtime
parameters bound by name at execution. ``quantized_decomposed.quantize_*``
is excluded with ``quantize_semantics_unproved`` (double-rounded reciprocal,
platform NaN conversion); a float -> int ``.to()`` is not a quantization and
stays ``typed_transform_unavailable``.
"""
from dataclasses import dataclass
import math
import struct

from . import compat
from .storage import ELEMENT_BYTES, STORAGE_ONLY
from .recipe import (AsyncH2DRecipe, BindingParam, Cast, D2HByteRecipe, Dequantize, Fill, INDEXED_BY_KIND, InlineParam, IndexSelect, Pad, Recipe, Reshape,
                     BroadcastRecipe, InterleaveRecipe, MaskedFillRecipe, RepeatRecipe, RepeatedReadRecipe,
                     ConcatRecipe, CopyRecipe, PlacementRecipe, SplitRecipe, UnbindRecipe, StackRecipe,
                     TensorSpec, Transpose, Window)
from .symbolic import (Const, SymbolSource, UnsupportedSymbolicExpr, dense_strides,
                       add, expression, infer_reshape, mul, operation_shape, product)


@dataclass(frozen=True)
class Exclusion:
    node: str
    reason: str


@dataclass(frozen=True)
class Candidate:
    source: str
    tail: str
    members: tuple[str, ...]
    recipe: Recipe | AsyncH2DRecipe | D2HByteRecipe | MaskedFillRecipe | RepeatedReadRecipe | PlacementRecipe | SplitRecipe | UnbindRecipe
    symbol_sources: tuple[SymbolSource, ...]
    # External scalar placeholders required by the exact original callable.
    # Each (FX node name, Expr) is evaluable from symbol_sources.
    symbolic_bindings: tuple
    original: object
    # Extents that must bind to at least two for the original region and the
    # recipe to agree on output metadata (Dynamo's 0/1 specialization makes a
    # transposed contiguous() unconditional or a squeeze rank-preserving only
    # inside this family).
    extent_guards: tuple = ()
    # Destination device of the region's result, read from the normalized
    # fake metadata so a rewrite never depends on metadata being present on
    # the caller's original graph nodes.
    device: object = None
    # Graph operands in declaration order. Size witnesses are scalar FX
    # nodes, followed by the typed recipe's tensor parameters. The saved
    # original also gets the witnesses through its symbolic bindings.
    parameters: tuple = ()
    # Placement candidates use parameters for the remaining ordered CPU roots.
    # The recipe's separate CPU index vector or matrix.
    index: str | None = None
    # The original upload sites determine the producer and completion contract.
    row_upload: str | None = None
    # Preserve the checked transfer regions in stack operand order. A physical
    # plan may keep the join in FX without rediscovering its producers.
    stack_parts: tuple["Candidate", ...] = ()


@dataclass(frozen=True)
class ImportReport:
    candidates: tuple[Candidate, ...]
    exclusions: tuple[Exclusion, ...]


# C1 §3.1 / §3.2: the only casts with a numerical contract.
_CASTS = {('float32', 'float16'): Cast('float16', 'ieee_rne'), ('float16', 'float32'): Cast('float32', 'exact'),
          ('float32', 'bfloat16'): Cast('bfloat16', 'ieee_rne'), ('bfloat16', 'float32'): Cast('float32', 'exact')}


def normalize_graph(gm, example_inputs=None):
    """Copy and normalize known nodes; never replay arbitrary Python or transfers.

    Metadata stays on the copy. Unknown targets survive verbatim with a reason
    attached and are never evaluated, even if they already have tensor metadata.
    """
    import torch
    from torch.fx import Graph, GraphModule, map_arg
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    compat.check_version()
    inputs = iter(example_inputs or ())
    graph, mapping, values = Graph(), {}, {}
    fake_mode = None
    for node in gm.graph.nodes:
        value = compat.graph_value(node)
        if compat.is_fake_tensor(value):
            fake_mode = value.fake_mode
            break
    if fake_mode is None:
        fake_mode = FakeTensorMode(allow_fallback_kernels=False, shape_env=ShapeEnv())
    for old in gm.graph.nodes:
        node = graph.node_copy(old, lambda n: mapping[n])
        mapping[old] = node
        node.meta = dict(old.meta)
        value = compat.graph_value(old)
        if old.op == 'placeholder':
            supplied = next(inputs, None)
            value = value if value is not None else supplied
            if compat.is_tensor(value) and not compat.is_fake_tensor(value):
                if not compat.is_plain_tensor_or_parameter(value):
                    node.meta['reloc_reason'] = 'tensor_subclass'
                    value = None
                elif value.layout != torch.strided or value.is_quantized:
                    node.meta['reloc_reason'] = 'unsupported_layout'
                    value = None
                else:
                    value = fake_mode.from_tensor(value, static_shapes=True)
        elif old.op == 'get_attr':
            # Captured constants already carry metadata; do not invoke getters.
            pass
        elif old.op in ('call_function', 'call_method'):
            source_node = node.args[0] if node.args else node.kwargs.get('input', node.kwargs.get('self'))
            source_value = values.get(source_node)
            try:
                target, args, kwargs = compat.fx_canonical_call(node, source_value)
                node.op, node.target, node.args, node.kwargs = 'call_function', target, args, kwargs
                def resolve(n):
                    if n not in values or values[n] is None:
                        raise ValueError('metadata_unavailable')
                    return values[n]
                if compat.fx_kind(node) == 'scalar':
                    compat.fx_validate_scalar(target, map_arg(args, resolve))
                if value is None:
                    with fake_mode, torch.no_grad():
                        value = compat.fx_fake_call(target, map_arg(args, resolve), map_arg(kwargs, resolve))
            except (ValueError, TypeError, IndexError, RuntimeError, NotImplementedError) as error:
                # Keep the specific expected exclusion rather than making every
                # unsupported call look like an unknown target.
                reason = str(error)
                node.meta['reloc_reason'] = reason if reason in {
                    'gather_arguments', 'gather_axis', 'gather_index', 'gather_rank', 'gather_shape',
                    'gather_out', 'gather_sparse_grad',
                    'masked_fill_inplace', 'masked_fill_arguments', 'masked_fill_source', 'masked_fill_mask', 'masked_fill_shape',
                    'embedding_arguments', 'embedding_max_norm', 'embedding_padding', 'embedding_training',
                    'embedding_source', 'embedding_index', 'embedding_pooling', 'embedding_out',
                    'take_along_dim_arguments', 'take_along_dim_out', 'take_along_dim_flatten',
                    'take_along_dim_index', 'take_along_dim_rank', 'take_along_dim_axis', 'take_along_dim_shape',
                    'interleave_arguments', 'interleave_axis', 'interleave_count', 'interleave_rank',
                    'interleave_output_size', 'interleave_tensor', 'interleave_cuda_source', 'symbolic_interleave',
                    'repeat_arguments', 'repeat_factor', 'repeat_rank', 'repeat_source', 'symbolic_repeat',
                    'broadcast_arguments', 'broadcast_shape', 'broadcast_source', 'broadcast_rank',
                    'broadcast_witness', 'symbolic_broadcast', 'integer_overflow',
                    'unbind_arguments', 'unbind_axis', 'unbind_count', 'symbolic_unbind', 'empty_tensor',
                    'chunk_count', 'chunk_empty', 'chunk_arity', 'symbolic_chunk',
                    'split_sizes', 'split_arguments', 'split_axis', 'symbolic_split', 'split_count',
                    'select_bounds', 'select_symbolic', 'rank_zero', 'concat_out', 'concat_axis',
                    'unrecognized_fx_target', 'metadata_unavailable', 'unsupported_padding',
                    'unsupported_view_dimension', 'unsupported_indexing', 'unsupported_slice_step',
                    'narrow_argument', 'narrow_bounds', 'symbolic_window',
                } else 'normalization_failed'
                value = None
        if value is not None:
            values[node] = value
            node.meta['val'] = value
        else:
            values[node] = None
            node.meta.pop('val', None)
            node.meta.pop('example_value', None)
    return GraphModule(gm, graph)


def _options(node):
    return {k: v for k, v, _ in compat.bound_schema_arguments(node.target, node.args, node.kwargs)}


def _tensor_input(node):
    # Rejected functional embeddings retain their original IDs-first order.
    # Their IDs can still be the output of an independent layout transfer.
    if 'reloc_reason' in node.meta:
        import torch
        if node.target is torch.nn.functional.embedding:
            table = node.args[1] if len(node.args) > 1 else node.kwargs.get('weight')
            return table if hasattr(table, 'op') else None
    return node.args[0] if node.args and hasattr(node.args[0], 'op') else None


def _layout(node):
    kind = compat.fx_kind(node)
    return kind in INDEXED_BY_KIND or kind in {
        'slice', 'permute', 'transpose', 'reshape', 'squeeze', 'unsqueeze', 'flatten', 'materialize', 'pad'}


def _transfer(node):
    return compat.fx_kind(node) == 'transfer'


def _typed(node):
    return compat.fx_kind(node) in {'dequantize', 'quantize'}


def _moves_device(node):
    """A transfer-kind node that changes the device; without metadata on both
    ends it is treated as a device move (the recipe then rejects it precisely)."""
    if not _transfer(node):
        return False
    before = compat.graph_value(_tensor_input(node)) if _tensor_input(node) is not None else None
    after = compat.graph_value(node)
    if not (compat.is_tensor(before) and compat.is_tensor(after)):
        return True
    return before.device != after.device


class _Reject(Exception):
    def __init__(self, reason):
        self.reason = reason


def _require(condition, reason):
    if not condition:
        raise _Reject(reason)


def _safety(nodes, root, members, *, multiple_results=False, parameters=()):
    """Known aliases form a conservative closure, including external views.
    Include explicit parameter roots when writes outside the matched chain
    can affect a runtime parameter snapshot."""
    involved = {root, *members}
    aliases = involved.union(parameters)
    for member in members:
        if compat.fx_kind(member) in ('gather', 'take_along_dim', 'embedding', 'masked_fill'):
            # Index and mask writes can change which coordinates the copy observes.
            aliases.update(member.all_input_nodes)
    edges = []
    for node in nodes:
        if compat.graph_may_alias_inputs(node):
            edges.append({node, *node.all_input_nodes})
    changed = True
    while changed:
        changed = False
        for edge in edges:
            if aliases.intersection(edge) and not edge <= aliases:
                aliases.update(edge)
                changed = True
    for node in nodes:
        if ((compat.graph_mutates(node) or node.kwargs.get('out') is not None)
                and any(n in aliases for n in node.all_input_nodes)):
            raise _Reject('mutation')
    positions = {node: i for i, node in enumerate(nodes)}
    for node in nodes[positions[root] + 1:positions[members[-1]]]:
        if node not in involved and node.op in ('call_function', 'call_method', 'call_module'):
            if compat.fx_kind(node) is None or 'reloc_reason' in node.meta:
                raise _Reject('unknown_side_effect')
    if multiple_results:
        return
    for member in members[:-1]:
        _require(all(user in involved for user in member.users), 'escaping_intermediate')


def _fill(dtype, value):
    _require(type(value) in (int, float, bool), 'unsupported_padding')
    try:
        if dtype == 'int8':
            _require(int(value) == value and -128 <= value <= 127, 'unsupported_padding')
            bits = int(value) & 255
        else:
            packed = struct.pack('<f' if dtype == 'float32' else '<e', value)
            bits = int.from_bytes(packed, 'little')
        return Fill(dtype, bits)
    except (OverflowError, ValueError, struct.error):
        raise _Reject('unsupported_padding') from None


def _constant_fold(expr):
    try:
        return Const(expr.evaluate({}))
    except KeyError:
        return expr


def _view_dim(dim, rank):
    _require(type(dim) is int and -rank <= dim < rank, 'unsupported_view_dimension')
    return dim % rank


def _windows(node, shape):
    """Normalize basic indexing and ATen slice with Python clipping semantics."""
    import operator
    if node.target is operator.getitem:
        terms = compat.slice_terms(node.args[1], len(shape))
    else:
        opts = _options(node)
        axis = _view_dim(opts.get("dim", 0), len(shape))
        terms = ((axis, slice(opts.get("start"), opts.get("end"), opts.get("step", 1))),)
    for axis, key in terms:
        if type(key) is int:
            size = expression(shape[axis])
            _require(isinstance(size, Const), "select_symbolic")
            _require(-size.value <= key < size.value, "select_bounds")
            yield Window(axis, key % size.value, 1, 1), True
            continue
        _require(all(v is None or type(v) is int for v in (key.start, key.stop, key.step)),
                 "symbolic_window")
        _require(key.step is None or 0 < key.step < 2**63, "unsupported_slice_step")
        extent = expression(shape[axis])
        _require(isinstance(extent, Const), "symbolic_window")
        start, stop, step = key.indices(extent.value)
        count = len(range(start, stop, step))
        _require(count > 0, "empty_window")
        yield Window(axis, start, count, step), False


def _cast(before, after):
    op = _CASTS.get((compat.dtype_name(before), compat.dtype_name(after)))
    _require(op is not None, 'typed_transform_unavailable')
    return op


def _parameter(value, role, per_channel, extent, context, parameters):
    """A dequantize operand as the recipe records it: exact inline bits for a
    Python scalar, a named runtime binding for a tensor-valued graph node."""
    import torch
    if hasattr(value, 'op'):
        tensor = compat.graph_value(value)
        _require(compat.is_tensor(tensor), 'metadata_unavailable')
        _require(value.op in ('placeholder', 'get_attr'), 'unsupported_parameter')
        if role == 'scale':
            _require(tensor.dtype == torch.float32, 'parameter_dtype_unsupported')
            dtype = 'float32'
        else:
            _require(tensor.dtype in (torch.int32, torch.int64, torch.int8), 'parameter_dtype_unsupported')
            dtype = 'int32'
        if per_channel:
            _require(len(tensor.shape) == 1, 'unsupported_parameter')
            length = context.expression(tensor.shape[0])
            _require(length == extent, 'unsupported_parameter')
            extents = (length,)
        else:
            _require(len(tensor.shape) == 0, 'unsupported_parameter')
            extents = ()
        parameters.setdefault(value.name, value)
        return BindingParam(value.name, dtype, extents)
    _require(not per_channel, 'unsupported_parameter')
    if role == 'scale':
        _require(type(value) in (float, int) and math.isfinite(value) and value > 0, 'unsupported_parameter')
        bits = struct.unpack('<I', struct.pack('<f', float(value)))[0]
        return InlineParam('float32', (), (bits,))
    _require(type(value) is int and -128 <= value <= 127, 'unsupported_parameter')
    return InlineParam('int32', (), (value & 0xFFFFFFFF,))


def _dequantize(node, value, current_dtype, shape, context, parameters):
    import torch
    opts = _options(node)
    _require(current_dtype == 'int8' and value.dtype == torch.float32, 'typed_transform_unavailable')
    _require(opts.get('dtype') == torch.int8, 'unsupported_dtype')
    _require(opts.get('quant_min') == -128 and opts.get('quant_max') == 127, 'unsupported_quantization_range')
    _require(opts.get('out_dtype') in (None, torch.float32), 'typed_transform_unavailable')
    per_channel = 'scales' in opts
    axis = None
    extent = None
    if per_channel:
        axis = opts.get('axis')
        _require(type(axis) is int and 0 <= axis < len(shape), 'unsupported_channel_axis')
        extent = expression(shape[axis])
    scale = _parameter(opts['scales' if per_channel else 'scale'], 'scale', per_channel, extent, context, parameters)
    raw_zero_point = opts.get('zero_points' if per_channel else 'zero_point')
    zero_point = None
    if raw_zero_point is not None:
        zero_point = _parameter(raw_zero_point, 'zero_point', per_channel, extent, context, parameters)
    return Dequantize('float32', scale, zero_point, axis, 'affine')


def _recipe(root, members, *, allow_async=False):
    import torch
    from torch.fx import map_arg
    source = compat.graph_value(root)
    _require(compat.is_tensor(source), root.meta.get('reloc_reason', 'metadata_unavailable'))
    _require(compat.is_fake_tensor(source) or compat.is_plain_tensor_or_parameter(source), 'tensor_subclass')
    _require(source.layout == torch.strided and not source.is_quantized, 'unsupported_layout')
    # Gradient-requiring only while autograd could record. Dynamo guards the
    # grad mode a graph was captured under, and the returned graph callable
    # re-checks it per call, so a no_grad capture of parameters is eligible.
    _require(not source.requires_grad or not torch.is_grad_enabled(), 'requires_grad')
    _require(len(source.shape) > 0, 'rank_zero')
    _require(not any(type(d) is int and d == 0 for d in source.shape), 'empty_tensor')
    context = compat.SymbolicContext.from_tensor(source)
    src = context.tensor_spec(source, require_dense=False)
    _require(src.offset == Const(0) and src.strides == dense_strides(src.shape), 'source_layout')
    _require(src.dtype in ELEMENT_BYTES, 'unsupported_dtype')
    windowed = any(compat.fx_kind(node) == 'slice' for node in members)
    if windowed:
        _require(not context.sources, 'symbolic_window')
        _require(src.dtype in ('float16', 'float32') and source.device.type == 'cpu'
                 and _transfer(members[-1]) and all(compat.fx_kind(n) in {
                     'slice', 'transpose', 'permute', 'materialize'} for n in members[:-1]),
                 'window_chain_unsupported')
    async_upload = False
    operations, shape, direction = [], src.shape, None
    strides, offset = src.strides, src.offset
    current_dtype = src.dtype
    parameters = {}
    extent_guards = []
    for node in members:
        _require('reloc_reason' not in node.meta, node.meta.get('reloc_reason'))
        value = compat.graph_value(node)
        _require(compat.is_tensor(value), 'metadata_unavailable')
        _require(not value.requires_grad or not torch.is_grad_enabled(), 'requires_grad')
        kind = compat.fx_kind(node)
        if kind == 'slice':
            for op, drop_axis in _windows(node, shape):
                operations.append(op)
                shape = operation_shape(shape, op)
                offset = add(offset, mul(op.start, strides[op.axis]))
                strides = tuple(mul(s, op.step) if i == op.axis else s
                                for i, s in enumerate(strides))
                if drop_axis:
                    shape = shape[:op.axis] + shape[op.axis + 1:]
                    strides = strides[:op.axis] + strides[op.axis + 1:]
                    operations.append(Reshape(shape))
            continue
        opts = _options(node)
        def scalar(n):
            value = compat.graph_value(n)
            _require(value is not None and not compat.is_tensor(value), 'unsupported_symbolic_expr')
            return value
        opts = {k: v for k, v in opts.items() if k != 'self'}
        opts = map_arg(opts, scalar) if kind in {'reshape', 'pad'} else opts
        # Do not resolve the tensor self argument as a scalar.
        if kind == 'transfer':
            before = compat.graph_value(_tensor_input(node))
            moves = before.device != value.device
            if moves:
                _require(direction is None, 'multiple_transfers')
                devices = before.device.type, value.device.type
                if opts.get('non_blocking', False) is not False:
                    _require(allow_async and opts['non_blocking'] is True
                             and len(members) == 1 and root.op == 'placeholder'
                             and devices == ('cpu', 'cuda') and before.dtype == value.dtype
                             and src.dtype in ('float16', 'bfloat16', 'float32', 'int8') and not context.sources
                             and opts.get('layout') in (None, torch.strided)
                             and opts.get('copy', False) is False and len(node.all_input_nodes) == 1,
                             'nonblocking_unavailable')
                    async_upload = True
                _require(devices in {('cpu', 'cuda'), ('cuda', 'cpu')}, 'unsupported_device')
                direction = 'h2d' if devices[0] == 'cpu' else 'd2h'
                _require(opts.get('pin_memory') in (None, False), 'pinned_transfer_unavailable')
            else:
                # A same-device copy relocates nothing; a same-device cast is
                # a typed stage of the region that carries the transfer.
                _require(before.dtype != value.dtype, 'same_device_transfer')
            memory_format = opts.get('memory_format')
            _require(memory_format in (None, torch.preserve_format, torch.contiguous_format), 'unsupported_memory_format')
            if windowed:
                _require(direction == 'h2d' and before.dtype == value.dtype, 'window_chain_unsupported')
                # The destination must be a fresh dense copy. Check the captured
                # layout below, including preserve_format on transposed views.
                strides, offset = dense_strides(shape), Const(0)
            if before.dtype != value.dtype:
                op = _cast(before.dtype, value.dtype)
                _require(compat.dtype_name(before.dtype) == current_dtype, 'typed_transform_unavailable')
                operations.append(op)
                current_dtype = op.dtype
            if memory_format == torch.contiguous_format or moves:
                # _to_copy materializes densely across devices; a same-device
                # cast keeps the requested format.
                if memory_format == torch.contiguous_format or strides == dense_strides(shape):
                    strides = dense_strides(shape)
                    offset = Const(0)
        elif kind == 'dequantize':
            op = _dequantize(node, value, current_dtype, shape, context, parameters)
            operations.append(op)
            current_dtype = op.dtype
        elif kind == 'quantize':
            raise _Reject('quantize_semantics_unproved')
        elif kind in {'permute', 'transpose'}:
            _require(compat.dtype_name(value.dtype) == current_dtype, 'typed_transform_unavailable')
            rank = len(shape)
            if kind == 'permute':
                perm = tuple(opts['dims'])
            else:
                d0, d1 = opts['dim0'], opts['dim1']
                _require(type(d0) is int and type(d1) is int and -rank <= d0 < rank and -rank <= d1 < rank, 'unsupported_permutation')
                perm = list(range(rank))
                perm[d0 % rank], perm[d1 % rank] = perm[d1 % rank], perm[d0 % rank]
            _require(all(type(d) is int and -rank <= d < rank for d in perm), 'unsupported_permutation')
            perm = tuple(d % rank for d in perm)
            _require(sorted(perm) == list(range(rank)), 'unsupported_permutation')
            op = Transpose(perm)
            operations.append(op)
            shape = operation_shape(shape, op)
            strides = tuple(strides[d] for d in perm) if strides is not None else None
        elif kind in {'squeeze', 'unsqueeze'}:
            _require(compat.dtype_name(value.dtype) == current_dtype, 'typed_transform_unavailable')
            rank = len(shape)
            if kind == 'unsqueeze':
                dim = _view_dim(opts['dim'], rank + 1)
                if strides is not None:
                    inserted = Const(1) if dim == rank else mul(shape[dim], strides[dim])
                    strides = strides[:dim] + (inserted,) + strides[dim:]
                shape = shape[:dim] + (Const(1),) + shape[dim:]
            else:
                dims = opts.get('dim', tuple(range(rank)))
                dims = (dims,) if type(dims) is int else dims
                _require(isinstance(dims, (tuple, list)), 'unsupported_view_dimension')
                dims = tuple(_view_dim(d, rank) for d in dims)
                _require(len(set(dims)) == len(dims), 'unsupported_view_dimension')
                before = compat.graph_value(_tensor_input(node))
                removed = set()
                for dim in dims:
                    extent = _constant_fold(expression(shape[dim]))
                    if extent == Const(1):
                        removed.add(dim)
                    elif not isinstance(extent, Const):
                        # A symbolic no-op squeeze is valid only within a
                        # proved non-singleton family, guarded again at bind.
                        _require(compat.statically_at_least(before.shape[dim], 2), 'conditional_squeeze')
                        extent_guards.append(extent)
                shape = tuple(d for i, d in enumerate(shape) if i not in removed)
                if strides is not None:
                    strides = tuple(s for i, s in enumerate(strides) if i not in removed)
            _require(bool(shape), 'rank_zero')
            operations.append(Reshape(shape))
        elif kind in {'reshape', 'flatten'}:
            _require(compat.dtype_name(value.dtype) == current_dtype, 'typed_transform_unavailable')
            if kind == 'flatten':
                start = _view_dim(opts.get('start_dim', 0), len(shape))
                end = _view_dim(opts.get('end_dim', -1), len(shape))
                _require(start <= end, 'unsupported_view_dimension')
                target = shape[:start] + (product(shape[start:end + 1]),) + shape[end + 1:]
            else:
                target = opts.get('shape', opts.get('size'))
                target = infer_reshape(shape, tuple(context.expression(d) for d in target))
            op = Reshape(tuple(_constant_fold(d) for d in target))
            operations.append(op)
            was_dense = strides == dense_strides(shape)
            shape = op.shape
            if was_dense:
                strides = dense_strides(shape)
            else:
                # Non-dense reshape can alias or allocate. Keep the actual
                # descriptor unless a later explicit materialization proves it.
                try:
                    actual = context.tensor_spec(value, require_dense=False, positive_shape=shape)
                    strides, offset = actual.strides, actual.offset
                except UnsupportedSymbolicExpr:
                    strides = None
        elif kind == 'pad':
            _require(current_dtype not in STORAGE_ONLY, 'storage_transform_unsupported')
            _require(compat.dtype_name(value.dtype) == current_dtype, 'typed_transform_unavailable')
            context.add_pad_sizes(node)
            widths = opts['pad']
            _require(len(widths) % 2 == 0 and len(widths) <= 2 * len(shape), 'unsupported_padding')
            widths = tuple(context.expression(w) for w in widths)
            _require(all(not isinstance(w, Const) or w.value >= 0 for w in widths), 'unsupported_padding')
            fill = _fill(current_dtype, opts.get('value', 0))
            for i in range(len(widths) // 2):
                op = Pad(len(shape) - 1 - i, widths[2*i], widths[2*i+1], fill)
                operations.append(op)
                shape = operation_shape(shape, op)
            strides, offset = dense_strides(shape), Const(0)
        elif kind == 'materialize':
            _require(compat.dtype_name(value.dtype) == current_dtype, 'typed_transform_unavailable')
            _require(opts.get('memory_format') in (None, torch.contiguous_format), 'unsupported_memory_format')
            # clone(None) preserves format, unlike contiguous's default.
            if node.target == torch.ops.aten.contiguous.default:
                if strides != dense_strides(shape):
                    before = compat.graph_value(_tensor_input(node))
                    unconditional = (compat.is_tensor(before) and len(before.shape) == len(shape)
                                     and all(compat.statically_at_least(d, 2) for d in before.shape))
                    if unconditional:
                        # Every extent is provably >= 2, so a non-dense layout
                        # is never contiguous and contiguous() materializes
                        # densely. The >= 2 family becomes a runtime guard.
                        extent_guards.extend(d for d in shape if not isinstance(expression(d), Const))
                    else:
                        _require(not context.sources, 'conditional_materialization')
                actual = context.tensor_spec(value, require_dense=False, positive_shape=shape)
                strides, offset = actual.strides, actual.offset
            elif opts.get('memory_format') == torch.contiguous_format:
                strides, offset = dense_strides(shape), Const(0)
    _require(direction is not None, 'same_device_transfer')
    _require(offset == Const(0) and strides == dense_strides(shape), 'destination_layout')
    # Shape/stride provenance follows exact operator arguments. FakeTensor may
    # rewrite a positive extent N into Max(1,N) in dense strides; positivity is
    # an explicit bind_recipe guard, not a shape hint read here.
    actual = context.tensor_spec(compat.graph_value(members[-1]), require_dense=False, positive_shape=shape)
    if actual.shape != shape and any(isinstance(op, Pad) for op in operations):
        from .symbolic import same_padded_shape
        _require(same_padded_shape(shape, actual.shape), 'unsupported_symbolic_expr')
        _require(actual.strides == dense_strides(actual.shape) and actual.offset == offset,
                 'destination_layout')
    else:
        _require(actual.shape == shape, 'unsupported_symbolic_expr')
        _require(actual.strides == strides and actual.offset == offset, 'destination_layout')
    _require(actual.dtype == current_dtype, 'typed_transform_unavailable')
    if async_upload:
        try:
            return AsyncH2DRecipe(tuple(d.value for d in shape), current_dtype), context, (), ()
        except (ValueError, AttributeError):
            raise _Reject('nonblocking_unavailable') from None
    destination = TensorSpec(shape, strides, offset, current_dtype)
    recipe = Recipe(src, tuple(operations), destination, direction,
                    tuple(size.name for size in context.size_nodes.values()))
    ordered = tuple(parameters[binding.name] for binding in recipe.parameter_bindings)
    return recipe, context, tuple(dict.fromkeys(extent_guards)), ordered


def _extract(gm, root, members, context, parameters):
    """node_copy retains exact raw call targets, options and exception behavior.

    The extracted callable takes the source, then every scalar placeholder in
    graph order, then every runtime parameter in recipe declaration order.
    """
    from torch.fx import Graph, GraphModule
    graph = Graph()
    mapping = {root: graph.placeholder('src')}
    parameter_set = set(parameters)
    external, dependencies = [], set()
    def visit(node):
        if node in mapping or node in dependencies or node in parameter_set:
            return
        if node.name in context.size_nodes:
            external.append((node, context.size_nodes[node.name]))
            return
        if node.op == 'placeholder':
            value = compat.graph_value(node)
            _require(not compat.is_tensor(value), 'unsupported_symbolic_expr')
            expression = context.expression(value)
            external.append((node, expression))
            return
        _require(node in members or compat.fx_kind(node) == 'scalar', 'unsupported_symbolic_expr')
        for arg in node.all_input_nodes:
            visit(arg)
        dependencies.add(node)
    for member in members:
        visit(member)
    # Graph order is the stable calling convention for scalar placeholders.
    bindings = []
    for node in gm.graph.nodes:
        found = next((expr for n, expr in external if n is node), None)
        if found is not None:
            mapping[node] = graph.placeholder(node.name)
            bindings.append((node.name, found))
    for node in parameters:
        mapping[node] = graph.placeholder(node.name)
    for node in gm.graph.nodes:
        if node in dependencies:
            mapping[node] = graph.node_copy(node, lambda n: mapping[n])
    graph.output(mapping[members[-1]])
    return GraphModule(gm, graph), tuple(bindings)


def _indexed_recipe(root, members):
    """Only selection first, then an optional single cast and blocking H2D.

    The portable recipe records the physical source and explicit index operand.
    """
    import torch
    source = compat.graph_value(root)
    select = members[0]
    kind = compat.fx_kind(select)
    _require(kind in INDEXED_BY_KIND, 'unsupported_index_select')
    row_list = kind == 'index_select'
    _require('reloc_reason' not in select.meta, select.meta.get('reloc_reason'))
    _require(compat.is_tensor(source) and source.device.type == 'cpu', 'unsupported_index_select')
    _require(not source.requires_grad or not torch.is_grad_enabled(), 'requires_grad')
    _require(source.dim() >= 1 and source.layout == torch.strided and not source.is_quantized,
             'unsupported_index_select')
    ctx = compat.SymbolicContext.from_tensor(source)
    spec = ctx.tensor_spec(source, require_dense=False)
    _require(spec.offset == Const(0) and spec.strides == dense_strides(spec.shape), 'source_layout')
    opts = _options(select)
    if not row_list:
        _require(source.dim() == 2 and source.dtype in (torch.float16, torch.float32), kind + '_source')
    else:
        _require(type(opts['dim']) is int and opts['dim'] in (0, -source.dim()), 'unsupported_index_select_dim')
    index = opts['indices' if kind in ('take_along_dim', 'embedding') else 'index']
    _require(hasattr(index, 'op') and index.op in ('placeholder', 'get_attr'), 'unsupported_index_select')
    value = compat.graph_value(index)
    _require(compat.is_tensor(value) and value.device.type == 'cpu' and value.dim() > 0
             and value.dtype in (torch.int32, torch.int64) and value.layout == torch.strided,
             'unsupported_index_select')
    if kind != 'embedding':
        _require(value.dim() == (1 if row_list else 2), 'unsupported_index_select')
    _require(all(compat.fx_kind(n) == 'transfer' for n in members[1:]), 'unsupported_index_select')
    recipe, context, guards, parameters = _recipe(select, members[1:])
    _require(recipe.direction == 'h2d' and len(recipe.operations) <= 1
             and all(isinstance(op, Cast) for op in recipe.operations), 'unsupported_index_select')
    ctx.add_tensor(value, 'indices')
    index_shape = tuple(ctx.expression(d) for d in value.shape)
    index_spec = TensorSpec(index_shape, dense_strides(index_shape), Const(0), compat.dtype_name(value.dtype))
    if not row_list:
        _require(ctx.tensor_spec(value, require_dense=False) == index_spec, kind + '_index_layout')
        selection = INDEXED_BY_KIND[kind](index_spec, 0 if kind == 'embedding' else opts['dim'])
        shape = operation_shape(spec.shape, selection)
        actual = tuple(ctx.expression(d) for d in compat.graph_value(select).shape)
        _require(shape == actual, kind + '_shape')
    else:
        selection, shape = IndexSelect(index_spec), (index_shape[0], *spec.shape[1:])
    destination = TensorSpec(shape, dense_strides(shape), Const(0), recipe.destination.dtype)
    return Recipe(spec, (selection, *recipe.operations), destination, 'h2d'), ctx, guards, (index,)


def _placement_candidate(gm, nodes, originals, join, tails):
    from torch.fx import Graph, GraphModule

    kind = compat.fx_kind(join)
    concat = kind == 'concat'
    opts = _options(join)
    inputs = opts.get('tensors')
    _require(isinstance(inputs, (list, tuple)) and len(inputs) >= 2, kind + '_inputs')
    if concat:
        # Normalization deliberately drops metadata on unknown producers.
        # Captured metadata is sufficient to classify a retained GPU cat,
        # but never authorizes a transfer rewrite.
        values = [compat.graph_value(originals[n.name]) if 'reloc_reason' in n.meta
                  else compat.graph_value(n) for n in inputs if hasattr(n, 'meta')]
        if len(values) == len(inputs) and all(compat.is_tensor(v) for v in values):
            _require(not any(type(d) is int and d == 0 for v in values for d in v.shape),
                     'concat_empty')
            _require(not (all(v.device.type == 'cuda' for v in values) and
                          all(n.name not in tails and not _moves_device(n) for n in inputs)),
                     'concat_gpu_only')
    _require(all(getattr(n, 'name', None) in tails for n in inputs), kind + '_inputs')
    _require(len(set(inputs)) == len(inputs) and all(len(n.users) == 1 for n in inputs),
             'escaping_intermediate')
    parts = [tails[n.name] for n in inputs]
    first = parts[0]
    spec = first.recipe.destination
    rank = len(spec.shape) if concat else len(spec.shape) + 1
    dim = opts.get('dim', 0)
    _require(type(dim) is int and -rank <= dim < rank, kind + '_axis')
    axis = dim % rank
    _require(concat or axis == 0, 'stack_axis')
    _require(rank <= 64, kind + '_rank')
    by_name = {n.name: n for n in nodes}
    roots = [by_name[p.source] for p in parts]
    _require(len(set(roots)) == len(roots), kind + '_inputs')
    for part in parts:
        slot = part.recipe
        kinds = [compat.fx_kind(by_name[name]) for name in part.members]
        _require(slot.direction == 'h2d' and part.device == first.device and
                 slot.destination.dtype == spec.dtype and spec.dtype in ('float16', 'float32'),
                 kind + '_layout')
        if concat:
            shape = slot.destination.shape
            _require(kinds == ['transfer'] and not slot.operations and
                     shape[:axis] == spec.shape[:axis] and shape[axis + 1:] == spec.shape[axis + 1:]
                     and len(shape) == rank, 'concat_layout')
        else:
            _require(slot.destination == spec and kinds in (['transfer'], ['transfer', 'pad']) and
                     all(isinstance(op, Pad) for op in slot.operations), 'stack_layout')
        _require(not (part.parameters or part.symbol_sources or part.symbolic_bindings or
                      part.extent_guards or slot.size_inputs) and
                 all(isinstance(d, Const) and d.value > 0
                     for d in (*slot.source.shape, *slot.destination.shape)), kind + '_dynamic')
    names = {name for p in parts for name in p.members}
    members = [n for n in nodes if n.name in names] + [join]
    for root in roots:
        _safety(nodes, root, members)

    # Preserve operand order even when FX scheduled transfers in another order.
    graph = Graph()
    mapping = {originals[n.name]: graph.placeholder(f'src{i}') for i, n in enumerate(roots)}
    for member in members:
        old = originals[member.name]
        _require(all(n in mapping for n in old.all_input_nodes), kind + '_inputs')
        mapping[old] = graph.node_copy(old, lambda n: mapping[n])
    graph.output(mapping[originals[join.name]])
    slots = tuple(p.recipe for p in parts)
    if concat:
        length = sum(slot.destination.shape[axis].value for slot in slots)
        shape = (*spec.shape[:axis], Const(length), *spec.shape[axis + 1:])
    else:
        shape = (Const(len(parts)), *spec.shape)
    target = TensorSpec(shape, dense_strides(shape), Const(0), spec.dtype)
    recipe = ConcatRecipe(slots, target, axis) if concat else StackRecipe(slots, target)
    return Candidate(first.source, join.name, tuple(n.name for n in members), recipe, (), (),
                     GraphModule(gm, graph), device=first.device,
                     parameters=tuple(p.source for p in parts[1:]),
                     stack_parts=() if concat else tuple(parts))


def _copy_origin(index, dst, src):
    """Normalize a static leading index and unit-stride spatial slices."""
    keys = index if isinstance(index, tuple) else (index,)
    _require(len(keys) <= len(dst) and 2 <= len(src) <= len(dst), 'copy_rank')
    keys = keys + (slice(None),) * (len(dst) - len(keys))
    leading = len(dst) - len(src)
    plane = 0
    for key, extent in zip(keys[:leading], dst[:leading]):
        _require(type(key) is int and -extent <= key < extent, 'copy_index')
        plane = plane * extent + key % extent
    starts = []
    for axis, (key, extent, size) in enumerate(zip(keys[leading:], dst[leading:], src)):
        _require(isinstance(key, slice) and (key.step is None or (type(key.step) is int and key.step == 1)) and
                 all(k is None or (type(k) is int and -extent <= k <= extent)
                     for k in (key.start, key.stop)), 'copy_slice')
        start, stop, _ = key.indices(extent)
        _require(stop - start == size, 'copy_shape')
        if axis < len(src) - 2:
            _require(start == 0 and size == extent, 'copy_planes')
            plane *= size
        else:
            starts.append(start)
    return (plane, *starts)


def _copy_candidate(gm, dst, nodes, values):
    import operator
    import torch
    from torch.fx import Graph, GraphModule

    opts = dst.kwargs
    _require(not opts.get('requires_grad') and opts.get('out') is None and
             opts.get('layout') in (None, torch.strided) and
             opts.get('memory_format') in (None, torch.contiguous_format), 'copy_destination')
    shape = dst.args[0] if dst.args else opts.get('size')
    _require(isinstance(shape, (tuple, list)) and 2 <= len(shape) <= 64 and
             all(type(d) is int and d > 0 for d in shape), 'copy_static')
    device, dtype = opts.get('device'), opts.get('dtype')
    captured = compat.graph_value(dst)
    if dtype is None and compat.is_tensor(captured):
        dtype = captured.dtype
    _require(isinstance(device, (str, torch.device)) and torch.device(device).type == 'cuda' and
             dtype in (torch.float16, torch.float32), 'copy_destination')

    def spec(dims):
        dims = tuple(map(Const, dims))
        return TensorSpec(dims, dense_strides(dims), Const(0), compat.dtype_name(dtype))

    target = spec(shape)
    descriptors = [target]
    members, sources, origins, boxes = [], [], [], []
    # Require an uninterrupted run of private views and dead copy_ results.
    # Moving even a single write across an alias read or source mutation
    # could change the observed bytes.
    pos = nodes.index(dst) + 1
    while pos + 1 < len(nodes):
        view, write = nodes[pos:pos + 2]
        if not (view.op == 'call_function' and view.target is operator.getitem and
                view.args[0] is dst and write.op == 'call_method' and
                write.target == 'copy_' and write.args[0] is view):
            break
        _require(list(view.users) == [write] and not write.users, 'escaping_copy')
        _require(len(write.args) in (2, 3) and not set(write.kwargs) - {'non_blocking'} and
                 (write.args[2] if len(write.args) == 3 else write.kwargs.get('non_blocking', False))
                 is False, 'copy_options')
        source = write.args[1]
        _require(getattr(source, 'op', None) == 'placeholder', 'copy_source')
        tensor = values.get(source.name)
        _require(compat.is_tensor(tensor) and tensor.device.type == 'cpu' and
                 tensor.layout == torch.strided and not tensor.is_quantized and
                 (not tensor.requires_grad or not torch.is_grad_enabled()), 'copy_source')
        _require(tensor.dtype == dtype, 'copy_dtype')
        dims = tuple(tensor.shape)
        _require(all(type(d) is int and d > 0 for d in dims), 'copy_static')
        _require(tensor.is_contiguous() and tensor.storage_offset() == 0, 'copy_layout')
        origin = _copy_origin(view.args[1], shape, dims)
        spans = (math.prod(dims[:-2]), *dims[-2:])
        box = tuple((a, a + n) for a, n in zip(origin, spans))
        for other in boxes:
            _require(any(b <= c or d <= a for (a, b), (c, d) in zip(box, other)), 'copy_overlap')
        boxes.append(box)
        members.extend((view, write))
        descriptors.append(spec(dims))
        sources.append(source)
        origins.append(origin)
        pos += 2

    _require(bool(members), 'copy_sequence')
    # No other view or user of the allocation may observe a partial state.
    _require(all(user in members or user.op == 'output' for user in dst.users), 'copy_observer')
    graph = Graph()
    mapping = {dst: graph.placeholder('destination')}
    for i, source in enumerate(sources):
        mapping[source] = graph.placeholder(f'src{i}')
    for member in members:
        mapping[member] = graph.node_copy(member, lambda n: mapping[n])
    graph.output(mapping[dst])
    slots = tuple(Recipe(t, (), t, 'h2d') for t in descriptors)
    recipe = CopyRecipe(slots, target, tuple(origins))
    return Candidate(dst.name, members[-1].name, tuple(n.name for n in members), recipe,
                     (), (), GraphModule(gm, graph), device=torch.device(device),
                     parameters=tuple(s.name for s in sources))


def _copy_regions(gm, normalized, candidates, exclusions):
    import torch
    nodes = list(gm.graph.nodes)
    if not any(n.op == 'call_method' and n.target == 'copy_' for n in nodes):
        return
    values = {n.name: compat.graph_value(n) for n in normalized if n.op == 'placeholder'}
    for dst in nodes:
        if dst.op != 'call_function' or dst.target not in (torch.full, torch.zeros, torch.empty):
            continue
        try:
            candidate = _copy_candidate(gm, dst, nodes, values)
        except _Reject as error:
            exclusions.append(Exclusion(dst.name, error.reason))
            continue
        accepted = {candidate.source, *candidate.members}
        exclusions[:] = [e for e in exclusions if e.node not in accepted]
        candidates.append(candidate)


def _masked_fill_candidate(gm, nodes, originals, view, transfer):
    import math
    import struct
    import torch

    _require('reloc_reason' not in view.meta, view.meta.get('reloc_reason'))
    root, mask, value = view.args
    _require(root.op == mask.op == 'placeholder', 'masked_fill_inputs')
    source, predicate = compat.graph_value(root), compat.graph_value(mask)
    _require(not source.requires_grad or not torch.is_grad_enabled(), 'requires_grad')
    _require(predicate.is_contiguous() and predicate.storage_offset() == 0, 'masked_fill_mask')
    context = compat.SymbolicContext.from_tensor(source)
    src = context.tensor_spec(source, require_dense=False)
    _require(src.offset == Const(0) and src.strides == dense_strides(src.shape), 'source_layout')
    _require(len(transfer.all_input_nodes) == 1, 'masked_fill_transfer')
    copy, _, _, _ = _recipe(view, [transfer])
    _require(copy.direction == 'h2d' and not copy.operations and copy.source == src, 'masked_fill_transfer')
    _safety(nodes, root, [view, transfer])
    # ATen converts Half via float and rejects finite overflow before rounding.
    _require(type(value) is not int or -(1 << 63) <= value < (1 << 63), 'masked_fill_scalar')
    _require(not math.isfinite(value) or abs(value) <= torch.finfo(source.dtype).max, 'masked_fill_scalar')
    packed = struct.pack('<f', value)
    if source.dtype == torch.float16:
        packed = struct.pack('<e', struct.unpack('<f', packed)[0])
    recipe = MaskedFillRecipe(src, tuple(predicate.shape), int.from_bytes(packed, 'little'))
    original, _ = _extract(gm, originals[root.name], [originals[view.name], originals[transfer.name]],
                           context, [originals[mask.name]])
    return Candidate(root.name, transfer.name, (view.name, transfer.name), recipe, (), (), original,
                     device=compat.graph_value(transfer).device, parameters=(mask.name,))


def _repeated_read_candidate(gm, nodes, originals, view, transfer):
    import torch
    from .symbolic import interleave_shape, repeat_shape

    kind = compat.fx_kind(view)

    _require('reloc_reason' not in view.meta, view.meta.get('reloc_reason'))
    root = _tensor_input(view)
    _require(root is not None and root.op == 'placeholder', kind + '_source')
    source = compat.graph_value(root)
    _require(compat.is_tensor(source) and source.device.type == 'cpu' and
             source.dtype in (torch.float16, torch.float32, torch.bfloat16), kind + '_source')
    _require(not source.requires_grad or not torch.is_grad_enabled(), 'requires_grad')
    expand_as = view.target is torch.ops.aten.expand_as.default
    if kind == 'interleave':
        _, count, axis = view.args
        shape = interleave_shape(source.shape, count, axis, source.element_size())
    elif kind == 'repeat':
        factors = tuple(view.args[1])
        shape = repeat_shape(source.shape, factors, source.element_size())
    else:
        shape = tuple(compat.graph_value(view.args[1]).shape if expand_as else view.args[1])
    expanded = compat.graph_value(view)
    _require(compat.is_tensor(expanded) and tuple(expanded.shape) == shape, kind + '_shape')
    if kind == 'broadcast':
        # Without repeated reads preserve_format may retain observable unit strides.
        _require(expanded.numel() > source.numel(), 'broadcast_identity')
    context = compat.SymbolicContext.from_tensor(source)
    scalar = source.ndim == 0
    if scalar:
        _require(source.storage_offset() == 0, 'source_layout')
        src = TensorSpec((Const(1),), (Const(1),), Const(0), compat.dtype_name(source.dtype))
    else:
        src = context.tensor_spec(source, require_dense=False)
        _require(src.offset == Const(0) and src.strides == dense_strides(src.shape), 'source_layout')
    _require('reloc_reason' not in transfer.meta and len(transfer.all_input_nodes) == 1,
             kind + '_transfer')
    opts = _options(transfer)
    _require(opts.get('non_blocking', False) is False, 'nonblocking_unavailable')
    _require(opts.get('pin_memory') in (None, False) and opts.get('memory_format') in
             (None, torch.preserve_format, torch.contiguous_format), kind + '_transfer')
    # Fake _to_copy may retain zero strides. A real overlapping expand
    # materializes a fresh contiguous destination for these memory formats.
    result = compat.graph_value(transfer)
    _require(compat.is_tensor(result) and result.device.type == 'cuda' and
             result.dtype == source.dtype and tuple(result.shape) == shape, kind + '_destination')
    _safety(nodes, root, [view, transfer], multiple_results=True)
    original, _ = _extract(gm, originals[view.name], [originals[transfer.name]], context, ())
    witness = (view.args[1].name,) if expand_as else ()
    if kind == 'interleave':
        recipe = InterleaveRecipe(src, count, axis, scalar)
    elif kind == 'repeat':
        recipe = RepeatRecipe(src, factors, scalar)
    else:
        recipe = BroadcastRecipe(src, shape, scalar)
    return Candidate(root.name, transfer.name, (view.name, transfer.name),
                     recipe, (), (), original,
                     device=result.device, parameters=witness)


def _packed_unbind(gm, nodes, originals, unbind, chain):
    """Compile the H2D backing once. Only metadata may change before unbind."""
    import operator

    transfer = chain[0]
    root = _tensor_input(transfer)
    _require(root is not None and root.op == 'placeholder', 'unbind_source')
    _require('reloc_reason' not in unbind.meta, unbind.meta.get('reloc_reason'))
    _require(all(len(n.users) == 1 and 'reloc_reason' not in n.meta for n in chain),
             'unbind_chain')
    backing, context, _, parameters = _recipe(root, [transfer])
    _require(backing.direction == 'h2d' and not backing.operations and not parameters
             and not context.sources and len(transfer.all_input_nodes) == 1
             and backing.source.dtype in ('float16', 'float32', 'bfloat16'), 'unbind_transfer')
    rank = len(backing.source.shape)
    order = list(range(rank))
    for node in chain[1:]:
        opts = _options(node)
        if compat.fx_kind(node) == 'permute':
            dims = tuple(_view_dim(d, rank) for d in opts['dims'])
            _require(sorted(dims) == list(range(rank)), 'unsupported_permutation')
            order = [order[i] for i in dims]
        else:
            i, j = (_view_dim(opts[k], rank) for k in ('dim0', 'dim1'))
            order[i], order[j] = order[j], order[i]
    recipe = UnbindRecipe(backing.source, tuple(order), unbind.args[1])
    _require(recipe.count <= 256, 'unbind_count')
    indices = []
    for user in unbind.users:
        if user.op == 'output':
            continue
        _require(user.target is operator.getitem and len(user.args) == 2
                 and type(user.args[1]) is int and -recipe.count <= user.args[1] < recipe.count,
                 'unbind_tuple_use')
        indices.append(user)
    _safety(nodes, root, [*chain, unbind, *indices], multiple_results=True)
    original, bindings = _extract(gm, originals[root.name], [originals[transfer.name]], context, ())
    return Candidate(root.name, unbind.name, tuple(n.name for n in [*chain, unbind]),
                     recipe, (), bindings, original, device=compat.graph_value(transfer).device)


def _split_candidate(gm, nodes, originals, split, transfers):
    import operator
    import torch
    from torch.fx import Graph, GraphModule

    _require('reloc_reason' not in split.meta, split.meta.get('reloc_reason'))
    drop_axis = compat.fx_kind(split) == 'unbind'
    if drop_axis:
        root, axis = split.args
        sizes = (1,) * compat.graph_value(root).shape[axis]
    else:
        root, sizes, axis = split.args
    source = compat.graph_value(root)
    _require(root.op == 'placeholder' and compat.is_tensor(source) and
             source.device.type == 'cpu' and source.dtype in (torch.float16, torch.float32),
             'split_source')
    _require(not source.requires_grad or not torch.is_grad_enabled(), 'requires_grad')
    _require(all(d > 0 for d in source.shape), 'empty_tensor')
    context = compat.SymbolicContext.from_tensor(source)
    src = context.tensor_spec(source, require_dense=False)
    _require(src.offset == Const(0) and src.strides == dense_strides(src.shape), 'source_layout')
    _require(len(transfers) <= 256, 'split_count')
    indices = {}
    for view in split.users:
        _require(view.target is operator.getitem and len(view.args) == 2 and
                 type(view.args[1]) is int and -len(sizes) <= view.args[1] < len(sizes),
                 'split_tuple_use')
        indices[view] = view.args[1] % len(sizes)
    pieces = tuple(indices[_tensor_input(t)] for t in transfers)
    _require(all(sizes[i] for i in pieces), 'split_empty')
    recipe = SplitRecipe(src, axis, tuple(sizes), pieces, drop_axis)
    device = None
    for transfer, expected in zip(transfers, recipe.destinations):
        _require('reloc_reason' not in transfer.meta and len(transfer.all_input_nodes) == 1,
                 'split_transfer')
        opts = _options(transfer)
        _require(opts.get('non_blocking', False) is False, 'nonblocking_unavailable')
        _require(opts.get('pin_memory') in (None, False) and opts.get('memory_format') in
                 (None, torch.preserve_format, torch.contiguous_format), 'split_transfer')
        value = compat.graph_value(transfer)
        _require(compat.is_tensor(value) and value.device.type == 'cuda' and
                 device in (None, value.device) and value.dtype == source.dtype and
                 context.tensor_spec(value, require_dense=False) == expected, 'split_destination')
        device = value.device
    _safety(nodes, root, [split, *indices, *transfers], multiple_results=True)
    # Keep the original tuple and any untransferred views in the caller.
    # The saved callable replays exactly the selected copies on guard failure.
    graph = Graph()
    mapping = {originals[root.name]: graph.placeholder('src')}
    needed = {split, *(_tensor_input(t) for t in transfers), *transfers}
    for node in nodes:
        if node in needed:
            old = originals[node.name]
            mapping[old] = graph.node_copy(old, mapping.__getitem__)
    graph.output([mapping[originals[t.name]] for t in transfers])
    return Candidate(root.name, transfers[-1].name, tuple(t.name for t in transfers),
                     recipe, (), (), GraphModule(gm, graph), device=device)


def _d2h_candidates(gm, nodes, originals, seen, exclusions):
    """Recognize the complete region before ordinary transfer discovery.

    Work from the original calls because generic scalar normalization does
    not replay tensor arithmetic. Only the input needs fake metadata.
    """
    import operator
    import torch

    def call(n, *targets):
        return n is not None and n.op in ('call_method', 'call_function') and n.target in targets

    def parent(n):
        return n.args[0] if n.args and hasattr(n.args[0], 'op') else None

    def cpu(n):
        return call(n, 'cpu') or (call(n, 'to') and
               str(n.args[1] if len(n.args) > 1 else n.kwargs.get('device')) == 'cpu')

    def unary(n):
        return len(n.args) == 1 and not n.kwargs

    def next_node(n):
        _require(len(n.users) == 1, 'escaping_intermediate')
        return next(iter(n.users))

    by_name = {n.name: n for n in nodes}
    for clamp in originals.values():
        if not call(clamp, 'clamp', torch.clamp):
            continue
        widen = parent(clamp)
        if not call(widen, 'float') or parent(widen) is None:
            continue
        first = parent(widen)
        host_first = cpu(first)
        root = parent(first) if host_first else first
        if root is None:
            continue
        source = compat.graph_value(by_name[root.name])
        if not compat.is_tensor(source) or source.device.type != 'cuda':
            continue
        prefix = [first, widen] if host_first else [widen]
        seen.update(by_name[n.name] for n in prefix)
        try:
            _require(root.op == 'placeholder' and source.dtype == torch.float16 and
                     not (source.requires_grad and torch.is_grad_enabled()), 'd2h_source')
            _require(0 < source.ndim <= 64 and all(type(n) is int and n > 0 for n in source.shape)
                     and math.prod(source.shape) < 2**61, 'd2h_shape')
            ctx = compat.SymbolicContext.from_tensor(source)
            spec = ctx.tensor_spec(source, require_dense=False)
            _require(spec.offset == Const(0) and spec.strides == dense_strides(spec.shape), 'source_layout')
            _require(unary(widen), 'd2h_widen')
            bounds = ('min', 'max')
            _require(len(clamp.args) <= 3 and not clamp.kwargs.keys() - set(bounds[len(clamp.args)-1:]),
                     'd2h_clamp')
            opts = dict(zip(bounds, clamp.args[1:]))
            opts.update(clamp.kwargs)
            _require(all(type(opts.get(k)) in (float, int) and opts[k] == v
                         for v, k in enumerate(bounds)), 'd2h_clamp')
            mul = next_node(clamp)
            _require(call(mul, operator.mul, 'mul', torch.mul) and len(mul.args) == 2 and
                     mul.args[0] is clamp and not mul.kwargs, 'd2h_scale')
            scale = mul.args[1]
            _require(type(scale) in (int, float) and 1 <= scale <= 255 and int(scale) == scale,
                     'd2h_scale')
            rounding = next_node(mul)
            _require(call(rounding, 'round', torch.round) and unary(rounding), 'd2h_round')
            convert = next_node(rounding)
            _require(call(convert, 'byte') and unary(convert) or
                     call(convert, 'to') and ((convert.args[1:] == (torch.uint8,) and not convert.kwargs)
                     or (len(convert.args) == 1 and convert.kwargs == {'dtype': torch.uint8})), 'd2h_result')
            members = [*prefix, clamp, mul, rounding, convert]
            transfer = first if host_first else next_node(convert)
            if not host_first:
                members.append(transfer)
            _require(cpu(transfer), 'd2h_transfer')
            _require((call(transfer, 'cpu') and unary(transfer)) or
                     (call(transfer, 'to') and
                      ((len(transfer.args) == 2 and not transfer.kwargs) or
                       (len(transfer.args) == 1 and set(transfer.kwargs) == {'device'}))),
                     'd2h_transfer')
            normalized = [by_name[n.name] for n in members]
            _safety(nodes, by_name[root.name], normalized)
            original, _ = _extract(gm, root, members, ctx, ())
            recipe = D2HByteRecipe(tuple(source.shape), int(scale), 0 if host_first else 5)
            names = tuple(n.name for n in members)
            seen.update(normalized)
            exclusions[:] = [e for e in exclusions if e.node not in names]
            yield Candidate(root.name, names[-1], names, recipe, (), (), original, device=torch.device('cpu'))
        except (_Reject, UnsupportedSymbolicExpr) as error:
            exclusions.append(Exclusion(clamp.name, error.reason))


def import_graph(gm, example_inputs=None, *, fold_stacks=True, fold_concats=True):
    """Discover safe pure regions without changing gm; compilation is still required."""
    normalized = normalize_graph(gm, example_inputs)
    nodes = list(normalized.graph.nodes)
    originals = {n.name: n for n in gm.graph.nodes}
    exclusions = [Exclusion(n.name, n.meta['reloc_reason']) for n in nodes if 'reloc_reason' in n.meta]
    examples = dict(zip((n.name for n in nodes if n.op == 'placeholder'), example_inputs or ()))
    candidates, seen = [], set()
    # These regions own the transfer and are ineligible for joining
    # ordinary per-input layout plans into a stack or concat.
    independent = list(_d2h_candidates(gm, nodes, originals, seen, exclusions))
    from .row_scale import candidates as row_scale_candidates
    independent.extend(row_scale_candidates(gm, nodes, seen, exclusions))
    for split in nodes:
        kind = compat.fx_kind(split)
        if kind not in ('split', 'unbind'):
            continue
        if kind == 'unbind':
            producer = _tensor_input(split)
            chain = []
            while producer is not None and compat.fx_kind(producer) in ('transpose', 'permute'):
                chain.insert(0, producer)
                producer = _tensor_input(producer)
            if producer is not None and _transfer(producer):
                seen.add(producer)
                try:
                    independent.append(_packed_unbind(gm, nodes, originals, split, [producer, *chain]))
                except (_Reject, UnsupportedSymbolicExpr) as error:
                    exclusions.append(Exclusion(split.name, error.reason))
                continue
        transfers = [n for n in nodes if _transfer(n) and _tensor_input(n) in split.users]
        if not transfers:
            continue
        seen.update(transfers)
        try:
            independent.append(_split_candidate(gm, nodes, originals, split, transfers))
        except (_Reject, UnsupportedSymbolicExpr) as error:
            exclusions.append(Exclusion(split.name, error.reason))
    for transfer in nodes:
        if not _transfer(transfer) or transfer in seen:
            continue
        view = _tensor_input(transfer)
        if view is not None and compat.fx_kind(view) in ('masked_fill', 'broadcast', 'repeat', 'interleave'):
            seen.add(transfer)
            try:
                build = _masked_fill_candidate if compat.fx_kind(view) == 'masked_fill' else _repeated_read_candidate
                independent.append(build(gm, nodes, originals, view, transfer))
            except (_Reject, UnsupportedSymbolicExpr) as error:
                exclusions.append(Exclusion(transfer.name, error.reason))
            continue
        # Count across the entire layout-connected component, including forks.
        # A greedy linear walk alone can accidentally accept the first transfer
        # in a branched multi-transfer chain.
        component, pending = set(), [transfer]
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            parent = _tensor_input(current)
            adjacent = [u for u in current.users if _tensor_input(u) is current]
            if parent is not None:
                adjacent.append(parent)
            pending.extend(n for n in adjacent if n not in component and (_layout(n) or _transfer(n) or _typed(n)))
        transfers = [n for n in nodes if n in component and _moves_device(n)]
        if len(transfers) > 1:
            exclusions.extend(Exclusion(n.name, 'multiple_transfers') for n in transfers)
            seen.update(n for n in component if _transfer(n))
            continue
        members = [transfer]
        root = _tensor_input(transfer)
        while root is not None and (_layout(root) or _transfer(root) or _typed(root)):
            members.insert(0, root)
            root = _tensor_input(root)
        # Keep post-upload views and value transforms on the device. A
        # nonblocking plan covers the transfer alone.
        nonblocking = compat.graph_nonblocking(transfer)
        while not nonblocking:
            following = [u for u in members[-1].users if (_layout(u) or _transfer(u) or _typed(u)) and _tensor_input(u) is members[-1]]
            if len(following) != 1:
                break
            # A lookup on the uploaded rows belongs to the GPU consumer.
            # Keep the full component for transfer counting and alias checks.
            if (compat.fx_kind(members[0]) == 'index_select'
                    and compat.fx_kind(following[0]) == 'index_select'
                    and any(_moves_device(n) for n in members[1:])):
                break
            members.append(following[0])
        seen.update(n for n in members if _transfer(n))
        try:
            _require(root is not None, 'metadata_unavailable')
            _safety(nodes, root, members)
            indexed = any(compat.fx_kind(n) in INDEXED_BY_KIND for n in members)
            recipe, context, extent_guards, parameters = (
                _indexed_recipe(root, members) if indexed else _recipe(root, members, allow_async=True))
            if isinstance(recipe, AsyncH2DRecipe):
                example = examples.get(root.name)
                if compat.is_plain_tensor_or_parameter(example):
                    _require(example.is_pinned(), 'async_h2d_pageable')
                original, _ = _extract(gm, originals[root.name], [originals[transfer.name]], context, ())
                independent.append(Candidate(root.name, transfer.name, (transfer.name,), recipe,
                                             (), (), original, device=compat.graph_value(transfer).device))
                continue
            if recipe.source.dtype in STORAGE_ONLY:
                _require(not indexed, 'storage_transform_unsupported')
                # A dense reshape or direct transfer has no reordering to fuse.
                _require(any(isinstance(op, Transpose) and op.perm != tuple(range(len(op.perm)))
                             for op in recipe.operations), 'native_dense_copy')
            original, bindings = _extract(gm, originals[root.name], [originals[n.name] for n in members], context,
                                          [originals[p.name] for p in parameters])
            candidates.append(Candidate(root.name, members[-1].name, tuple(n.name for n in members), recipe, context.sources, bindings, original, extent_guards,
                                        compat.graph_value(members[-1]).device,
                                        () if indexed else (*context.size_nodes, *(p.name for p in parameters)),
                                        parameters[0].name if indexed else None))
        except (_Reject, UnsupportedSymbolicExpr) as error:
            exclusions.append(Exclusion(transfer.name, error.reason))
    tails = {c.tail: c for c in candidates}
    enabled = {'stack': fold_stacks, 'concat': fold_concats}
    for join in nodes:
        if not enabled.get(compat.fx_kind(join)) or 'reloc_reason' in join.meta:
            continue
        try:
            batch = _placement_candidate(gm, nodes, originals, join, tails)
        except _Reject as error:
            exclusions.append(Exclusion(join.name, error.reason))
            continue
        candidates = [c for c in candidates if c.tail not in batch.members]
        candidates.append(batch)
    _copy_regions(gm, nodes, candidates, exclusions)
    return ImportReport(tuple(candidates + independent), tuple(dict.fromkeys(exclusions)))
