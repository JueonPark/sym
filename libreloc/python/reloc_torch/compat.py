"""Version qualification and version-pinned Torch access points."""

from __future__ import annotations

import platform
import re
import sys
import sysconfig


_QUALIFIED_PYTHON = (3, 14, 7)
_QUALIFIED_SOABI = "cpython-314-x86_64-linux-gnu"
_QUALIFIED_TORCH = (2, 14, 0)
_TORCH_VERSION = re.compile(
    r"^(?P<base>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)(?P<suffix>\+[a-z0-9.]+)?$"
)


class CompatibilityError(RuntimeError):
    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


def _validate_version(
    *,
    python_version: tuple[int, int, int],
    python_releaselevel: str,
    implementation: str,
    gil_enabled: bool,
    soabi: str | None,
    torch_version: str,
    torch_cuda: str | None,
) -> None:
    if python_version != _QUALIFIED_PYTHON or python_releaselevel != "final":
        raise CompatibilityError(
            "unsupported_python_version", f"expected 3.14.7, got {python_version}"
        )
    if (
        implementation != "CPython"
        or not gil_enabled
        or soabi != _QUALIFIED_SOABI
    ):
        raise CompatibilityError(
            "unsupported_python_build",
            f"expected regular-GIL CPython cp314, got {implementation} {soabi}",
        )

    match = _TORCH_VERSION.fullmatch(torch_version)
    if match is None or tuple(
        int(match.group(name)) for name in ("base", "minor", "patch")
    ) != _QUALIFIED_TORCH:
        raise CompatibilityError(
            "unsupported_torch_version", f"expected 2.14.0, got {torch_version}"
        )

    suffix = match.group("suffix")
    if suffix == "+cpu" and torch_cuda is None:
        return
    if suffix == "+cu126" and torch_cuda == "12.6":
        return
    raise CompatibilityError(
        "unsupported_torch_build",
        f"expected +cpu/None or +cu126/12.6, got {suffix}/{torch_cuda}",
    )


def check_version() -> None:
    """Reject execution outside the one qualified Python/Torch baseline."""
    import torch

    gil_probe = getattr(sys, "_is_gil_enabled", None)
    _validate_version(
        python_version=sys.version_info[:3],
        python_releaselevel=sys.version_info.releaselevel,
        implementation=platform.python_implementation(),
        gil_enabled=bool(gil_probe and gil_probe()),
        soabi=sysconfig.get_config_var("SOABI"),
        torch_version=str(torch.__version__),
        torch_cuda=torch.version.cuda,
    )


def torch_dispatch_mode_type():
    """Return the version-pinned Python dispatch-mode base class."""
    from torch.utils._python_dispatch import TorchDispatchMode

    return TorchDispatchMode


def operator_name(func) -> str:
    return str(func)


def bound_schema_arguments(func, args, kwargs):
    bound = []
    for index, argument in enumerate(func._schema.arguments):
        if index < len(args):
            value = args[index]
        elif argument.name in kwargs:
            value = kwargs[argument.name]
        else:
            continue
        alias = argument.alias_info
        bound.append((argument.name, value, bool(alias is not None and alias.is_write)))
    return tuple(bound)


def is_layout_operator(func) -> bool:
    import torch

    return func in {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.permute.default,
        torch.ops.aten.as_strided.default,
        torch.ops.aten.clone.default,
    }


def is_foreach_copy_operator(func) -> bool:
    import torch

    return func is torch.ops.aten._foreach_copy_.default


def tensors_alias(left, right) -> bool:
    import torch

    return bool(torch._C._is_alias_of(left, right))


def is_tensor(value) -> bool:
    import torch

    return isinstance(value, torch.Tensor)


def is_plain_tensor_or_parameter(value) -> bool:
    import torch

    return type(value) in (torch.Tensor, torch.nn.Parameter)


from .records import TensorMetadata

def _dimension(value):
    return value if type(value) is int else str(value)


def tensor_metadata(tensor, *, graph=False):
    try:
        device = tensor.device
        device_type, device_index = device.type, device.index
    except Exception:
        device_type, device_index = "unknown", None
    try:
        layout = str(tensor.layout).removeprefix("torch.")
    except Exception:
        layout = "unknown"
    capacity = None
    if layout == "strided":
        try:
            value = tensor.untyped_storage().nbytes()
            capacity = value if type(value) is int else None
        except Exception:
            pass
    pinned = False
    if device_type == "cpu" and layout == "strided":
        try:
            pinned = bool(tensor.is_pinned())
        except Exception:
            pass
    try:
        shape = tuple(_dimension(value) for value in tensor.shape)
    except Exception:
        shape = ()
    try:
        strides = tuple(_dimension(value) for value in tensor.stride())
    except Exception:
        strides = ()
    try:
        storage_offset = _dimension(tensor.storage_offset())
    except Exception:
        storage_offset = 0
    try:
        dtype = str(tensor.dtype).removeprefix("torch.")
    except Exception:
        dtype = "unknown"
    try:
        requires_grad = bool(tensor.requires_grad)
    except Exception:
        requires_grad = True
    return TensorMetadata(
        shape=shape,
        strides=strides,
        storage_offset=storage_offset,
        dtype=dtype,
        device_type=device_type,
        device_index=device_index,
        requires_grad=requires_grad,
        layout=layout,
        pinned=pinned,
        is_subclass=not (is_plain_tensor_or_parameter(tensor) or (graph and is_fake_tensor(tensor))),
        storage_capacity_bytes=capacity,
    )



def is_fake_tensor(value):
    from torch._subclasses.fake_tensor import FakeTensor
    return type(value) is FakeTensor


def graph_value(node):
    return node.meta.get("val", node.meta.get("example_value"))


def graph_target(target):
    if isinstance(target, str):
        return target
    if hasattr(target, "_schema"):
        return str(target)
    module = getattr(target, "__module__", "")
    name = getattr(target, "__qualname__", getattr(target, "__name__", type(target).__name__))
    if module == "_operator":
        module = "operator"
    return f"{module}.{name}" if module else name


def graph_mutates(node):
    if node.meta.get('reloc_reason') == 'embedding_max_norm':
        return True
    if node.op == "call_method":
        return str(node.target).endswith("_")
    schema = getattr(node.target, "_schema", None)
    return bool(schema and any(a.alias_info and a.alias_info.is_write for a in schema.arguments))


def graph_nonblocking(node):
    if hasattr(node.target, "_schema"):
        options = dict((k, v) for k, v, _ in bound_schema_arguments(node.target, node.args, node.kwargs))
        return options.get("non_blocking", False) is not False
    if "non_blocking" in node.kwargs:
        return node.kwargs["non_blocking"] is not False
    args = node.args[1:]
    # The pinned Tensor.to overloads put non_blocking after dtype, device+dtype,
    # or other tensor; checking literal booleans avoids interpreting FX values.
    if node.target == "to":
        import torch
        index = 2 if args and isinstance(args[0], (str, torch.device)) else 1
        return len(args) > index and args[index] is not False
    if node.target in {"cuda", "copy_"}:
        return len(args) > 1 and args[1] is not False
    return False


# Pinned view semantics remain authoritative when schemas omit alias metadata
# or real-mode make_fx stores independently allocated fake tensor snapshots.
# In particular, aten._unsafe_view shares storage despite an unannotated return.
_KNOWN_VIEW_TARGETS = frozenset({
    "aten.view.default", "aten._unsafe_view.default", "aten.transpose.int",
    "aten.permute.default", "aten.as_strided.default",
    "aten.squeeze.default", "aten.squeeze.dim", "aten.squeeze.dims",
    "aten.unsqueeze.default",
})


def graph_may_alias_inputs(node):
    """Conservative alias edges using pinned exceptions plus schema contracts."""
    import operator
    if node.target is operator.getitem and fx_kind(node) == 'slice':
        return True
    if graph_target(node.target) in _KNOWN_VIEW_TARGETS:
        return True
    schema = getattr(node.target, "_schema", None)
    if schema is not None and any(result.alias_info for result in schema.returns):
        return True
    return node.op == "call_method" and node.target in {
        "view", "reshape", "transpose", "permute", "detach", "contiguous", "to",
        "squeeze", "unsqueeze", "flatten",
    }


def graph_alias_semantics(node, source, destination):
    # Real-mode make_fx snapshots can have independently allocated fake metadata;
    # schema view guarantees remain authoritative when metadata loses storage IDs.
    target = graph_target(node.target)
    if target in _KNOWN_VIEW_TARGETS:
        return "aliases"
    if tensors_alias(source, destination):
        return "aliases"
    if source.device != destination.device or source.dtype != destination.dtype:
        return "distinct"
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        # An alias annotation permits aliasing; independently snapshotted fake
        # storage cannot disprove it. Unannotated tensor returns are fresh.
        return "unknown" if any(r.alias_info is not None for r in schema.returns) else "distinct"
    if node.op == "call_method" and target == "to" and node.kwargs.get("copy") is True:
        return "distinct"
    return "unknown"


class SymbolicContext:
    """Pinned SymInt conversion; environment identity is part of provenance.

    Only atomic, backed source dimensions introduce symbols. Reading expressions
    and membership of backed_var_to_val never reads a concrete hint or asks Torch
    to install a guard. Other dimensions may reference those source symbols.
    """
    def __init__(self):
        self._symbols = {}
        self.sources = ()
        self.size_nodes = {}

    @classmethod
    def from_tensor(cls, tensor):
        context = cls()
        context.add_tensor(tensor)
        return context

    def add_tensor(self, tensor, operand='source'):
        import sympy
        import torch
        from .symbolic import SymbolSource, UnsupportedSymbolicExpr
        context = self
        sources = list(context.sources)
        for axis, value in enumerate(tensor.shape):
            if type(value) is int:
                continue
            if not isinstance(value, torch.SymInt):
                raise UnsupportedSymbolicExpr('noninteger source dimension')
            node = value.node
            expr, env = node.expr, node.shape_env
            # Dynamo may specialize a SymInt to a literal while tracing a
            # broadcast. expression() records that literal in the descriptor.
            if isinstance(expr, sympy.Integer):
                continue
            if not isinstance(expr, sympy.Symbol) or env is None or expr not in env.backed_var_to_val:
                raise UnsupportedSymbolicExpr('source dimension is not an independent backed symbol')
            key = (env, expr)
            if key in context._symbols:
                index = context._symbols[key]
                source = sources[index]
                if source.operand == operand:
                    sources[index] = SymbolSource(source.name, source.axis, source.equal_axes + (axis,), operand)
            else:
                index = len(sources)
                context._symbols[key] = index
                sources.append(SymbolSource(f's{index}', axis, (), operand))
        context.sources = tuple(sources)
        return context

    def add_pad_sizes(self, node):
        """Bind external dimensions only at a scalar FX input or a size read."""
        import torch
        import sympy
        from .symbolic import Symbol, SymbolSource

        seen = set()

        def visit(arg):
            if arg in seen:
                return
            seen.add(arg)
            value = graph_value(arg)
            if not isinstance(value, torch.SymInt):
                return
            if arg.op != "placeholder" and arg.target is not torch.ops.aten.sym_size.int:
                if fx_kind(arg) == "scalar":
                    for child in arg.all_input_nodes:
                        visit(child)
                return
            env, expr = value.node.shape_env, value.node.expr
            if (env is None or not isinstance(expr, sympy.Symbol)
                    or expr not in env.backed_var_to_val or (env, expr) in self._symbols):
                return
            number = len(self.sources)
            name = f"s{number}"
            self._symbols[env, expr] = number
            self.sources += (SymbolSource(name, len(self.size_nodes), operand="size"),)
            self.size_nodes[arg.name] = Symbol(name)

        for arg in node.all_input_nodes:
            visit(arg)

    def expression(self, value, *, positive=()):
        import sympy
        import torch
        from torch.utils._sympy.functions import FloorDiv as TorchFloorDiv, PythonMod, Mod as TorchMod, Max as TorchMax
        from .symbolic import Const, Symbol, FloorDiv, Mod, UnsupportedSymbolicExpr, add, mul
        from functools import reduce
        if type(value) is int:
            return Const(value)
        if not isinstance(value, torch.SymInt):
            raise UnsupportedSymbolicExpr('expected integer or backed SymInt')
        env = value.node.shape_env

        def convert(expr):
            if isinstance(expr, sympy.Integer):
                return Const(int(expr))
            if isinstance(expr, sympy.Symbol):
                index = self._symbols.get((env, expr))
                if index is None or env is None or expr not in env.backed_var_to_val:
                    raise UnsupportedSymbolicExpr('unbacked or non-source symbol')
                return Symbol(self.sources[index].name)
            if expr.func in (sympy.Max, TorchMax) and len(expr.args) == 2 and sympy.Integer(1) in expr.args:
                other = next(a for a in expr.args if a != sympy.Integer(1))
                converted = convert(other)
                if converted in positive:
                    return converted
                raise UnsupportedSymbolicExpr('Max extent lacks a positive guard')
            if expr.func is sympy.Add:
                return reduce(add, (convert(a) for a in expr.args))
            if expr.func is sympy.Mul:
                return reduce(mul, (convert(a) for a in expr.args))
            if expr.func in (TorchFloorDiv, PythonMod, TorchMod, sympy.Mod):
                lhs, divisor = expr.args
                if not isinstance(divisor, sympy.Integer) or divisor <= 0:
                    raise UnsupportedSymbolicExpr('symbolic or nonpositive divisor')
                kind = FloorDiv if expr.func is TorchFloorDiv else Mod
                return kind(convert(lhs), int(divisor))
            # SymPy combines repeated source dimensions (N*N) into an integer
            # power. Expand that structural abbreviation into the Mul vocabulary.
            if expr.func is sympy.Pow and isinstance(expr.args[1], sympy.Integer) and expr.args[1] >= 0:
                return reduce(mul, (convert(expr.args[0]) for _ in range(int(expr.args[1]))), Const(1))
            raise UnsupportedSymbolicExpr(f'unknown expression function {expr.func}')
        return convert(value.node.expr)

    def tensor_spec(self, tensor, *, require_dense=True, positive_shape=()):
        from .recipe import TensorSpec
        from .symbolic import Const, dense_strides, UnsupportedSymbolicExpr
        shape = tuple(self.expression(d) for d in tensor.shape)
        strides = tuple(self.expression(d, positive=positive_shape) for d in tensor.stride())
        offset = self.expression(tensor.storage_offset())
        if require_dense and (not shape or strides != dense_strides(shape) or offset != Const(0)):
            raise UnsupportedSymbolicExpr('source_layout: expected dense zero-offset tensor')
        return TensorSpec(shape, strides, offset, str(tensor.dtype).removeprefix('torch.'))


def dtype_name(dtype):
    """Canonical frontend dtype name ('float32') for a torch.dtype or its str."""
    return str(dtype).removeprefix("torch.")


def storage_span(tensor):
    """Allocation base, capacity in bytes and the logical byte offset of
    element 0, read from the tensor's untyped storage rather than from
    ``data_ptr()``/``numel()`` (R2, issue #146)."""
    storage = tensor.untyped_storage()
    return (
        int(storage.data_ptr()),
        int(storage.nbytes()),
        int(tensor.storage_offset()) * tensor.element_size(),
    )


def storage_snapshot(tensor):
    """Metadata plus storage identity used to detect a stale prepared request."""
    base, capacity, offset = storage_span(tensor)
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        offset,
        str(tensor.dtype),
        str(tensor.device),
        base,
        capacity,
    )


def cuda_stream_handle(device):
    """The caller's current CUDA stream on `device` as a raw cudaStream_t
    handle (0 is the legacy default stream)."""
    import torch

    return int(torch.cuda.current_stream(torch.device(device)).cuda_stream)


def existing_custom_op(qualname):
    """Return the live ``CustomOpDef`` registered under ``qualname``, or ``None``.

    Pinned internal access: re-registering a custom op replaces its dispatcher
    entry and invalidates ``OpOverload`` objects captured earlier (including FX
    node targets), so module reloads must reuse the existing definition.
    """
    from torch._library.custom_ops import _maybe_get_opdef

    return _maybe_get_opdef(qualname)


def statically_at_least(value, bound):
    """True when ``value >= bound`` is provable from the pinned ShapeEnv without
    installing a guard or reading a hint; False for anything unprovable."""
    import torch

    if type(value) is int:
        return value >= bound
    if isinstance(value, torch.SymInt):
        from torch.fx.experimental.symbolic_shapes import statically_known_true

        try:
            if statically_known_true(value >= bound):
                return True
            # Dynamo records contiguity/reshape decisions as inequality
            # guards (Ne(s // 64, 1), Ne(s // 64, 0)); for a non-negative
            # integer, excluding every value below the bound proves it.
            return bool(statically_known_true(value >= 0)) and all(
                bool(statically_known_true(value != k)) for k in range(bound))
        except Exception:
            return False
    return False


def compile_inductor(graph, example_inputs, options):
    """Version-qualified Inductor boundary, including its AOT inference pass."""
    import torch._inductor

    return torch._inductor.compile(graph, example_inputs, options=options)


def symbolic_capture(function, *inputs):
    """Capture canonical ATen code without real transfers on the pinned wheel."""
    check_version()
    from torch.fx.experimental.proxy_tensor import make_fx
    return make_fx(function, tracing_mode='symbolic')(*inputs)


def quantized_decomposed():
    """The pinned ``quantized_decomposed`` operator namespace (registered by
    ``torch.ao.quantization.fx._decomposed``), or None when the wheel lacks it.

    C4 audit (Torch 2.14.0): ``dequantize_per_tensor`` computes
    ``(q.to(f32) - zero_point) * scale`` and ``dequantize_per_channel`` the
    same per channel; a Python float scale multiplies a f32 tensor as
    fl32(scale), so both are C1's ``affine`` with one rounding (witness bits
    match). ``quantize_per_*`` forms ``1.0 / scale`` in double and converts
    NaN through ``.to(dtype)``: not C1's ``symmetric_rne`` (fl32 reciprocal,
    NaN -> -128), so quantize captures stay excluded.
    """
    try:
        import torch
        import torch.ao.quantization.fx._decomposed  # noqa: F401  (registers the library)

        return torch.ops.quantized_decomposed
    except (ImportError, AttributeError, RuntimeError):
        return None


def quantized_overload(node):
    """The concrete overload a Dynamo ``quantized_decomposed`` packet call
    resolves to, or None when the node is not such a packet call.

    Dynamo records ``OpOverloadPacket`` targets while ``make_fx`` records
    overloads; only the packets of the audited operators are resolved, by the
    same rule the dispatcher applies: the per-tensor operators take the
    ``.tensor`` overload when the scale is a tensor (a graph node) and
    ``.default`` for a Python scalar.
    """
    qd = quantized_decomposed()
    if qd is None or node.op != 'call_function':
        return None
    packets = {
        qd.dequantize_per_tensor: (qd.dequantize_per_tensor.default, qd.dequantize_per_tensor.tensor),
        qd.quantize_per_tensor: (qd.quantize_per_tensor.default, qd.quantize_per_tensor.tensor),
        qd.dequantize_per_channel: (qd.dequantize_per_channel.default, None),
        qd.quantize_per_channel: (qd.quantize_per_channel.default, None),
    }
    overloads = packets.get(node.target)
    if overloads is None:
        return None
    scalar_overload, tensor_overload = overloads
    scale = node.args[1] if len(node.args) > 1 else node.kwargs.get('scale')
    if tensor_overload is not None and hasattr(scale, 'op'):
        return tensor_overload
    return scalar_overload


def _narrow_slice(source, dim, start, length):
    """Prove narrow's range before converting to the clipping slice overload."""
    import torch
    if any(type(v) is not int for v in (dim, start, length)):
        raise ValueError("narrow_argument")
    tensor = graph_value(source)
    if not is_tensor(tensor):
        raise ValueError("metadata_unavailable")
    rank = tensor.dim()
    if not -rank <= dim < rank:
        raise ValueError("unsupported_view_dimension")
    axis = dim % rank
    size = tensor.shape[axis]
    if type(size) is not int:
        raise ValueError("symbolic_window")
    if start < 0:
        start += size
    if start < 0 or length < 0 or start + length > size:
        raise ValueError("narrow_bounds")
    return torch.ops.aten.slice.Tensor, (source, axis, start, start + length, 1), {}


def slice_terms(index, rank):
    """Apply the one optional scalar index last so other axes keep their numbers."""
    keys = index if type(index) is tuple else (index,)
    ellipses = sum(k is Ellipsis for k in keys)
    if ellipses > 1 or len(keys) - ellipses > rank or not keys:
        raise ValueError("unsupported_indexing")
    axis, terms, selected = 0, [], None
    for key in keys:
        if key is Ellipsis:
            axis += rank - len(keys) + 1
            continue
        if type(key) is int:
            if selected is not None:
                raise ValueError("unsupported_indexing")
            selected = (axis, key)
            axis += 1
            continue
        if type(key) is not slice or any(v is not None and type(v) is not int
                                         for v in (key.start, key.stop, key.step)):
            raise ValueError("unsupported_indexing")
        if key.step is not None and key.step <= 0:
            raise ValueError("unsupported_slice_step")
        terms.append((axis, key))
        axis += 1
    if selected is not None:
        terms = [(i, key) for i, key in terms if key != slice(None)]
        terms.append(selected)
    if not terms:
        raise ValueError("unsupported_indexing")
    return tuple(terms)


def _check_selection(tensor, key):
    if not is_tensor(tensor):
        raise ValueError("metadata_unavailable")
    for axis, index in slice_terms(key, tensor.dim()):
        if type(index) is int:
            size = tensor.shape[axis]
            if type(size) is not int:
                raise ValueError("select_symbolic")
            if not -size <= index < size:
                raise ValueError("select_bounds")
            if tensor.dim() == 1:
                raise ValueError("rank_zero")


def _select_call(source, dim, index):
    import operator

    tensor = graph_value(source)
    if not is_tensor(tensor):
        raise ValueError("metadata_unavailable")
    if type(dim) is not int or type(index) is not int:
        raise ValueError("unsupported_indexing")
    if not -tensor.dim() <= dim < tensor.dim():
        raise ValueError("select_bounds")
    key = (slice(None),) * (dim % tensor.dim()) + (index,)
    _check_selection(tensor, key)
    return operator.getitem, (source, key), {}


def fx_kind(node):
    """Closed normalization vocabulary, from the T1 pinned capture inventory
    plus C4's audited typed operators."""
    import operator
    import torch
    aten = torch.ops.aten
    if (node.target is operator.getitem and len(node.args) == 2 and
            hasattr(node.args[0], 'meta') and is_tensor(graph_value(node.args[0]))):
        return 'slice'
    kinds = {
        torch.repeat_interleave: 'interleave', aten.repeat_interleave.self_int: 'interleave',
        aten.repeat_interleave.self_Tensor: 'interleave', aten.repeat_interleave.Tensor: 'interleave',
        aten.repeat.default: 'repeat',
        torch.broadcast_to: 'broadcast', aten.broadcast_to.default: 'broadcast',
        aten.expand.default: 'broadcast', aten.expand_as.default: 'broadcast',
        torch.unbind: 'unbind', aten.unbind.int: 'unbind',
        torch.chunk: 'split', aten.chunk.default: 'split',
        torch.split: 'split', torch.split_with_sizes: 'split',
        aten.split.Tensor: 'split', aten.split.sizes: 'split', aten.split.default: 'split',
        aten.split_with_sizes.default: 'split',
        aten.slice.Tensor: 'slice',
        torch.narrow: 'slice', aten.narrow.default: 'slice', aten.narrow.Tensor: 'slice',
        aten._to_copy.default: 'transfer', aten.to.device: 'transfer',
        aten.to.dtype: 'transfer', aten.to.other: 'transfer',
        aten.permute.default: 'permute', aten.transpose.int: 'transpose',
        torch.select: 'slice', aten.select.int: 'slice',
        aten.t.default: 'transpose', torch.t: 'transpose',
        aten.view.default: 'reshape', aten.reshape.default: 'reshape',
        aten._unsafe_view.default: 'reshape',
        aten.squeeze.default: 'squeeze', aten.squeeze.dim: 'squeeze',
        aten.squeeze.dims: 'squeeze', aten.unsqueeze.default: 'unsqueeze',
        aten.flatten.using_ints: 'flatten',
        torch.stack: 'stack', aten.stack.default: 'stack',
        torch.cat: 'concat', torch.concat: 'concat', torch.concatenate: 'concat',
        aten.cat.default: 'concat', aten.concat.default: 'concat', aten.concatenate.default: 'concat',
        aten.cat.out: 'concat',
        torch.masked_fill: 'masked_fill', aten.masked_fill.Scalar: 'masked_fill',
        aten.masked_fill.Tensor: 'masked_fill', aten.masked_fill.Scalar_out: 'masked_fill',
        aten.masked_fill.Tensor_out: 'masked_fill',
        torch.nn.functional.embedding: 'embedding', torch.embedding: 'embedding',
        aten.embedding.default: 'embedding', aten.embedding.out: 'embedding',
        torch.take_along_dim: 'take_along_dim', aten.take_along_dim.default: 'take_along_dim',
        aten.take_along_dim.out: 'take_along_dim',
        torch.gather: 'gather', aten.gather.default: 'gather', aten.gather.out: 'gather',
        aten.index_select.default: 'index_select', torch.index_select: 'index_select',
        aten.clone.default: 'materialize', aten.contiguous.default: 'materialize',
        aten.constant_pad_nd.default: 'pad', aten.sym_size.int: 'scalar',
        torch.transpose: 'transpose', torch.permute: 'permute',
        torch.reshape: 'reshape', torch.clone: 'materialize',
        torch.squeeze: 'squeeze', torch.unsqueeze: 'unsqueeze', torch.flatten: 'flatten',
        torch.nn.functional.pad: 'pad', torch._C._nn.pad: 'pad',
        operator.floordiv: 'scalar', operator.mul: 'scalar',
        operator.add: 'scalar', operator.sub: 'scalar', operator.mod: 'scalar',
        operator.getitem: 'scalar', getattr: 'scalar',
    }
    qd = quantized_decomposed()
    if qd is not None:
        kinds.update({
            qd.dequantize_per_tensor.default: 'dequantize',
            qd.dequantize_per_tensor.tensor: 'dequantize',
            qd.dequantize_per_channel.default: 'dequantize',
            qd.quantize_per_tensor.default: 'quantize',
            qd.quantize_per_tensor.tensor: 'quantize',
            qd.quantize_per_tensor.tensor2: 'quantize',
            qd.quantize_per_channel.default: 'quantize',
        })
    if node.op == 'call_function':
        target = quantized_overload(node)
        return kinds.get(target if target is not None else node.target)
    if node.op == 'call_method':
        return {'masked_fill': 'masked_fill', 'repeat_interleave': 'interleave', 'repeat': 'repeat', 'expand': 'broadcast', 'expand_as': 'broadcast', 'broadcast_to': 'broadcast',
                'unbind': 'unbind', 'chunk': 'split', 'split': 'split', 'split_with_sizes': 'split',
                'to': 'transfer', 'cpu': 'transfer', 'cuda': 'transfer',
                'half': 'transfer', 'float': 'transfer', 'bfloat16': 'transfer',
                'permute': 'permute', 'transpose': 'transpose', 't': 'transpose', 'view': 'reshape',
                'reshape': 'reshape', 'contiguous': 'materialize', 'select': 'slice',
                'squeeze': 'squeeze', 'unsqueeze': 'unsqueeze', 'flatten': 'flatten',
                'narrow': 'slice', 'index_select': 'index_select', 'gather': 'gather',
                'take_along_dim': 'take_along_dim',
                'size': 'scalar'}.get(node.target)
    return None


def _interleave_call(node, source):
    import torch
    from .symbolic import interleave_shape

    aten = torch.ops.aten.repeat_interleave
    if node.target in (aten.Tensor, aten.self_Tensor):
        raise ValueError('interleave_tensor')
    args, kwargs = list(node.args), dict(node.kwargs)
    if not args:
        args.append(kwargs.pop('input' if 'input' in kwargs else 'self', None))
    if len(args) == 1:
        if 'repeats' not in kwargs:
            raise ValueError('interleave_tensor')
        args.append(kwargs.pop('repeats'))
    if len(args) == 2:
        key = 'axis' if node.target is not aten.self_int and 'axis' in kwargs else 'dim'
        args.append(kwargs.pop(key, None))
    size = kwargs.pop('output_size', None)
    if len(args) != 3 or kwargs:
        raise ValueError('interleave_arguments')
    root, count, axis = args
    if is_tensor(count) or (hasattr(count, 'meta') and is_tensor(graph_value(count))):
        raise ValueError('interleave_tensor')
    # The operation preserves device. Dynamo can retain the output
    # metadata even when the producer is outside our FX vocabulary.
    device_witness = source if is_tensor(source) else graph_value(node)
    if is_tensor(device_witness) and device_witness.device.type == 'cuda':
        raise ValueError('interleave_cuda_source')
    if not is_tensor(source):
        raise ValueError('metadata_unavailable')
    interleave_shape(source.shape, count, axis, source.element_size(), size)
    if axis is not None:
        axis %= source.ndim
    return aten.self_int, (root, count, axis), {'output_size': size}


def _broadcast_call(node, source):
    import torch
    from .symbolic import broadcast_shape

    aten = torch.ops.aten
    args, kwargs = node.args, dict(node.kwargs)
    if not args:
        args = (kwargs.pop('input' if 'input' in kwargs else 'self', None),)
    root, *sizes = args
    if not is_tensor(source):
        raise ValueError('broadcast_source')
    if node.target in ('expand_as', aten.expand_as.default):
        if not sizes:
            sizes = [kwargs.pop('other', None)]
        if len(sizes) != 1 or kwargs or getattr(sizes[0], 'op', None) != 'placeholder':
            raise ValueError('broadcast_witness')
        other = graph_value(sizes[0])
        if not is_tensor(other):
            raise ValueError('broadcast_witness')
        broadcast_shape(source.shape, other.shape, source.element_size())
        return aten.expand_as.default, (root, sizes[0]), {}
    if node.target is aten.expand.default and kwargs.pop('implicit', False) is not False:
        raise ValueError('broadcast_arguments')
    if not sizes:
        sizes = [kwargs.pop('size', None)]
    if len(sizes) == 1 and isinstance(sizes[0], (list, tuple)):
        sizes = sizes[0]
    elif node.target != 'expand':
        raise ValueError('broadcast_arguments')
    if kwargs:
        raise ValueError('broadcast_arguments')
    shape = broadcast_shape(source.shape, sizes, source.element_size())
    return aten.expand.default, (root, list(shape)), {}


def _split_call(node, source):
    import torch
    aten = torch.ops.aten
    chunk = node.target in ('chunk', torch.chunk, aten.chunk.default)
    kwargs = dict(node.kwargs)
    if chunk and node.target is not aten.chunk.default and 'axis' in kwargs and 'dim' not in kwargs:
        kwargs['dim'] = kwargs.pop('axis')
    args = list(node.args)
    if not args:
        args.append(kwargs.pop('input' if 'input' in kwargs else 'self', None))
    if len(args) == 1:
        if chunk:
            key = 'chunks'
        elif node.target is torch.split:
            key = 'split_size_or_sections'
        elif node.target in ('split', aten.split.Tensor, aten.split.sizes):
            key = 'split_size'
        else:
            key = 'split_sizes'
        if key in kwargs:
            args.append(kwargs.pop(key))
    if len(args) == 2:
        args.append(kwargs.pop('dim', 0))
    if len(args) != 3 or kwargs or not is_tensor(source):
        raise ValueError('split_arguments')
    root, sizes, axis = args
    if type(axis) is not int or any(type(d) is not int for d in source.shape):
        raise ValueError('symbolic_chunk' if chunk else 'symbolic_split')
    if not -source.ndim <= axis < source.ndim:
        raise ValueError('split_axis')
    axis %= source.ndim
    extent = source.shape[axis]
    if chunk:
        if type(sizes) is not int:
            raise ValueError('symbolic_chunk')
        # Preserve Torch's error when its signed ceil-division numerator
        # would overflow, even though Python integers can represent it.
        if sizes <= 0 or sizes > sys.maxsize - max(extent - 1, 0):
            raise ValueError('chunk_count')
        if not extent:
            # Torch returns the requested number of empty views.
            raise ValueError('chunk_empty')
        # Chunk chooses a uniform split width. The actual tuple can be
        # shorter than requested, even when extent >= chunks.
        sizes = 1 + (extent - 1) // sizes
    if type(sizes) is int:
        if not chunk and (node.target not in ('split', torch.split, aten.split.Tensor) or sizes <= 0):
            raise ValueError('split_sizes')
        full, tail = divmod(extent, sizes)
        # Bound the number of fake views before expanding a uniform split.
        arity = full + bool(tail)
        if arity > 65536:
            raise ValueError('split_count')
        if chunk:
            captured = graph_value(node)
            if captured is not None and (not isinstance(captured, (list, tuple))
                                         or len(captured) != arity):
                raise ValueError('chunk_arity')
        sizes = [sizes] * full + ([tail] if tail else [])
    elif node.target is aten.split.Tensor and isinstance(sizes, (list, tuple)):
        raise ValueError('split_arguments')
    if not isinstance(sizes, (list, tuple)) or any(type(d) is not int for d in sizes):
        raise ValueError('symbolic_split')
    if not extent or any(d < 0 for d in sizes) or sum(sizes) != extent:
        raise ValueError('split_sizes')
    return aten.split_with_sizes.default, (root, list(sizes), axis), {}


def _embedding_call(node):
    """Normalize F.embedding's IDs-first signature to ATen's table-first order."""
    import torch

    aten = torch.ops.aten
    if node.target is aten.embedding.out or 'out' in node.kwargs:
        raise ValueError('embedding_out')
    functional = node.target is torch.nn.functional.embedding
    names = (('input', 'weight', 'padding_idx', 'max_norm', 'norm_type',
              'scale_grad_by_freq', 'sparse') if functional else
             ('weight', 'indices', 'padding_idx', 'scale_grad_by_freq', 'sparse'))
    if len(node.args) > len(names) or node.kwargs.keys() - set(names[len(node.args):]):
        raise ValueError('embedding_arguments')
    opts = dict(zip(names, node.args))
    opts.update(node.kwargs)
    if opts.get('max_norm') is not None:
        raise ValueError('embedding_max_norm')
    if opts.get('scale_grad_by_freq', False) is not False or opts.get('sparse', False) is not False:
        raise ValueError('embedding_training')
    weight = opts.get('weight')
    index = opts.get('input' if functional else 'indices')
    table = graph_value(weight) if hasattr(weight, 'meta') else None
    ids = graph_value(index) if hasattr(index, 'meta') else None
    if (not is_tensor(table) or table.device.type != 'cpu' or table.ndim != 2
            or table.dtype not in (torch.float16, torch.float32)):
        raise ValueError('embedding_source')
    if (not is_tensor(ids) or ids.device.type != 'cpu' or ids.ndim < 1
            or ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError('embedding_index')
    if any(type(n) is int and not n for n in (*table.shape, *ids.shape)):
        raise ValueError('empty_tensor')
    # Padding affects gradients. F.embedding also checks its range before
    # reading the actual row. Preserve that check even with symbolic shapes.
    padding = opts.get('padding_idx', None if functional else -1)
    if padding is not None or not functional:
        if type(padding) is not int:
            raise ValueError('embedding_padding')
        rows = table.size(0)
        if padding not in (0, -1) and (type(rows) is not int or not -rows <= padding < rows):
            raise ValueError('embedding_padding')
    return aten.embedding.default, (weight, index), {}


def fx_canonical_call(node, source_value):
    """Return a 1:1 canonical call; constants and explicit options are retained.

    Tensor.to's Python overload parser is used only to bind arguments, never to
    execute a tensor operation. The original node remains the fallback authority.
    """
    import torch
    aten = torch.ops.aten
    kind = fx_kind(node)
    if node.target in ('masked_fill_', aten.masked_fill_.Scalar, aten.masked_fill_.Tensor):
        raise ValueError('masked_fill_inplace')
    if kind == 'masked_fill':
        names = ('input' if node.target is torch.masked_fill else 'self', 'mask', 'value')
        if (len(node.args) > 3 or node.kwargs.keys() - set(names[len(node.args):]) or
                node.target in (aten.masked_fill.Tensor, aten.masked_fill.Tensor_out,
                                aten.masked_fill.Scalar_out)):
            raise ValueError('masked_fill_arguments')
        opts = dict(zip(names, node.args))
        opts.update(node.kwargs)
        src, mask, value = (opts.get(name) for name in names)
        if type(value) not in (int, float, bool) or not hasattr(mask, 'meta'):
            raise ValueError('masked_fill_arguments')
        predicate = graph_value(mask)
        if (not is_tensor(source_value) or source_value.device.type != 'cpu' or
                source_value.dtype not in (torch.float16, torch.float32)):
            raise ValueError('masked_fill_source')
        if not is_tensor(predicate) or predicate.dtype != torch.bool or predicate.device.type != 'cpu':
            raise ValueError('masked_fill_mask')
        if (not 0 < predicate.ndim <= source_value.ndim <= 64 or
                any(type(d) is not int or d <= 0 for d in (*source_value.shape, *predicate.shape)) or
                any(m not in (1, d) for m, d in zip(reversed(predicate.shape), reversed(source_value.shape)))):
            raise ValueError('masked_fill_shape')
        return aten.masked_fill.Scalar, (src, mask, value), {}
    if kind == 'embedding':
        return _embedding_call(node)
    if node.target is torch.nn.functional.embedding_bag:
        raise ValueError('embedding_pooling')
    if kind == 'interleave':
        return _interleave_call(node, source_value)
    if kind == 'repeat':
        from .symbolic import repeat_shape

        args, kwargs = node.args, dict(node.kwargs)
        if not args:
            args = (kwargs.pop('self', None),)
        root, *factors = args
        if not is_tensor(source_value):
            raise ValueError('repeat_source')
        if not factors:
            factors = [kwargs.pop('repeats', None)]
        if len(factors) == 1 and isinstance(factors[0], (list, tuple)):
            factors = factors[0]
        elif node.target != 'repeat':
            raise ValueError('repeat_arguments')
        if kwargs:
            raise ValueError('repeat_arguments')
        repeat_shape(source_value.shape, factors, source_value.element_size())
        return aten.repeat.default, (root, list(factors)), {}
    if kind == 'broadcast':
        return _broadcast_call(node, source_value)
    if kind == 'unbind':
        args, kwargs = node.args, dict(node.kwargs)
        if not args:
            args = (kwargs.pop('input' if 'input' in kwargs else 'self', None),)
        if len(args) == 1:
            key = 'axis' if node.target is not aten.unbind.int and 'axis' in kwargs else 'dim'
            args = (*args, kwargs.pop(key, 0))
        if len(args) != 2 or kwargs or not is_tensor(source_value):
            raise ValueError('unbind_arguments')
        root, dim = args
        if type(dim) is not int or any(type(d) is not int for d in source_value.shape):
            raise ValueError('symbolic_unbind')
        if source_value.ndim < 2 or not -source_value.ndim <= dim < source_value.ndim:
            raise ValueError('unbind_axis')
        if not all(source_value.shape):
            raise ValueError('empty_tensor')
        if source_value.size(dim) > 65536:
            raise ValueError('unbind_count')
        captured = graph_value(node)
        if captured is not None and (not isinstance(captured, (tuple, list))
                                     or len(captured) != source_value.size(dim)):
            raise ValueError('unbind_count')
        return aten.unbind.int, (root, dim % source_value.ndim), {}
    if kind == 'split':
        return _split_call(node, source_value)
    if kind == 'slice' and node.target in ('select', torch.select, aten.select.int):
        args, kwargs = node.args, dict(node.kwargs)
        if not args:
            key = 'self' if 'self' in kwargs else 'input'
            if key not in kwargs:
                raise ValueError('metadata_unavailable')
            args = (kwargs.pop(key),)
        return _select_call(*args, **kwargs)
    if kind is None:
        raise ValueError('unrecognized_fx_target')
    if node.target is aten.narrow.Tensor:
        raise ValueError('narrow_argument')
    if kind == 'slice' and node.target in ('narrow', torch.narrow, aten.narrow.default):
        args, kwargs = node.args, dict(node.kwargs)
        if not args:
            key = 'self' if 'self' in kwargs else 'input'
            if key not in kwargs:
                raise ValueError('metadata_unavailable')
            args = (kwargs.pop(key),)
        return _narrow_slice(*args, **kwargs)
    if kind == 'slice' and node.target is not aten.slice.Tensor:
        _check_selection(source_value, node.args[1])
        return node.target, node.args, dict(node.kwargs)
    if node.target in (aten.t.default, torch.t) or (node.op == 'call_method' and node.target == 't'):
        # Tensor.t() is transpose(0, 1) for rank 2 (and rank 0/1 identity,
        # which the rank check in the recipe rejects conservatively).
        args = node.args or (node.kwargs.get('self') or node.kwargs.get('input'),)
        if not args or args[0] is None:
            raise ValueError('unrecognized_fx_target')
        return aten.transpose.int, (args[0], 0, 1), {}
    overload = quantized_overload(node)
    if overload is not None:
        return overload, node.args, dict(node.kwargs)
    if kind == 'concat':
        kwargs = dict(node.kwargs)
        if 'out' in kwargs or node.target is aten.cat.out:
            raise ValueError('concat_out')
        if 'axis' in kwargs and node.target in (torch.cat, torch.concat, torch.concatenate):
            if 'dim' in kwargs:
                raise ValueError('concat_axis')
            kwargs['dim'] = kwargs.pop('axis')
        return aten.cat.default, node.args, kwargs
    if kind == 'stack':
        if 'out' in node.kwargs:
            raise ValueError('unrecognized_fx_target')
        return aten.stack.default, node.args, dict(node.kwargs)
    if kind == 'take_along_dim':
        args, kwargs = list(node.args), dict(node.kwargs)
        if 'out' in kwargs or node.target is aten.take_along_dim.out:
            raise ValueError('take_along_dim_out')
        if not args:
            args.append(kwargs.pop('input' if 'input' in kwargs else 'self', None))
        if len(args) == 1:
            args.append(kwargs.pop('indices', None))
        if len(args) == 2:
            key = 'axis' if node.target is not aten.take_along_dim.default and 'axis' in kwargs else 'dim'
            args.append(kwargs.pop(key, None))
        if len(args) != 3 or kwargs or not is_tensor(source_value):
            raise ValueError('take_along_dim_arguments')
        root, index, dim = args
        if dim is None:
            raise ValueError('take_along_dim_flatten')
        ids = graph_value(index) if hasattr(index, 'meta') else None
        if not is_tensor(ids) or ids.dtype != torch.int64:
            raise ValueError('take_along_dim_index')
        if source_value.ndim != 2 or ids.ndim != 2:
            raise ValueError('take_along_dim_rank')
        if type(dim) is not int or not -2 <= dim < 2:
            raise ValueError('take_along_dim_axis')
        axis = dim % 2
        if any(type(n) is int and not n for n in (*source_value.shape, *ids.shape)):
            raise ValueError('empty_tensor')
        src, idx = source_value.size(1-axis), ids.size(1-axis)
        if type(src) is int and type(idx) is int and src != idx and src != 1 and idx != 1:
            raise ValueError('take_along_dim_shape')
        return aten.take_along_dim.default, (root, index, axis), {}
    if kind == 'gather':
        args, kwargs = list(node.args), dict(node.kwargs)
        if 'out' in kwargs or node.target is aten.gather.out:
            raise ValueError('gather_out')
        if kwargs.pop('sparse_grad', False) is not False:
            raise ValueError('gather_sparse_grad')
        if not args:
            args.append(kwargs.pop('input' if 'input' in kwargs else 'self', None))
        if len(args) == 1:
            key = 'axis' if node.target is not aten.gather.default and 'axis' in kwargs else 'dim'
            args.append(kwargs.pop(key, None))
        if len(args) == 2:
            args.append(kwargs.pop('index', None))
        if len(args) != 3 or kwargs or not is_tensor(source_value):
            raise ValueError('gather_arguments')
        root, dim, index = args
        ids = graph_value(index) if hasattr(index, 'meta') else None
        if not is_tensor(ids) or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError('gather_index')
        if source_value.ndim != 2 or ids.ndim != 2:
            raise ValueError('gather_rank')
        if type(dim) is not int or not -2 <= dim < 2:
            raise ValueError('gather_axis')
        axis = dim % 2
        if any(type(n) is int and not n for n in (*source_value.shape, *ids.shape)):
            raise ValueError('empty_tensor')
        available, requested = source_value.size(1-axis), ids.size(1-axis)
        if type(available) is int and type(requested) is int and requested > available:
            raise ValueError('gather_shape')
        return aten.gather.default, (root, axis, index), {}
    if kind == 'index_select':
        args, kwargs = node.args, dict(node.kwargs)
        if 'out' in kwargs:
            raise ValueError('unrecognized_fx_target')
        if not args:
            key = 'self' if 'self' in kwargs else 'input'
            if key not in kwargs:
                raise ValueError('unrecognized_fx_target')
            args = (kwargs.pop(key),)
        return aten.index_select.default, args, kwargs
    if kind in {'squeeze', 'unsqueeze', 'flatten'}:
        args, kwargs = node.args, dict(node.kwargs)
        if not args:
            key = 'self' if 'self' in kwargs else 'input'
            if key not in kwargs:
                raise ValueError('unrecognized_fx_target')
            args = (kwargs.pop(key),)
        if hasattr(node.target, '_schema'):
            return node.target, args, kwargs
        if kind == 'squeeze':
            if len(args) == 1 and 'dim' not in kwargs:
                target = aten.squeeze.default
            else:
                dim = args[1] if len(args) > 1 else kwargs['dim']
                if type(dim) is int:
                    target = aten.squeeze.dim
                elif isinstance(dim, (tuple, list)):
                    target = aten.squeeze.dims
                else:
                    raise ValueError('unsupported_view_dimension')
        else:
            target = aten.unsqueeze.default if kind == 'unsqueeze' else aten.flatten.using_ints
        return target, args, kwargs
    if node.op == 'call_function' and hasattr(node.target, '_schema'):
        return node.target, node.args, dict(node.kwargs)
    args, kwargs = node.args, dict(node.kwargs)
    if not args and 'input' in kwargs:
        args = (kwargs.pop('input'),)
    if not args:
        raise ValueError('unrecognized_fx_target')
    source = args[0]
    if kind == 'transfer':
        if source_value is None:
            raise ValueError('metadata_unavailable')
        methods = {'half': torch.float16, 'float': torch.float32, 'bfloat16': torch.bfloat16}
        if node.target in methods:
            if len(args) != 1 or kwargs.keys() - {'memory_format'}:
                raise ValueError('unrecognized_fx_target')
            return aten.to.dtype, (source, methods[node.target]), kwargs
        if node.target == 'to':
            to_args = args[1:]
            copy = kwargs.get('copy', False)
            copy_index = 3 if to_args and isinstance(to_args[0], (str, torch.device)) else 2
            if len(to_args) > copy_index:
                if len(to_args) != copy_index + 1 or 'copy' in kwargs:
                    raise ValueError('unrecognized_fx_target')
                copy = to_args[-1]
                to_args = to_args[:-1]
            if type(copy) is not bool:
                raise ValueError('unrecognized_fx_target')
            device, dtype, nonblocking, memory_format = torch._C._nn._parse_to(*to_args, **{k: v for k, v in kwargs.items() if k != 'copy'})
            device = source_value.device if device is None else device
            dtype = source_value.dtype if dtype is None else dtype
            return aten.to.device, (source, device, dtype), {
                'non_blocking': nonblocking, 'copy': copy,
                'memory_format': memory_format}
        if node.target == 'cpu':
            if args[1:]:
                kwargs['memory_format'] = args[1]
            return aten.to.device, (source, torch.device('cpu'), source_value.dtype), kwargs
        device = args[1] if len(args) > 1 else kwargs.pop('device', None)
        if device is None:
            device = torch.device('cuda')
        elif type(device) is int:
            device = torch.device('cuda', device)
        else:
            device = torch.device(device)
        if len(args) > 2:
            kwargs['non_blocking'] = args[2]
        if len(args) > 3:
            kwargs['memory_format'] = args[3]
        return aten.to.device, (source, device, source_value.dtype), kwargs
    if kind in ('permute', 'reshape'):
        key = 'dims' if kind == 'permute' else ('size' if node.target == 'view' else 'shape')
        values = args[1:]
        if not values:
            values = kwargs.pop(key)
        elif len(values) == 1 and isinstance(values[0], (tuple, list)):
            values = values[0]
        target = aten.permute.default if kind == 'permute' else (
            aten.view.default if node.target == 'view' else aten.reshape.default)
        return target, (source, values), kwargs
    if kind == 'transpose':
        return aten.transpose.int, args, kwargs
    if kind == 'materialize':
        target = aten.contiguous.default if node.target == 'contiguous' else aten.clone.default
        if len(args) > 1:
            kwargs['memory_format'] = args[1]
        return target, (source,), kwargs
    if kind == 'pad':
        pad = args[1] if len(args) > 1 else kwargs.pop('pad')
        mode = args[2] if len(args) > 2 else kwargs.pop('mode', 'constant')
        value = args[3] if len(args) > 3 else kwargs.pop('value', None)
        if mode != 'constant':
            raise ValueError('unsupported_padding')
        return aten.constant_pad_nd.default, (source, pad, 0 if value is None else value), kwargs
    if node.op == 'call_method' and node.target == 'size' and len(args) == 2:
        return aten.sym_size.int, args, kwargs
    if node.op == 'call_method':
        raise ValueError('unrecognized_fx_target')
    return node.target, args, kwargs


def fx_validate_scalar(target, args):
    """Reject Python numeric overloads without evaluating symbolic arithmetic."""
    import operator
    import torch
    if target is getattr:
        if len(args) != 2 or args[1] != 'shape' or not is_fake_tensor(args[0]):
            raise ValueError('unrecognized_fx_target')
    if target is operator.getitem:
        if is_fake_tensor(args[0]):
            slice_terms(args[1], args[0].dim())
            return
        if type(args[0]) not in (tuple, list, torch.Size) or type(args[1]) is not int:
            raise ValueError('unrecognized_fx_target')
    if target in (operator.add, operator.sub, operator.mul, operator.floordiv, operator.mod):
        if any(type(value) not in (int, torch.SymInt) for value in args):
            raise ValueError('unrecognized_fx_target')


def fx_fake_call(target, args, kwargs):
    """Evaluate only audited pure calls; bypass CPU-wheel Tensor.to CUDA checks."""
    import torch
    aten = torch.ops.aten
    fx_validate_scalar(target, args)
    if target in (aten.to.device, aten.to.dtype, aten.to.other):
        options = {k: v for k, v, _ in bound_schema_arguments(target, args, kwargs)}
        source = args[0]
        other = options.get('other')
        dtype = other.dtype if other is not None else options.get('dtype', source.dtype)
        device = other.device if other is not None else options.get('device', source.device)
        memory_format = options.get('memory_format')
        if device == source.device and dtype == source.dtype and not options.get('copy', False) and memory_format in (None, torch.preserve_format):
            return source
        return aten._to_copy.default(source, device=device, dtype=dtype,
                                     non_blocking=options.get('non_blocking', False),
                                     memory_format=memory_format)
    return target(*args, **kwargs)
