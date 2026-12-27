"""Immutable relocation descriptions, independent of Torch and compiler plans.

Layout operations (transpose, reshape, pad) describe the R1 layout-only
artifact (wire v0, manifest schema 1). Typed value transforms (cast,
quantize, dequantize; C1 semantics in docs/reloc-typed-semantics.md) make a
recipe *typed*: it compiles through ``sym-reloc-export --typed`` into a wire
v1 typed plan with a schema-2 manifest (C3, issue #143). Stage parameters
are exact bit patterns (``InlineParam``) or runtime bindings declared by
name, dtype and extents (``BindingParam``); a recipe never holds a pointer.
Indexed recipes use wire v2, with the physical source and a separate
index operand descriptor. Index values are supplied at binding, never cached.
Stack and concat recipes reuse ordered wire-v3 windows. Schema 5 describes
leading stack offsets and schema 6 describes per-row concat prefixes.
Schema 7 records byte offsets for writes into an initial destination.
"""
from dataclasses import dataclass, field
from .storage import ELEMENT_BYTES
from .symbolic import DimensionSource, Expr, contract_sources

_TENSOR_DTYPES = {'float32': 32, 'float16': 16, 'bfloat16': 16, 'int8': 8}
_PARAM_DTYPES = {**_TENSOR_DTYPES, 'int32': 32}
_CAST_POLICIES = ('ieee_rne', 'exact')
_QUANT_POLICIES = ('symmetric_rne', 'affine')


@dataclass(frozen=True)
class TensorSpec:
    # Concrete descriptors passed to bind_recipe contain Python ints.
    shape: tuple[Expr | int, ...]
    strides: tuple[Expr | int, ...]
    offset: Expr | int
    dtype: str


@dataclass(frozen=True)
class AsyncH2DRecipe:
    """Direct upload. Live pinning and ownership are checked at submission."""
    shape: tuple[int, ...]
    dtype: str
    kind = 'async_h2d'
    direction = 'h2d'

    def __post_init__(self):
        from math import prod
        if (self.dtype not in _TENSOR_DTYPES or not 1 <= len(self.shape) <= 64
                or any(type(n) is not int or n <= 0 for n in self.shape)
                or prod(self.shape) * ELEMENT_BYTES[self.dtype] >= 2**63):
            raise ValueError('invalid static upload')


@dataclass(frozen=True)
class D2HByteRecipe:
    """Exact FP16 widening, unit clamp, scale, ties-to-even and byte conversion."""
    shape: tuple[int, ...]
    scale: int
    original_cut: int
    kind = 'd2h_bytes'
    direction = 'd2h'

    def __post_init__(self):
        from math import prod
        if (not 1 <= len(self.shape) <= 64 or any(type(n) is not int or n < 1 for n in self.shape)
                or prod(self.shape) >= 2**61 or type(self.scale) is not int or not 1 <= self.scale <= 255
                or type(self.original_cut) is not int or not 0 <= self.original_cut <= 5):
            raise ValueError('invalid static D2H byte conversion')


@dataclass(frozen=True)
class MaskedFillRecipe:
    """Static host predicate. Only the scalar is constant across executions."""
    source: TensorSpec
    mask_shape: tuple[int, ...]
    fill_bits: int
    kind = 'masked_fill'
    direction = 'h2d'

    @property
    def mask_strides(self):
        strides = [0] * len(self.source.shape)
        stride = 1
        for i, size in enumerate(reversed(self.mask_shape), 1):
            if size != 1:
                strides[-i] = stride
            stride *= size
        return tuple(strides)


@dataclass(frozen=True)
class ShapeGuard:
    predicate: str
    lhs: Expr | int
    rhs: Expr | int

    def __post_init__(self):
        if self.predicate not in ('eq', 'le', 'lt'):
            raise ValueError('expected eq, le or lt guard predicate')


@dataclass(frozen=True)
class BindingContract:
    """Ordered tensor arguments and fresh, separately allocated results.

    Strides and storage offsets count elements. A bare symbol in an input
    dimension binds its value. Every other occurrence is an equality check.
    """
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    guards: tuple[ShapeGuard, ...] = ()
    sources: tuple[DimensionSource, ...] = field(init=False, compare=False)

    def __post_init__(self):
        if not self.inputs or not self.outputs:
            raise ValueError('expected at least one input and one output')
        for spec in (*self.inputs, *self.outputs):
            if not spec.shape or len(spec.strides) != len(spec.shape):
                raise ValueError('expected one stride per axis and positive rank')
            if spec.dtype not in ELEMENT_BYTES:
                raise ValueError('unsupported binding dtype')
        object.__setattr__(self, 'sources', contract_sources(self))


@dataclass(frozen=True)
class Window:
    """Normalized positive-step selection in current logical coordinates."""
    axis: int
    start: int
    count: int
    step: int

    def __post_init__(self):
        values = (self.axis, self.start, self.count, self.step)
        if (any(type(n) is not int or not 0 <= n < 2**63 for n in values)
                or not self.count or not self.step):
            raise ValueError("expected a normalized nonempty positive-step window")


@dataclass(frozen=True)
class Transpose:
    perm: tuple[int, ...]


@dataclass(frozen=True)
class Reshape:
    shape: tuple[Expr, ...]


@dataclass(frozen=True)
class IndexSelect:
    """Dimension-0 selection using a separate runtime index operand."""
    kind = "index_select"
    indices: TensorSpec
    axis: int = 0

    def __post_init__(self):
        if type(self.axis) is not int or self.axis != 0 or len(self.indices.shape) != 1 or self.indices.dtype not in ('int32', 'int64'):
            raise ValueError('index_select requires axis 0 and an int32/int64 vector')


@dataclass(frozen=True)
class Gather:
    """One live index per output coordinate, without broadcasting."""
    kind = "gather"
    indices: TensorSpec
    axis: int

    def __post_init__(self):
        if (type(self.axis) is not int or self.axis not in (0, 1)
                or len(self.indices.shape) != 2 or self.indices.dtype not in ('int32', 'int64')):
            raise ValueError('gather requires axis 0 or 1 and an int32/int64 matrix')


@dataclass(frozen=True)
class TakeAlongDim:
    """Explicit-axis selection with singleton broadcasting and wrapped indices."""
    kind = "take_along_dim"
    indices: TensorSpec
    axis: int

    def __post_init__(self):
        if (type(self.axis) is not int or self.axis not in (0, 1)
                or len(self.indices.shape) != 2 or self.indices.dtype != 'int64'):
            raise ValueError('take_along_dim requires axis 0 or 1 and an int64 matrix')


@dataclass(frozen=True)
class Embedding:
    """Select complete table rows and preserve all leading ID dimensions."""
    kind = "embedding"
    indices: TensorSpec
    axis: int = 0

    def __post_init__(self):
        if (type(self.axis) is not int or self.axis != 0 or not self.indices.shape
                or self.indices.dtype not in ('int32', 'int64')):
            raise ValueError('embedding requires axis 0 and positive-rank int32/int64 IDs')


INDEXED_OPERATIONS = (IndexSelect, Gather, TakeAlongDim, Embedding)
INDEXED_BY_KIND = {cls.kind: cls for cls in INDEXED_OPERATIONS}


@dataclass(frozen=True)
class Fill:
    dtype: str
    bits: int

    def __post_init__(self):
        width = _TENSOR_DTYPES.get(self.dtype)
        if width is None or type(self.bits) is not int or not 0 <= self.bits < 1 << width:
            raise ValueError('invalid fill dtype or bit pattern')


@dataclass(frozen=True)
class Pad:
    axis: int
    lo: Expr
    hi: Expr
    fill: Fill


@dataclass(frozen=True)
class InlineParam:
    """A constant stage parameter: exact bit patterns, per tensor (shape ``()``)
    or per channel (shape ``(channels,)``)."""
    dtype: str
    shape: tuple[int, ...]
    bits: tuple[int, ...]

    def __post_init__(self):
        width = _PARAM_DTYPES.get(self.dtype)
        if (width is None or type(self.shape) is not tuple or len(self.shape) > 1
                or any(type(d) is not int or d <= 0 for d in self.shape)):
            raise ValueError('invalid parameter dtype or shape')
        count = 1
        for d in self.shape:
            count *= d
        if (type(self.bits) is not tuple or len(self.bits) != count
                or any(type(b) is not int or not 0 <= b < 1 << width for b in self.bits)):
            raise ValueError('invalid parameter bit patterns')


@dataclass(frozen=True)
class BindingParam:
    """A runtime stage parameter, supplied by name at bind time with this dtype
    and these (symbolic) extents; rank 0 per tensor, rank 1 per channel."""
    name: str
    dtype: str
    extents: tuple[Expr, ...]

    def __post_init__(self):
        if (type(self.name) is not str or not self.name or self.dtype not in _PARAM_DTYPES
                or type(self.extents) is not tuple or len(self.extents) > 1):
            raise ValueError('invalid parameter binding')


@dataclass(frozen=True)
class Cast:
    """Element-wise conversion to ``dtype`` under a C1 policy."""
    dtype: str
    policy: str

    def __post_init__(self):
        if self.dtype not in _TENSOR_DTYPES or self.policy not in _CAST_POLICIES:
            raise ValueError('invalid cast dtype or policy')


def _check_quant(op):
    if op.dtype not in _TENSOR_DTYPES or op.policy not in _QUANT_POLICIES:
        raise ValueError('invalid quantization dtype or policy')
    if not isinstance(op.scale, (InlineParam, BindingParam)):
        raise ValueError('quantization scale must be an InlineParam or BindingParam')
    if op.zero_point is not None and not isinstance(op.zero_point, (InlineParam, BindingParam)):
        raise ValueError('quantization zero point must be an InlineParam, BindingParam or None')
    if op.axis is not None and (type(op.axis) is not int or op.axis < 0):
        raise ValueError('quantization axis must be None (per tensor) or a non-negative int')


@dataclass(frozen=True)
class Quantize:
    """Real to integer under a C1 policy; ``axis`` None means per tensor."""
    dtype: str
    scale: InlineParam | BindingParam
    zero_point: InlineParam | BindingParam | None
    axis: int | None
    policy: str

    def __post_init__(self):
        _check_quant(self)


@dataclass(frozen=True)
class Dequantize:
    """Integer to real under a C1 policy; ``axis`` None means per tensor."""
    dtype: str
    scale: InlineParam | BindingParam
    zero_point: InlineParam | BindingParam | None
    axis: int | None
    policy: str

    def __post_init__(self):
        _check_quant(self)


TYPED_OPERATIONS = (Cast, Quantize, Dequantize)
LAYOUT_OPERATIONS = (Transpose, Reshape, Pad, Window)


@dataclass(frozen=True)
class BroadcastRecipe:
    """A compact H2D followed by a fresh dense expansion on the destination."""
    source: TensorSpec
    shape: tuple[int, ...]
    scalar: bool = False
    direction = "h2d"
    kind = "broadcast"


@dataclass(frozen=True)
class RepeatRecipe:
    """A compact H2D followed by a periodic read into fresh dense storage."""
    source: TensorSpec
    factors: tuple[int, ...]
    scalar: bool = False
    direction = "h2d"
    kind = "repeat"

    @property
    def shape(self):
        from .symbolic import repeat_shape
        return repeat_shape(tuple(d.value for d in self.source.shape), self.factors,
                            _TENSOR_DTYPES[self.source.dtype] // 8)


@dataclass(frozen=True)
class InterleaveRecipe:
    """Copy each element consecutively along an axis or in flattened order."""
    source: TensorSpec
    count: int
    axis: int | None
    scalar: bool = False
    direction = "h2d"
    kind = "interleave"

    @property
    def shape(self):
        from .symbolic import interleave_shape
        return interleave_shape(tuple(d.value for d in self.source.shape), self.count,
                                self.axis, _TENSOR_DTYPES[self.source.dtype] // 8)


RepeatedReadRecipe = BroadcastRecipe | RepeatRecipe | InterleaveRecipe


@dataclass(frozen=True)
class UnbindRecipe:
    """Views of one packed H2D result, after an optional permutation."""
    source: TensorSpec
    order: tuple[int, ...]
    axis: int
    direction = "h2d"

    @property
    def view_shape(self):
        return tuple(self.source.shape[d] for i, d in enumerate(self.order) if i != self.axis)

    @property
    def count(self):
        return self.source.shape[self.order[self.axis]].value


@dataclass(frozen=True)
class SplitRecipe:
    """One static source and one fresh output per selected transfer."""
    source: TensorSpec
    axis: int
    sizes: tuple[int, ...]
    pieces: tuple[int, ...]
    drop_axis: bool = False
    direction = "h2d"

    @property
    def destinations(self):
        from .symbolic import Const, dense_strides
        result = []
        for piece in self.pieces:
            shape = list(self.source.shape)
            if self.drop_axis:
                del shape[self.axis]
            else:
                shape[self.axis] = Const(self.sizes[piece])
            result.append(TensorSpec(tuple(shape), dense_strides(tuple(shape)), Const(0), self.source.dtype))
        return tuple(result)

    @property
    def contract(self):
        return BindingContract((self.source,), self.destinations)


@dataclass(frozen=True)
class PlacementRecipe:
    """Ordered H2D inputs and one fresh dense destination."""
    slots: tuple["Recipe", ...]
    destination: TensorSpec
    direction = "h2d"

    @property
    def contract(self):
        return BindingContract(tuple(slot.source for slot in self.slots), (self.destination,))


@dataclass(frozen=True)
class StackRecipe(PlacementRecipe):
    """A static leading batch of independently padded slots."""


@dataclass(frozen=True)
class ConcatRecipe(PlacementRecipe):
    """A static concatenation along one normalized axis."""
    axis: int


@dataclass(frozen=True)
class CopyRecipe(PlacementRecipe):
    """Slot zero is the initial destination. Remaining slots are CPU reads."""
    origins: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class Recipe:
    source: TensorSpec
    operations: tuple[Transpose | Reshape | Pad | Cast | Quantize | Dequantize | IndexSelect | Gather | TakeAlongDim | Embedding | Window, ...]
    destination: TensorSpec
    direction: str
    # Named dimensions supplied by the graph, without an additional data read.
    size_inputs: tuple[str, ...] = ()

    @property
    def contract(self):
        indices = tuple(op.indices for op in self.operations if isinstance(op, INDEXED_OPERATIONS))
        if self.size_inputs:
            from .symbolic import Const, Symbol, dense_strides
            shape = tuple(Symbol(name) for name in self.size_inputs)
            if indices or len(set(shape)) != len(shape) or set(shape).intersection(self.source.shape):
                raise ValueError("expected independent size inputs")
            sizes = TensorSpec(shape, dense_strides(shape), Const(0), "int64")
            return BindingContract((self.source, sizes), (self.destination,))
        return BindingContract((self.source, *indices), (self.destination,))

    @property
    def canonical_identity(self):
        """Hashable identity; construct expressions with canonical source symbols."""
        identity = self.source, self.operations, self.destination, self.direction
        return (*identity, self.size_inputs) if self.size_inputs else identity

    @property
    def typed(self):
        """True when the chain holds a value transform: the artifact is a
        wire v1 typed plan (schema 2) instead of a layout-only v0 plan."""
        return any(isinstance(op, TYPED_OPERATIONS) for op in self.operations)

    @property
    def indexed(self):
        return any(isinstance(op, INDEXED_OPERATIONS) for op in self.operations)

    @property
    def windowed(self):
        return any(isinstance(op, Window) for op in self.operations)

    @property
    def parameter_bindings(self):
        """Runtime parameters in first-declaration order, one per name."""
        seen = []
        for op in self.operations:
            for param in (getattr(op, 'scale', None), getattr(op, 'zero_point', None)):
                if isinstance(param, BindingParam) and all(p.name != param.name for p in seen):
                    seen.append(param)
        return tuple(seen)
