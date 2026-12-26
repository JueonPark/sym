"""Torch-free integer expressions, source provenance, and binding guards."""
from dataclasses import dataclass
from functools import reduce


def interleave_shape(source, count, axis, element_size, output_size=None):
    """Resolve the consecutive-copy extent before evaluating fake tensors."""
    from math import prod

    if (any(type(n) is not int for n in source) or type(count) is not int
            or (axis is not None and type(axis) is not int)
            or (output_size is not None and type(output_size) is not int)):
        raise ValueError('symbolic_interleave')
    if count < 0:
        raise ValueError('interleave_count')
    if not count or 0 in source:
        raise ValueError('empty_tensor')
    if axis is None:
        shape, index = [prod(source)], 0
    else:
        if not -len(source) <= axis < len(source):
            raise ValueError('interleave_axis')
        shape, index = list(source), axis
    if len(source) > 64 or len(shape) >= 64:
        raise ValueError('interleave_rank')
    shape[index] = _i64(shape[index] * count)
    _i64(prod(shape) * element_size)
    if output_size is not None and output_size != shape[index]:
        raise ValueError('interleave_output_size')
    return tuple(shape)


def repeat_shape(source, factors, element_size):
    """Validate the dense size and rank of the split tile axes before tracing."""
    if any(type(n) is not int for n in (*source, *factors)):
        raise ValueError('symbolic_repeat')
    if len(factors) < len(source) or not 1 <= len(factors) <= 64:
        raise ValueError('repeat_rank')
    if any(f < 0 for f in factors):
        raise ValueError('repeat_factor')
    if 0 in source or 0 in factors:
        raise ValueError('empty_tensor')
    padded = (1,) * (len(factors) - len(source)) + tuple(source)
    shape = []
    rank = len(factors)
    size = element_size
    for n, factor in zip(padded, factors):
        extent = _i64(n * factor)
        size = _i64(size * extent)
        rank += n > 1 and factor > 1
        shape.append(extent)
    if rank > 64:
        raise ValueError('repeat_rank')
    return tuple(shape)


def broadcast_shape(source, requested, element_size):
    """Resolve -1 only on existing axes and bound the dense allocation."""
    if any(type(n) is not int for n in (*source, *requested)):
        raise ValueError('symbolic_broadcast')
    leading = len(requested) - len(source)
    if leading < 0 or not 1 <= len(requested) <= 64:
        raise ValueError('broadcast_rank')
    result = []
    size = element_size
    for i, m in enumerate(requested):
        n = 1 if i < leading else source[i - leading]
        if m == -1 and i >= leading:
            m = n
        if not n or not m:
            raise ValueError('empty_tensor')
        if m < 0 or n not in (1, m):
            raise ValueError('broadcast_shape')
        size = _i64(size * m)
        result.append(m)
    return tuple(result)


class UnsupportedSymbolicExpr(ValueError):
    reason = 'unsupported_symbolic_expr'

    def __init__(self, detail):
        super().__init__(f'{self.reason}: {detail}')


class GuardError(ValueError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def _i64(value):
    if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
        raise GuardError('integer_overflow')
    return value


@dataclass(frozen=True)
class Expr:
    def evaluate(self, bindings, *, checked=False):
        def ev(e):
            match e:
                case Const(value):
                    result = value
                case Symbol(name):
                    result = bindings[name]
                    if type(result) is not int:
                        raise GuardError('noninteger_binding')
                case Add(lhs, rhs):
                    result = ev(lhs) + ev(rhs)
                case Mul(lhs, rhs):
                    result = ev(lhs) * ev(rhs)
                case FloorDiv(lhs, divisor):
                    result = ev(lhs) // (_i64(divisor) if checked else divisor)
                case Mod(lhs, divisor):
                    result = ev(lhs) % (_i64(divisor) if checked else divisor)
                case _:
                    raise UnsupportedSymbolicExpr('unknown expression')
            return _i64(result) if checked else result
        return ev(self)


@dataclass(frozen=True)
class Const(Expr):
    value: int

    def __post_init__(self):
        if type(self.value) is not int:
            raise UnsupportedSymbolicExpr('constant must be an integer')


@dataclass(frozen=True)
class Symbol(Expr):
    name: str

    def __post_init__(self):
        if not self.name.isidentifier() or not self.name.isascii():
            raise UnsupportedSymbolicExpr('invalid symbol name')


@dataclass(frozen=True)
class Add(Expr):
    lhs: Expr
    rhs: Expr


@dataclass(frozen=True)
class Mul(Expr):
    lhs: Expr
    rhs: Expr


@dataclass(frozen=True)
class FloorDiv(Expr):
    lhs: Expr
    divisor: int

    def __post_init__(self):
        if type(self.divisor) is not int or self.divisor <= 0:
            raise UnsupportedSymbolicExpr('divisor must be a positive constant')


@dataclass(frozen=True)
class Mod(Expr):
    lhs: Expr
    divisor: int

    def __post_init__(self):
        if type(self.divisor) is not int or self.divisor <= 0:
            raise UnsupportedSymbolicExpr('divisor must be a positive constant')


@dataclass(frozen=True)
class SymbolSource:
    name: str
    axis: int
    equal_axes: tuple[int, ...] = ()
    operand: str = 'source'


def expression(value):
    if isinstance(value, Expr):
        return value
    if type(value) is int:
        return Const(value)
    raise UnsupportedSymbolicExpr('expected an expression or integer')


def symbol_sources(shape):
    """Recover portable provenance from atomic recipe source dimensions."""
    sources, indices = [], {}
    for axis, value in enumerate(shape):
        match expression(value):
            case Const(_):
                continue
            case Symbol(name):
                if name in indices:
                    index = indices[name]
                    old = sources[index]
                    sources[index] = SymbolSource(name, old.axis, old.equal_axes + (axis,))
                else:
                    indices[name] = len(sources)
                    sources.append(SymbolSource(name, axis))
            case _:
                raise UnsupportedSymbolicExpr('source dimension is not an independent symbol')
    return tuple(sources)


def _commutative(kind, lhs, rhs):
    # Flatten and order by canonical frontend names, never capture symbol names.
    terms = []
    constant = 0 if kind is Add else 1

    def collect(value):
        nonlocal constant
        value = expression(value)
        if isinstance(value, kind):
            collect(value.lhs)
            collect(value.rhs)
        elif isinstance(value, Const):
            constant = constant + value.value if kind is Add else constant * value.value
        else:
            terms.append(value)

    collect(lhs)
    collect(rhs)
    if kind is Mul and constant == 0:
        return Const(0)
    identity = 0 if kind is Add else 1
    if constant != identity or not terms:
        terms.append(Const(constant))
    terms.sort(key=repr)
    return reduce(kind, terms)


def add(lhs, rhs):
    return _commutative(Add, lhs, rhs)


def mul(lhs, rhs):
    return _commutative(Mul, lhs, rhs)


def product(shape):
    return reduce(mul, shape, Const(1))


def same_padded_shape(expected, actual):
    """Account for Torch collecting terms such as width + (target - width).

    Retain the original expression in the plan so checked binding still
    evaluates the intermediate operations and both signed widths.
    """
    def coefficients(value):
        terms = {}

        def collect(expr, scale):
            match expression(expr):
                case Add(left, right):
                    collect(left, scale)
                    collect(right, scale)
                case Mul(Const(k), arg) | Mul(arg, Const(k)):
                    collect(arg, scale * k)
                case Const(k):
                    terms[None] = terms.get(None, 0) + scale * k
                case atom:
                    terms[atom] = terms.get(atom, 0) + scale

        collect(value, 1)
        return {k: v for k, v in terms.items() if v}

    return len(expected) == len(actual) and all(
        coefficients(lhs) == coefficients(rhs) for lhs, rhs in zip(expected, actual))


def dense_strides(shape):
    strides, running = [], Const(1)
    for dim in reversed(shape):
        strides.append(running)
        running = mul(dim, running)
    return tuple(reversed(strides))


def infer_reshape(source_shape, target_shape):
    shape = tuple(expression(d) for d in target_shape)
    inferred = [i for i, d in enumerate(shape) if d == Const(-1)]
    if len(inferred) > 1 or any(isinstance(d, Const) and d.value <= 0 and d != Const(-1) for d in shape):
        raise UnsupportedSymbolicExpr('invalid reshape dimensions')
    if not shape:
        raise UnsupportedSymbolicExpr('rank zero reshape')
    if not inferred:
        return shape
    rest = tuple(d for d in shape if d != Const(-1))
    if not all(isinstance(d, Const) and d.value > 0 for d in rest):
        raise UnsupportedSymbolicExpr('dynamic split factor')
    divisor = product(rest).value
    count = product(source_shape)
    quotient = count if divisor == 1 else FloorDiv(count, divisor)
    return tuple(quotient if d == Const(-1) else d for d in shape)


def operation_shape(shape, operation):
    from .recipe import TYPED_OPERATIONS, Embedding, Gather, IndexSelect, Pad, Reshape, TakeAlongDim, Transpose, Window
    if isinstance(operation, TYPED_OPERATIONS):
        # Value transforms are element-wise: the logical shape is unchanged.
        return tuple(shape)
    match operation:
        case Window(axis, start, count, step):
            if axis >= len(shape) or not isinstance(expression(shape[axis]), Const):
                raise UnsupportedSymbolicExpr('expected a static window axis')
            if start + (count - 1) * step >= expression(shape[axis]).value:
                raise UnsupportedSymbolicExpr('window exceeds source axis')
            return (*shape[:axis], Const(count), *shape[axis+1:])
        case Embedding(indices, 0):
            if len(shape) != 2:
                raise UnsupportedSymbolicExpr('embedding requires a matrix table')
            return (*map(expression, indices.shape), expression(shape[1]))
        case TakeAlongDim(indices, axis):
            if len(shape) != 2:
                raise UnsupportedSymbolicExpr('take_along_dim_rank')
            result = [expression(d) for d in indices.shape]
            other = 1 - axis
            source = expression(shape[other])
            if result[other] == Const(1):
                result[other] = source
            elif source != Const(1) and result[other] != source:
                raise UnsupportedSymbolicExpr('take_along_dim_shape')
            return tuple(result)
        case Gather(indices, _):
            return tuple(expression(d) for d in indices.shape)
        case IndexSelect(indices, 0):
            return (expression(indices.shape[0]), *shape[1:])
        case Transpose(perm):
            if sorted(perm) != list(range(len(shape))):
                raise UnsupportedSymbolicExpr('invalid permutation')
            return tuple(shape[i] for i in perm)
        case Reshape(target):
            return tuple(expression(d) for d in target)
        case Pad(axis, lo, hi, _):
            if not 0 <= axis < len(shape):
                raise UnsupportedSymbolicExpr('invalid padding axis')
            result = list(shape)
            if isinstance(lo, Const) and isinstance(hi, Const):
                result[axis] = add(add(shape[axis], lo), hi)
            else:
                # Match PadOp's (extent + lo) + hi grouping. Flattening a
                # subtraction across the extent can cancel a guarded symbol.
                extent = expression(shape[axis])
                for width in (lo, hi):
                    if width != Const(0):
                        extent = Add(extent, expression(width))
                result[axis] = extent
            return tuple(result)
    raise UnsupportedSymbolicExpr('unknown operation')


@dataclass(frozen=True)
class DimensionSource:
    name: str
    operand: int
    axis: int


def contract_sources(contract):
    """Collect all input witnesses before checking derived expressions."""
    sources = []
    for operand, spec in enumerate(contract.inputs):
        for axis, dim in enumerate(spec.shape):
            if isinstance(dim, Symbol):
                sources.append(DimensionSource(dim.name, operand, axis))
    names = {s.name for s in sources}

    def check(expr):
        match expression(expr):
            case Symbol(name):
                if name not in names:
                    raise UnsupportedSymbolicExpr(f'no input extent binds symbol {name}')
            case Add(lhs, rhs) | Mul(lhs, rhs):
                check(lhs)
                check(rhs)
            case FloorDiv(lhs, _) | Mod(lhs, _):
                check(lhs)
            case Const(_):
                pass
            case _:
                raise UnsupportedSymbolicExpr('unknown binding expression')

    for spec in (*contract.inputs, *contract.outputs):
        for expr in (*spec.shape, *spec.strides, spec.offset):
            check(expr)
    for guard in contract.guards:
        check(guard.lhs)
        check(guard.rhs)
    return tuple(sources)


@dataclass(frozen=True)
class BoundContract:
    bindings: dict
    inputs: tuple
    outputs: tuple
    input_bytes: tuple[int, ...]
    output_bytes: tuple[int, ...]


def _required_bytes(spec, *, writable):
    """Exclusive high address in bytes from the allocation base."""
    if any(d <= 0 for d in spec.shape):
        raise GuardError('positive_extent')
    if spec.offset < 0 or any(s < 0 for s in spec.strides):
        raise GuardError('negative_layout')
    width = {'int8': 1, 'float16': 2, 'bfloat16': 2, 'int32': 4,
             'float32': 4, 'int64': 8}[spec.dtype]
    size = width
    for extent in spec.shape:
        size = _i64(size * extent)  # Even a broadcast must have a legal logical size.
    span = 1
    for stride, extent in sorted(zip(spec.strides, spec.shape)):
        if extent == 1:
            continue
        # Sufficient proof for dense, permuted and gapped writes. A layout
        # without this proof must be handled by the original operation.
        if writable and stride < span:
            raise GuardError('output_overlap_unproven')
        span = _i64(span + _i64((extent - 1) * stride))
    return _i64(_i64(spec.offset + span) * width)


def bind_contract(contract, inputs, storage_bytes):
    """Bind every input, then size independent fresh result allocations.

    Each capacity is for the full input allocation, including any prefix
    before its storage offset. Only metadata is read. No allocation is made.
    """
    from .recipe import TensorSpec
    if len(inputs) != len(contract.inputs) or len(storage_bytes) != len(inputs):
        raise GuardError('input_arity')
    for spec, actual in zip(contract.inputs, inputs):
        if len(spec.shape) != len(actual.shape):
            raise GuardError('input_descriptor')
        for value in (*actual.shape, *actual.strides, actual.offset):
            _i64(value)
    bindings = {}
    for source in contract.sources:
        value = inputs[source.operand].shape[source.axis]
        if bindings.setdefault(source.name, value) != value:
            raise GuardError('repeated_symbol')

    def ev(expr):
        return expression(expr).evaluate(bindings, checked=True)

    def resolve(spec):
        return TensorSpec(tuple(map(ev, spec.shape)), tuple(map(ev, spec.strides)),
                          ev(spec.offset), spec.dtype)

    required = []
    for spec, actual, capacity in zip(contract.inputs, inputs, storage_bytes):
        if resolve(spec) != actual:
            raise GuardError('input_descriptor')
        required.append(_required_bytes(actual, writable=False))
        if required[-1] > _i64(capacity):
            raise GuardError('storage_bounds')
    for guard in contract.guards:
        lhs, rhs = ev(guard.lhs), ev(guard.rhs)
        if not {'eq': lhs == rhs, 'le': lhs <= rhs, 'lt': lhs < rhs}[guard.predicate]:
            raise GuardError('shape_guard')
    outputs = tuple(map(resolve, contract.outputs))
    sizes = tuple(_required_bytes(spec, writable=True) for spec in outputs)
    return BoundContract(bindings, tuple(inputs), outputs, tuple(required), sizes)


def bind_recipe(recipe, sources, concrete_source, *, bindings=None):
    """Validate before a standalone binder call; return canonical symbol values.

    Python integers provide exact guard arithmetic; every intermediate and byte
    footprint also fits signed i64. No alignment guard is imposed here: alignment
    is a runtime strategy choice. This function does not execute or bind a plan.
    """
    from .recipe import TYPED_OPERATIONS, Pad, Reshape
    shape = concrete_source.shape
    if not shape or any(type(d) is not int or d <= 0 for d in shape):
        raise GuardError('positive_extent')
    for d in (*shape, *concrete_source.strides, concrete_source.offset):
        _i64(d)
    bindings = dict(bindings or {})
    for source in sources:
        if not 0 <= source.axis < len(shape) or any(not 0 <= a < len(shape) for a in source.equal_axes):
            raise GuardError('source_descriptor')
        value = shape[source.axis]
        if any(shape[a] != value for a in source.equal_axes):
            raise GuardError('repeated_symbol')
        if source.name in bindings and bindings[source.name] != value:
            raise GuardError('repeated_symbol')
        bindings[source.name] = value

    def ev(e):
        try:
            return expression(e).evaluate(bindings, checked=True)
        except KeyError as exc:
            raise GuardError('missing_symbol') from exc

    def dims(values):
        result = tuple(ev(d) for d in values)
        if not result or any(d <= 0 for d in result):
            raise GuardError('positive_extent')
        return result

    def footprint(values, dtype):
        size = {'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1}.get(dtype)
        if size is None:
            raise GuardError('unsupported_dtype')
        return _i64(ev(product(values)) * size)

    src = recipe.source
    if (dims(src.shape) != shape or tuple(ev(d) for d in src.strides) != concrete_source.strides
            or ev(src.offset) != concrete_source.offset or src.dtype != concrete_source.dtype
            or ev(src.offset) != 0 or tuple(ev(d) for d in dense_strides(src.shape)) != concrete_source.strides):
        raise GuardError('source_descriptor')
    footprint(src.shape, src.dtype)
    current = src.shape
    dtype = src.dtype

    def divisibility(e):
        match expression(e):
            case FloorDiv(lhs, divisor):
                if ev(lhs) % divisor:
                    raise GuardError('divisibility')
                divisibility(lhs)
            case Add(lhs, rhs) | Mul(lhs, rhs):
                divisibility(lhs)
                divisibility(rhs)
            case Mod(lhs, _):
                divisibility(lhs)

    for op in recipe.operations:
        target = operation_shape(current, op)
        if isinstance(op, Reshape):
            for d in target:
                divisibility(d)
            if ev(product(current)) != ev(product(target)):
                raise GuardError('element_count')
        if isinstance(op, Pad):
            if ev(op.lo) < 0 or ev(op.hi) < 0 or op.fill.dtype != dtype:
                raise GuardError('padding')
        if isinstance(op, TYPED_OPERATIONS):
            # Typed stages change the dtype (and so the footprint) of every
            # later boundary; a per-channel axis must exist on its operand.
            axis = getattr(op, 'axis', None)
            if axis is not None and not 0 <= axis < len(current):
                raise GuardError('channel_axis')
            dtype = op.dtype
        dims(target)
        footprint(target, dtype)
        current = target
    dst = recipe.destination
    if (dims(current) != dims(dst.shape) or dtype != dst.dtype or ev(dst.offset) != 0
            or tuple(ev(d) for d in dst.strides) != tuple(ev(d) for d in dense_strides(dst.shape))):
        raise GuardError('destination_descriptor')
    footprint(dst.shape, dst.dtype)
    return bindings
