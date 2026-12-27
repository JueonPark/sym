"""Emit ordinary reloc IR; folding and plan serialization belong to the compiler."""
from .recipe import (TYPED_OPERATIONS, BindingParam, Cast, Dequantize, INDEXED_OPERATIONS, Pad, Quantize, Reshape,
                     AsyncH2DRecipe, D2HByteRecipe, InterleaveRecipe, MaskedFillRecipe, RepeatedReadRecipe, RepeatRecipe, ConcatRecipe, CopyRecipe, PlacementRecipe, SplitRecipe, UnbindRecipe, Transpose, Window)
from .storage import STORAGE_ONLY
from .symbolic import (Add, Const, FloorDiv, Mod, Mul, Symbol,
                       UnsupportedSymbolicExpr, dense_strides, expression, operation_shape)

_PARAM_DTYPES = {'float32': 'f32', 'float16': 'f16', 'bfloat16': 'bf16',
                 'int8': 'i8', 'int32': 'i32'}
_DTYPES = {**_PARAM_DTYPES, 'int64': 'i64', 'uint8': 'i8', 'bool': 'i8'}
_WIDTHS = {'f32': 32, 'f16': 16, 'bf16': 16, 'i8': 8, 'i32': 32}


def _expr(value, *, quoted=False):
    def emit(e):
        match expression(e):
            case Const(value):
                return str(value)
            case Symbol(name):
                return f'"{name}"' if quoted else name
            case Add(lhs, rhs):
                return f'({emit(lhs)} + {emit(rhs)})'
            case Mul(lhs, rhs):
                return f'({emit(lhs)} * {emit(rhs)})'
            case FloorDiv(lhs, divisor):
                return f'({emit(lhs)} floordiv {divisor})'
            case Mod(lhs, divisor):
                return f'({emit(lhs)} mod {divisor})'
        raise UnsupportedSymbolicExpr('unknown expression')
    return emit(value)


def _shape(shape, *, quoted=False):
    return '[' + ', '.join(_expr(d, quoted=quoted) for d in shape) + ']'


def _type(shape, dtype):
    return f'!sym.tensor<{_shape(shape, quoted=True)}, {dtype}>'


def _literal(bits, dtype):
    """Exact bits: hex literals for floats, two's complement decimal for ints."""
    width = _WIDTHS[dtype]
    if dtype.startswith('i'):
        return str(bits if bits < 1 << (width - 1) else bits - (1 << width))
    return f'0x{bits:0{width // 4}X}'


def _fill(fill):
    dtype = _DTYPES[fill.dtype]
    return f'({_literal(fill.bits, dtype)} : {dtype})'


def _param(param):
    dtype = _PARAM_DTYPES[param.dtype]
    if isinstance(param, BindingParam):
        return f'#reloc.binding<"{param.name}" : {_shape(param.extents)}, {dtype}>'
    values = [_literal(bits, dtype) for bits in param.bits]
    if param.shape:
        return f'dense<[{", ".join(values)}]> : tensor<{param.shape[0]}x{dtype}>'
    return f'dense<{values[0]}> : tensor<{dtype}>'


def _quant(name, op, value):
    text = f'reloc.{name} {value}'
    if op.axis is not None:
        text += f' axis {op.axis}'
    text += f' scale({_param(op.scale)})'
    if op.zero_point is not None:
        text += f' zero_point({_param(op.zero_point)})'
    return text + f' policy {op.policy}'


def emit_contract(contract):
    """Emit the function attribute shared by single and multi-result IR."""
    def descriptor(spec):
        layout = ''
        if tuple(map(expression, spec.strides)) != dense_strides(spec.shape):
            layout += f', strides = {_shape(spec.strides, quoted=True)}'
        if expression(spec.offset) != Const(0):
            layout += f', offset = {_expr(spec.offset, quoted=True)}'
        return f'#reloc.tensor_desc<{_shape(spec.shape, quoted=True)}, {_DTYPES[spec.dtype]}{layout}>'

    inputs = ', '.join(map(descriptor, contract.inputs))
    outputs = ', '.join(map(descriptor, contract.outputs))
    guards = ', '.join(
        f'#reloc.guard<{g.predicate}, {_expr(g.lhs, quoted=True)}, {_expr(g.rhs, quoted=True)}>'
        for g in contract.guards)
    return f'#reloc.contract<inputs = [{inputs}], outputs = [{outputs}], guards = [{guards}]>'


def _emit_unbind(recipe):
    dtype = _DTYPES[recipe.source.dtype]
    src = _type(recipe.source.shape, dtype)
    count = recipe.count
    types = ', '.join([_type(recipe.view_shape, dtype)] * count)
    lhs = f'%parts:{count}' if count > 1 else '%parts'
    values = ', '.join(f'%parts#{i}' for i in range(count)) if count > 1 else lhs
    return (f'func.func @torch_relocation(%x: {src}) -> ({types}) {{\n'
            f'  {lhs} = reloc.unbind %x order {list(recipe.order)} axis {recipe.axis} '
            f': ({src}) -> ({types})\n'
            f'  return {values} : {types}\n}}\n')


def _emit_split(recipe):
    dtype = _DTYPES[recipe.source.dtype]
    src = _type(recipe.source.shape, dtype)
    types = ', '.join(_type(spec.shape, dtype) for spec in recipe.destinations)
    if recipe.drop_axis:
        # Independent H2D copies consume a window at a fixed coordinate.
        singleton = list(recipe.source.shape)
        singleton[recipe.axis] = Const(1)
        mid = _type(singleton, dtype)
        lines = [f'func.func @torch_relocation(%x: {src}) -> ({types}) attributes '
                 f'{{reloc.contract = {emit_contract(recipe.contract)}}} {{']
        values = []
        for i, (piece, dst) in enumerate(zip(recipe.pieces, recipe.destinations)):
            lines.append(f'  %w{i} = reloc.window %x axis {recipe.axis} start {piece} '
                         f'count 1 step 1 : {src} -> {mid}')
            lines.append(f'  %v{i} = reloc.reshape %w{i} to {_shape(dst.shape)} : '
                         f'{mid} -> {_type(dst.shape, dtype)}')
            values.append(f'%v{i}')
        lines.extend([f'  return {", ".join(values)} : {types}', '}'])
        return '\n'.join(lines) + '\n'
    count = len(recipe.pieces)
    lhs = f'%parts:{count}' if count > 1 else '%parts'
    values = ', '.join(f'%parts#{i}' for i in range(count)) if count > 1 else lhs
    return (f'func.func @torch_relocation(%x: {src}) -> ({types}) attributes '
            f'{{reloc.contract = {emit_contract(recipe.contract)}}} {{\n'
            f'  {lhs} = reloc.split %x axis {recipe.axis} sizes {list(recipe.sizes)} '
            f'pieces {list(recipe.pieces)} : ({src}) -> ({types})\n'
            f'  return {values} : {types}\n}}\n')


def _emit_placement(recipe):
    dtype = _DTYPES[recipe.destination.dtype]
    args = ', '.join(f'%x{i}: {_type(slot.source.shape, dtype)}'
                     for i, slot in enumerate(recipe.slots))
    result = _type(recipe.destination.shape, dtype)
    lines = [f'func.func @torch_relocation({args}) -> {result} attributes '
             f'{{reloc.contract = {emit_contract(recipe.contract)}}} {{']
    values, types = [], []
    for i, slot in enumerate(recipe.slots):
        shape, value = slot.source.shape, f'%x{i}'
        for j, op in enumerate(slot.operations):
            target = operation_shape(shape, op)
            lines.append(f'  %v{i}_{j} = reloc.pad {value} axis {op.axis} lo {_expr(op.lo)} '
                         f'hi {_expr(op.hi)} value {_fill(op.fill)} : '
                         f'{_type(shape, dtype)} -> {_type(target, dtype)}')
            shape, value = target, f'%v{i}_{j}'
        values.append(value)
        types.append(_type(shape, dtype))
    if isinstance(recipe, CopyRecipe):
        origins = ', '.join(str(x) for origin in recipe.origins for x in origin)
        name, attrs = 'copy_regions', f'origins [{origins}]'
    else:
        name, attrs = ('concat', f'axis {recipe.axis}') if isinstance(recipe, ConcatRecipe) else ('stack', 'axis 0')
    lines.append(f'  %batch = reloc.{name} {", ".join(values)} {attrs} : ({", ".join(types)}) -> {result}')
    lines.extend([f'  return %batch : {result}', '}'])
    return '\n'.join(lines) + '\n'


def emit_mlir(recipe, *, include_contract=True):
    """Emit one function retaining the destination's original logical shape.

    Layout-only recipes keep one dtype throughout; a typed recipe's dtype
    changes exactly at its value transforms and must end at the destination's.
    """
    if isinstance(recipe, AsyncH2DRecipe):
        src = _type(tuple(map(Const, recipe.shape)), _DTYPES[recipe.dtype])
        return (f'func.func @torch_relocation(%x: {src}) -> {src} {{\n'
                f'  %out = reloc.async_h2d %x : {src} -> {src}\n'
                f'  return %out : {src}\n}}\n')
    if isinstance(recipe, D2HByteRecipe):
        shape = tuple(map(Const, recipe.shape))
        src, fp, dst = (_type(shape, dtype) for dtype in ('f16', 'f32', 'i8'))
        stages = [('cast', ' policy exact', fp), ('clamp_unit', '', fp),
                  ('scale', f' by {recipe.scale}', fp), ('round_even', '', fp), ('to_uint8', '', dst)]
        cut = recipe.original_cut
        stages.insert(cut, ('d2h', '', stages[cut - 1][2] if cut else src))
        lines = [f'func.func @torch_relocation(%x: {src}) -> {dst} {{']
        value, current = '%x', src
        for index, (op, attrs, result) in enumerate(stages):
            lines.append(f'  %v{index} = reloc.{op} {value}{attrs} : {current} -> {result}')
            value, current = f'%v{index}', result
        return '\n'.join([*lines, f'  return {value} : {dst}', '}', ''])
    if isinstance(recipe, MaskedFillRecipe):
        src = _type(recipe.source.shape, _DTYPES[recipe.source.dtype])
        mask = _type(tuple(map(Const, recipe.mask_shape)), 'i1')
        return (f'func.func @torch_relocation(%x: {src}, %m: {mask}) -> {src} {{\n'
                f'  %out = reloc.masked_fill %x, %m bits {recipe.fill_bits} : {src}, {mask} -> {src}\n'
                f'  return %out : {src}\n}}\n')
    if isinstance(recipe, RepeatedReadRecipe):
        if isinstance(recipe, InterleaveRecipe):
            axis = '' if recipe.axis is None else f' axis {recipe.axis}'
            operation = f'repeat_interleave %x count {recipe.count}{axis}'
        elif isinstance(recipe, RepeatRecipe):
            operation = f'repeat %x factors {list(recipe.factors)}'
        else:
            operation = 'broadcast %x'
        dtype = _DTYPES[recipe.source.dtype]
        src = _type(recipe.source.shape, dtype)
        dst = _type(tuple(map(Const, recipe.shape)), dtype)
        return (f'func.func @torch_relocation(%x: {src}) -> {dst} {{\n'
                f'  %out = reloc.{operation} : {src} -> {dst}\n'
                f'  return %out : {dst}\n}}\n')
    if isinstance(recipe, UnbindRecipe):
        return _emit_unbind(recipe)
    if isinstance(recipe, SplitRecipe):
        return _emit_split(recipe)
    if isinstance(recipe, PlacementRecipe):
        return _emit_placement(recipe)
    if recipe.source.dtype not in _DTYPES or recipe.destination.dtype not in _DTYPES:
        raise UnsupportedSymbolicExpr('unsupported dtype')
    if recipe.source.dtype in STORAGE_ONLY and any(
            not isinstance(op, (Transpose, Reshape)) for op in recipe.operations):
        raise UnsupportedSymbolicExpr('storage_transform_unsupported')
    if not recipe.typed and recipe.source.dtype != recipe.destination.dtype:
        raise UnsupportedSymbolicExpr('unsupported or changed dtype')
    for descriptor, name in ((recipe.source, 'source'), (recipe.destination, 'destination')):
        if (not descriptor.shape or expression(descriptor.offset) != Const(0)
                or tuple(expression(d) for d in descriptor.strides) != dense_strides(descriptor.shape)):
            raise UnsupportedSymbolicExpr(f'{name}_layout: expected dense zero-offset tensor')
    current = recipe.source.shape
    current_dtype = recipe.source.dtype
    source_type = _type(current, _DTYPES[current_dtype])
    result_type = _type(recipe.destination.shape, _DTYPES[recipe.destination.dtype])
    index_type = None
    if recipe.indexed:
        if (not isinstance(recipe.operations[0], INDEXED_OPERATIONS) or len(recipe.operations) > 2
                or any(not isinstance(op, Cast) for op in recipe.operations[1:])):
            raise UnsupportedSymbolicExpr('indexed selection must precede at most one cast')
        index = recipe.operations[0].indices
        if tuple(expression(s) for s in index.strides) != dense_strides(index.shape) or expression(index.offset) != Const(0):
            raise UnsupportedSymbolicExpr('index operand must describe a dense snapshot')
        index_type = _type(index.shape, {'int32': 'i32', 'int64': 'i64'}[index.dtype])
    extra = '' if index_type is None else f', %indices: {index_type}'
    if recipe.size_inputs:
        if not include_contract:
            raise UnsupportedSymbolicExpr("shape input requires a binding contract")
        sizes = recipe.contract.inputs[1]
        extra = f', %sizes: {_type(sizes.shape, "i64")} {{reloc.shape_input}}'
    # The pre-contract spelling is used only to revalidate saved inputs.
    attributes = [f'reloc.contract = {emit_contract(recipe.contract)}'] if include_contract else []
    if current_dtype in ('bool', 'uint8'):
        attributes.append(f'reloc.storage_dtype = "{current_dtype}"')
    attrs = ' attributes {' + ', '.join(attributes) + '}' if attributes else ''
    lines = [f'func.func @torch_relocation(%x: {source_type}{extra}) -> {result_type}{attrs} {{']
    value = '%x'
    operations = recipe.operations or (Transpose(tuple(range(len(current)))),)
    for index, op in enumerate(operations):
        target = operation_shape(current, op)
        target_dtype = op.dtype if isinstance(op, TYPED_OPERATIONS) else current_dtype
        if target_dtype not in _DTYPES:
            raise UnsupportedSymbolicExpr('unsupported dtype')
        match op:
            case Window(axis, start, count, step):
                text = f'reloc.window {value} axis {axis} start {start} count {count} step {step}'
            case _ if isinstance(op, INDEXED_OPERATIONS):
                text = f'reloc.{op.kind} {value}, %indices axis {op.axis}'
            case Transpose(perm):
                text = f'reloc.transpose {value} perm [{", ".join(map(str, perm))}]'
            case Reshape(_):
                text = f'reloc.reshape {value} to {_shape(target)}'
            case Pad(axis, lo, hi, fill):
                text = f'reloc.pad {value} axis {axis} lo {_expr(lo)} hi {_expr(hi)} value {_fill(fill)}'
            case Cast():
                text = f'reloc.cast {value} policy {op.policy}'
            case Quantize():
                text = _quant('quantize', op, value)
            case Dequantize():
                text = _quant('dequantize', op, value)
            case _:
                raise UnsupportedSymbolicExpr('unknown operation')
        next_value = f'%v{index}'
        index_operand_type = f', {index_type}' if isinstance(op, INDEXED_OPERATIONS) else ''
        lines.append(f'  {next_value} = {text} : {_type(current, _DTYPES[current_dtype])}{index_operand_type}'
                     f' -> {_type(target, _DTYPES[target_dtype])}')
        value, current, current_dtype = next_value, target, target_dtype
    if current_dtype != recipe.destination.dtype:
        raise UnsupportedSymbolicExpr('destination dtype does not match the chain')
    lines.append(f'  return {value} : {result_type}')
    lines.append('}')
    return '\n'.join(lines) + '\n'
