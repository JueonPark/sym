"""Read-only source coordinates for consumers of static pinned uploads."""
from dataclasses import dataclass, replace
from math import prod
import operator

from . import compat
from .fx_import import Exclusion, _Reject, _options, _windows, normalize_graph
from .recipe import TensorSpec, Window
from .symbolic import dense_strides, operation_shape
from .upload_analysis import UploadWindow, _analyze_nodes, _effect, _rejection, _shared_source


@dataclass(frozen=True)
class ConsumerRead:
    consumer: str
    position: int
    operand: str
    kind: str
    region: TensorSpec
    # Earlier materializations whose removal requires a separate proof.
    copies: tuple[str, ...]

    @property
    def span(self):
        """Half-open bounding interval in source elements, including gaps."""
        r = self.region
        return r.offset, r.offset + 1 + sum((n - 1) * s for n, s in zip(r.shape, r.strides))

    @property
    def obligations(self):
        if self.kind in ('contiguous', 'empty_cat'):
            return ('all_users', 'layout', 'alias_identity', 'no_mutation', 'lifetime', 'dtype_promotion', 'shape')
        return ()


@dataclass(frozen=True)
class ConsumerReport:
    upload: UploadWindow
    reads: tuple[ConsumerRead, ...]
    exclusions: tuple[Exclusion, ...]

    @property
    def first_required_read(self):
        return self.reads[0].consumer if self.reads else None

    @property
    def last_use(self):
        """Last logical use, including conditional reads and returned views."""
        return self.reads[-1].consumer if self.reads else None


def _dense(shape):
    return tuple(d.value for d in dense_strides(shape))


def _window(spec, op, drop):
    shape = list(operation_shape(spec.shape, op))
    shape[op.axis] = op.count
    strides = list(spec.strides)
    offset = spec.offset + op.start * strides[op.axis]
    strides[op.axis] *= op.step
    if drop:
        del shape[op.axis], strides[op.axis]
    if not shape or any(s >= 2**63 for s in strides):
        raise _Reject('unsupported_window')
    return TensorSpec(tuple(shape), tuple(strides), offset, spec.dtype)


def _matrix_transpose(node):
    import torch
    # Dynamo and symbolic_trace spell the same rank-two .T differently.
    return (node.op == 'call_function' and not node.kwargs and
            ((node.target is getattr and node.args[1:] == ('T',)) or
             (node.target in (torch.ops.aten.numpy_T, torch.ops.aten.numpy_T.default)
              and len(node.args) == 1)))


def _view(node, spec, kind):
    """Compose static coordinate maps without indexing a fake CUDA tensor."""
    shape, strides = spec.shape, spec.strides
    rank = len(shape)
    if node.target is operator.getitem or kind == 'slice':
        for op, drop in _windows(node, shape):
            spec = _window(spec, op, drop)
        return spec
    if _matrix_transpose(node):
        if rank != 2:
            raise _Reject('unsupported_view')
        return replace(spec, shape=shape[::-1], strides=strides[::-1])
    if 'reloc_reason' in node.meta:
        raise _Reject(node.meta['reloc_reason'])
    opts = _options(node)
    if kind in ('transpose', 'permute'):
        if kind == 'transpose':
            perm = list(range(rank))
            a, b = opts['dim0'], opts['dim1']
            perm[a], perm[b] = perm[b], perm[a]
        else:
            perm = opts['dims']
        return replace(spec, shape=tuple(shape[i] for i in perm), strides=tuple(strides[i] for i in perm))
    if kind == 'unsqueeze':
        dim = opts['dim'] % (rank + 1)
        stride = 1 if dim == rank else shape[dim] * strides[dim]
        return replace(spec, shape=shape[:dim] + (1,) + shape[dim:],
                       strides=strides[:dim] + (stride,) + strides[dim:])
    if kind == 'squeeze':
        dims = opts.get('dim', range(rank))
        dims = (dims,) if type(dims) is int else dims
        remove = {i % rank for i in dims if shape[i] == 1}
        return replace(spec, shape=tuple(d for i, d in enumerate(shape) if i not in remove),
                       strides=tuple(s for i, s in enumerate(strides) if i not in remove))
    if kind in ('reshape', 'flatten') and strides == _dense(shape):
        target = tuple(compat.graph_value(node).shape)
        if target and all(type(n) is int for n in target) and prod(target) == prod(shape):
            return replace(spec, shape=target, strides=_dense(target))
    raise _Reject('unsupported_view')


def _empty_cat(node, parent, captured_empty):
    operands = _options(node).get('tensors')
    if not isinstance(operands, (tuple, list)) or len(operands) != 2 or parent not in operands:
        return False
    other = operands[1] if operands[0] is parent else operands[0]
    return hasattr(other, 'meta') and (other.name in captured_empty or _empty(compat.graph_value(other)))


def _empty(value):
    return compat.is_fake_tensor(value) and any(type(d) is int and d == 0 for d in value.shape)


def _trace(nodes, start, spec, captured_empty):
    """Follow each value in FX order. A tuple stays lazy until projected."""
    from torch.fx import map_arg

    paths = {start: (spec, (), None)}
    reads, exclusions = [], []
    for position, node in enumerate(nodes):
        if not any(n in paths for n in node.all_input_nodes):
            continue
        kind = compat.fx_kind(node)
        effect = _effect(node)
        operands = []
        map_arg((node.args, node.kwargs), operands.append)
        for parent in operands:
            if parent not in paths:
                continue
            region, copies, axis = paths[parent]
            try:
                if effect == 'mutation':
                    raise _Reject('mutation')
                if node.op == 'output':
                    role = 'escape'
                elif axis is not None:
                    size = region.shape[axis]
                    if (node.target is not operator.getitem or len(node.args) != 2
                            or type(node.args[1]) is not int or not -size <= node.args[1] < size):
                        raise _Reject('unsupported_tuple_use')
                    op = Window(axis, node.args[1] % size, 1, 1)
                    paths[node] = _window(region, op, True), copies, None
                    continue
                elif kind == 'unbind' and 'reloc_reason' not in node.meta:
                    paths[node] = region, copies, node.args[1]
                    continue
                elif kind == 'materialize' and effect == 'view':
                    role = 'contiguous'
                elif kind == 'concat' and effect == 'compute' and _empty_cat(node, parent, captured_empty):
                    role = 'empty_cat'
                elif effect in ('compute', 'copy'):
                    role = 'consumer'
                elif (effect == 'view' or node.target is operator.getitem
                      or _matrix_transpose(node)):
                    paths[node] = _view(node, region, kind), copies, None
                    continue
                else:
                    raise _Reject(effect)
            except (_Reject, ValueError) as error:
                exclusions.append(Exclusion(node.name, error.reason if isinstance(error, _Reject) else str(error)))
                role = 'blocked'
            read = ConsumerRead(node.name, position, parent.name, role, region, copies)
            reads.append(read)
            if read.obligations:
                paths[node] = region, copies + (node.name,), None
    return tuple(reads), tuple(exclusions)


def analyze_consumer_reads(gm, example_inputs=None):
    """Return ordered logical uses. The original movement fences remain binding."""
    nodes = tuple(normalize_graph(gm, example_inputs).graph.nodes)
    return _reports(gm, nodes, example_inputs)


def _reports(gm, nodes, example_inputs):
    roots = [n for n in nodes if n.op == 'placeholder']
    examples = dict(zip(roots, example_inputs or ()))
    names = {n.name: n for n in nodes}
    # Normalization intentionally drops values for unknown factories. A
    # captured empty operand is evidence for a conditional read only. Never
    # evaluate its producer or remove the movement fence from the report.
    captured_empty = {n.name for n in gm.graph.nodes if _empty(compat.graph_value(n))}
    reports = []
    for row in _analyze_nodes(nodes, examples).uploads:
        source, upload = names[row.source], names[row.upload]
        reason = _rejection(upload, source, examples.get(source))
        if not reason and any(other is not source and compat.is_tensor(compat.graph_value(other))
                              and _shared_source(source, other, examples) for other in roots):
            reason = 'shared_source_storage'
        if reason:
            reports.append(ConsumerReport(row, (), (Exclusion(row.upload, reason),)))
            continue
        tensor = compat.graph_value(source)
        spec = TensorSpec(tuple(tensor.shape), tuple(tensor.stride()), 0, compat.dtype_name(tensor.dtype))
        reads, exclusions = _trace(nodes, upload, spec, captured_empty)
        reports.append(ConsumerReport(row, reads, exclusions))
    return tuple(reports)
