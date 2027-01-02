"""Lower an isolated, read-only upload to guarded consumer groups before AOT."""
from dataclasses import dataclass
from math import ceil
import operator

import torch
from torch.fx import Graph, GraphModule

from . import compat
from .consumer_reads import ConsumerRead, ConsumerReport, _reports
from .fx_import import _Reject, _options, _require, normalize_graph
from .prefetch import Variant, _host_graph
from .storage import ELEMENT_BYTES
from .upload_analysis import _effect


@dataclass(frozen=True)
class Partition:
    name: str
    begin: int
    end: int
    reads: tuple[ConsumerRead, ...]


@dataclass(frozen=True)
class PartitionPlans:
    variants: tuple[Variant, ...]
    reports: tuple[ConsumerReport, ...]
    rejection: str | None = None
    partitions: tuple[Partition, ...] = ()
    elided: tuple[str, ...] = ()
    regions: tuple[GraphModule, ...] = ()


def _split(report, size):
    # Restrict each composed map first. A span includes holes, so this
    # deliberately declines even potentially disjoint interleaved reads.
    _require(all(r.kind != 'escape' for r in report.reads), 'escaping_output')
    reads = tuple(r for r in report.reads if r.kind == 'consumer')
    _require(len(reads) >= 2, 'insufficient_consumers')
    for i, read in enumerate(reads):
        lo, hi = read.span
        _require(0 <= lo < hi <= size, 'source_span')
        _require(hi - lo < size, 'whole_tensor')
        if i:
            _require(reads[i - 1].span[1] <= lo, 'overlap_or_reordering')
            _require(reads[i - 1].position < read.position, 'shared_consumer')

    # Cap distinct compute regions. Assign gaps to the preceding range so
    # a direct transfer preserves the original byte volume exactly.
    width = ceil(len(reads) / 8)
    groups = []
    begin = 0
    for i in range(0, len(reads), width):
        end = reads[i + width].region.offset if i + width < len(reads) else size
        groups.append(Partition(f'partition_{len(groups)}', begin, end, reads[i:i + width]))
        begin = end
    return tuple(groups)


def _check_tensor(value, source):
    _require(compat.is_fake_tensor(value) and value.device == source.device
             and value.dtype == source.dtype and value.layout == torch.strided
             and all(type(d) is int for d in (*value.shape, *value.stride())),
             'dtype_device_or_layout')


def _prove(gm, nodes, report):
    """Prove the complete private subgraph, independently of the first FX fence."""
    original = {n.name: n for n in gm.graph.nodes}
    by_name = {n.name: n for n in nodes}
    upload = by_name[report.upload.upload]
    source = by_name[report.upload.source]
    value = compat.graph_value(upload)
    _require(set(source.users) == {upload}, 'shared_source')
    _require(compat.is_fake_tensor(value), 'upload_metadata')
    private = {upload}
    consumers = set()
    removed = []
    for read in report.reads:
        node = by_name[read.consumer]
        parent = by_name[read.operand]
        # Walk only the verified view path. Extra siblings, even dead
        # ones, must independently belong to a proved path below.
        ancestor = parent
        while ancestor not in private:
            _require(len(ancestor.all_input_nodes) == 1, 'unproved_path')
            private.add(ancestor)
            ancestor = ancestor.all_input_nodes[0]
        if read.kind == 'consumer':
            _require(node.users and node.op == 'call_function', 'unused_or_opaque_consumer')
            consumers.add(node)
            if not read.copies:
                # These unary operations only observe values and layout.
                # The replacement preserves the exact source strides.
                _require(node.target in (torch.sin, torch.relu, torch.ops.aten.sin.default,
                                         torch.ops.aten.relu.default), 'unsupported_consumer')
                continue
            # A final fresh cat must keep the same output memory format.
            # An unchanged, canonical contiguous append operand anchors it.
            _require(compat.fx_kind(node) == 'concat', 'observable_layout')
            args = _options(node)['tensors']
            _require(len(args) == 2 and parent in args, 'append_operands')
            other = args[1] if args[0] is parent else args[0]
            _require(getattr(other, 'op', None) == 'placeholder', 'append_source')
            tail = compat.graph_value(other)
            _check_tensor(tail, value)
            _check_tensor(compat.graph_value(node), value)
            _require(tail.ndim == len(read.region.shape) and tail.numel() and tail.is_contiguous()
                     and (tail.ndim not in (4, 5) or tail.stride(1) > 1)
                     and compat.graph_value(node).is_contiguous(), 'append_layout')
            continue

        result = compat.graph_value(node)
        _check_tensor(result, value)
        _require(tuple(result.shape) == read.region.shape, 'copy_shape')
        if read.kind == 'empty_cat':
            args = _options(node)['tensors']
            other = args[1] if args[0] is parent else args[0]
            _require(hasattr(other, 'meta'), 'empty_operand')
            empty = compat.graph_value(other)
            if other.op != 'placeholder':
                factory = original[other.name]
                _require(factory.target is torch.tensor and not factory.all_input_nodes
                         and factory.args == ([],) and set(other.users) == {node}, 'empty_factory')
                empty = compat.graph_value(factory)
                private.add(other)
            _check_tensor(empty, value)
            _require(empty.numel() == 0, 'nonempty_operand')
        else:
            _require(node.target is torch.ops.aten.contiguous.default and result.is_contiguous()
                     and _options(node).get('memory_format', torch.contiguous_format)
                     == torch.contiguous_format, 'copy_layout')
        private.add(node)
        removed.append(node.name)

    # Close the proof over the rest of the graph. Keep pure downstream
    # compute in place, including values carried across region boundaries.
    fresh = set()
    for node in nodes:
        if node in private or node.op in ('placeholder', 'output'):
            continue
        if node not in consumers:
            _require(node.op == 'call_function' and _effect(node) == 'compute'
                     and node.target in (torch.sin, torch.relu, torch.add, torch.mul,
                                         operator.add, operator.mul, torch.mm, torch.matmul)
                     and node.all_input_nodes and set(node.all_input_nodes) <= fresh
                     and node.users, 'effect_boundary')
        fresh.add(node)
    for node in private:
        _require(all(u in private or u in consumers for u in node.users), 'escaping_alias')
    return {n.name for n in fresh}, tuple(removed)


def _region(group, body):
    """Rebase reads onto one zero-offset slot and export only live results."""
    graph = Graph()
    slot = graph.placeholder('backing')
    inputs = [group]
    env = {}
    members = set(body)
    outputs = tuple(n for n in body if any(u not in members for u in n.users))
    reads = {r.consumer: r for r in group.reads}

    def operand(n):
        if n not in env:
            inputs.append(n)
            env[n] = graph.placeholder(f'arg_{len(inputs)}')
        return env[n]

    for node in body:
        read = reads.get(node.name)
        if read:
            spec = read.region
            view = graph.call_function(torch.as_strided, (slot, spec.shape, spec.strides,
                                                         spec.offset - group.begin))
            parent, = (n for n in node.all_input_nodes if n.name == read.operand)
            env[parent] = view
        env[node] = graph.node_copy(node, operand)
    graph.output(tuple(env[n] for n in outputs))
    graph.lint()
    return GraphModule({}, graph), tuple(inputs), outputs


def _lower(gm, reports, groups, compute, elided, intact):
    # Every group starts at its first read. All its readers complete in
    # that region. A later alias or an overlapping range failed _split.
    source = next(n for n in gm.graph.nodes if n.name == reports[0].upload.source)
    starts = {g.reads[0].consumer for g in groups}
    bodies = []
    for node in gm.graph.nodes:
        if node.name in starts:
            bodies.append([])
        if node.name in compute:
            bodies[-1].append(node)
    regions = tuple(_region(g, body) for g, body in zip(groups, bodies, strict=True))
    width = ELEMENT_BYTES[groups[0].reads[0].region.dtype]
    sizes = [(p.end - p.begin) * width for p in groups]
    variants = [intact]
    for ahead in (False, True):
        program = _host_graph(gm, regions, groups, [source] * len(groups), range(len(groups)), lookahead=ahead)
        mode = 'lookahead' if ahead else 'serial'
        streams = tuple('copy' if ahead and i else 'current' for i in range(len(groups)))
        peak = max(a + b for a, b in zip(sizes, sizes[1:])) if ahead else max(sizes)
        variants.append(Variant('partition.v1/' + mode, program, streams, peak, sum(sizes)))
    return PartitionPlans(tuple(variants), reports, partitions=groups, elided=elided,
                          regions=tuple(r[0] for r in regions))


def lower(gm, examples):
    """Build logical alternatives only. Never bind a driver or submit work."""
    intact = Variant('upload.v1/intact', gm.graph)
    nodes = tuple(normalize_graph(gm, examples).graph.nodes)
    reports = _reports(gm, nodes, examples)
    try:
        _require(len(reports) == 1, 'upload_count')
        report, = reports
        _require(not report.exclusions, 'unproved_use')
        source = next(n for n in nodes if n.name == report.upload.source)
        groups = _split(report, compat.graph_value(source).numel())
        compute, elided = _prove(gm, nodes, report)
        return _lower(gm, reports, groups, compute, elided, intact)
    except _Reject as error:
        return PartitionPlans((intact,), reports, error.reason)
