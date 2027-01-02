"""Read-only movement windows for direct pinned uploads in one FX graph."""
from dataclasses import dataclass
import operator

from . import compat
from .fx_import import _recipe, _Reject, _tensor_input, _transfer, normalize_graph
from .recipe import AsyncH2DRecipe
from .symbolic import UnsupportedSymbolicExpr


@dataclass(frozen=True)
class UploadWindow:
    source: str
    upload: str
    consumers: tuple[str, ...]
    aliases: tuple[str, ...]
    escapes: bool
    earliest_before: str | None
    reason: str | None
    barrier: str | None
    guards: tuple[str, ...] = (
        'source_layout', 'pinned', 'disjoint_sources', 'producer_ready',
        'stable_until_complete', 'device_and_stream',
    )

    @property
    def first_consumer(self):
        return self.consumers[0] if self.consumers else None

    @property
    def last_use(self):
        return self.consumers[-1] if self.consumers else None


@dataclass(frozen=True)
class UploadReport:
    uploads: tuple[UploadWindow, ...]

    @property
    def original_order(self):
        return tuple(row.upload for row in self.uploads)


def _rejection(node, source, example):
    # Reuse the #402 recipe proof without relaxing the dispatch importer's
    # own region-safety gate. Fake captures cannot prove live pinning.
    if not compat.graph_nonblocking(node):
        return 'blocking_transfer'
    if source.op != 'placeholder':
        return 'indirect_source'
    try:
        recipe, *_ = _recipe(source, [node], allow_async=True)
    except (_Reject, UnsupportedSymbolicExpr) as error:
        return error.reason
    if not isinstance(recipe, AsyncH2DRecipe):
        return 'unsupported_transfer'
    if compat.is_plain_tensor_or_parameter(example) and not example.is_pinned():
        return 'async_h2d_pageable'


def _shared_source(source, root, examples):
    # Dynamo may retain separate fake snapshots for aliased live arguments.
    if compat.tensors_alias(compat.graph_value(source), compat.graph_value(root)):
        return True
    left, right = examples.get(source), examples.get(root)
    return (compat.is_plain_tensor_or_parameter(left) and compat.is_plain_tensor_or_parameter(right)
            and compat.tensors_alias(left, right))


def _effect(node):
    """Only audited out-of-place tensor compute may create an opportunity."""
    import torch
    aten = torch.ops.aten
    if node.op in ('placeholder', 'output'):
        return node.op
    if node.op == 'call_function':
        if node.target is torch._dynamo.graph_break:
            return 'graph_break'
        if node.target in (torch.cuda.synchronize, aten._local_scalar_dense.default, aten.item.default):
            return 'synchronization'
    if node.op == 'call_method' and node.target in ('item', 'synchronize', 'tolist', 'numpy'):
        return 'synchronization'
    if compat.graph_mutates(node) or node.kwargs.get('out') is not None:
        return 'mutation'
    if node.op == 'call_function' and node.target in (
            operator.add, operator.mul, operator.matmul, torch.add, torch.mul,
            torch.mm, torch.matmul, torch.sin, torch.relu, aten.sin.default, aten.relu.default,
            aten.mm.default, aten.matmul.default, aten.add.Tensor, aten.mul.Tensor):
        return 'compute'
    if node.op == 'call_method' and node.target in ('relu', 'sin', 'add', 'mul', 'mm', 'matmul'):
        return 'compute'
    kind = compat.fx_kind(node)
    if node.target is operator.getitem:
        # Tensor advanced indexing can synchronize or allocate. Only audited
        # basic slices and integer tuple projections preserve this proof.
        if 'reloc_reason' in node.meta:
            return 'unknown_effect'
        return 'view'
    if kind == 'materialize' and node.target is aten.clone.default:
        return 'copy'
    if kind in ('concat', 'stack') and 'reloc_reason' not in node.meta:
        return 'compute'
    if kind in ('permute', 'transpose', 'reshape', 'squeeze', 'unsqueeze',
                'flatten', 'slice', 'unbind', 'split', 'materialize') and 'reloc_reason' not in node.meta:
        return 'view'
    return 'unknown_effect'


def _uses(node, effects, positions):
    # Follow may-alias edges, including views returned inside tuples. A
    # fresh allocation consumes its input but ends that input's lifetime.
    aliases = set()
    users = set(node.users)
    pending = list(users)
    while pending:
        user = pending.pop()
        if effects[user] == 'view':
            aliases.add(user)
            pending.extend(user.users.keys() - users)
            users.update(user.users)
    consumers = sorted(users, key=positions.get)
    escapes = any(n.op == 'output' for n in consumers)
    return (tuple(n.name for n in consumers),
            tuple(n.name for n in consumers if n in aliases), escapes)


def analyze_uploads(gm, example_inputs=None):
    """Describe conditional opportunities, never choose or execute a schedule.

    Node names are scoped to this graph. Each interval starts immediately
    before the first independent CUDA compute following the previous upload
    and ends at the original site. Unknown effects fence the entire graph.
    The caller must discharge every live guard before using a window.
    """
    nodes = tuple(normalize_graph(gm, example_inputs).graph.nodes)
    examples = dict(zip((n for n in nodes if n.op == 'placeholder'), example_inputs or ()))
    return _analyze_nodes(nodes, examples)


def _analyze_nodes(nodes, examples):
    positions = {n: i for i, n in enumerate(nodes)}
    uploads = {}
    effects = {}
    devices = {}
    barrier = None
    for node in nodes:
        source = _tensor_input(node)
        value = compat.graph_value(node)
        if (_transfer(node) and source is not None and compat.is_tensor(value)
                and value.device.type == 'cuda' and compat.is_tensor(compat.graph_value(source))
                and compat.graph_value(source).device.type == 'cpu'):
            reason = _rejection(node, source, examples.get(source))
            uploads[node] = source, reason
            if reason is None:
                devices[node] = value.device
            effects[node] = 'upload'
            continue
        effect = _effect(node)
        if effect in ('compute', 'view', 'copy'):
            inputs = {devices.get(n) for n in node.all_input_nodes}
            if len(inputs) == 1 and None not in inputs:
                devices[node] = inputs.pop()
            elif effect == 'compute':
                # A familiar method name alone does not prove tensor semantics.
                effect = 'unknown_effect'
        effects[node] = effect
        if effect not in ('placeholder', 'output', 'view', 'compute', 'copy') and barrier is None:
            barrier = node

    rows = []
    previous = -1
    for node, (source, reason) in uploads.items():
        consumers, aliases, escapes = _uses(node, effects, positions)
        before = None
        stop = None
        if reason is None:
            if barrier is not None:
                reason, stop = effects[barrier], barrier.name
            elif escapes:
                reason = 'escaping_output'
            elif not consumers:
                reason = 'unused_upload'
            elif any(other is not node and _shared_source(source, root, examples)
                     for other, (root, _) in uploads.items()):
                reason = 'shared_source_storage'
            else:
                start = max(previous, positions[source]) + 1
                for candidate in nodes[start:positions[node]]:
                    if effects[candidate] == 'compute' and devices.get(candidate) == devices[node]:
                        before = candidate.name
                        break
                if before is None:
                    reason = 'no_independent_compute'
        rows.append(UploadWindow(source.name, node.name, consumers, aliases,
                                 escapes, before, reason, stop))
        previous = positions[node]
    return UploadReport(tuple(rows))
