"""Compile-only host schedules for uploads and consumer partitions in one capture.

The host graph is an effect program, never an input to AOT. Its driver is
deliberately unbound. Only the original graph or the pure compute regions
may be passed to Inductor. Both split variants share those regions.
"""
from dataclasses import dataclass
from math import prod
import operator

from torch.fx import Graph, GraphModule, map_arg

from .fx_import import Candidate
from .recipe import AsyncH2DRecipe
from .storage import ELEMENT_BYTES
from .upload_analysis import UploadWindow, analyze_uploads


@dataclass(frozen=True)
class Variant:
    plan_id: str
    graph: Graph
    streams: tuple[str, ...] = ()
    # Logical payload bounds. Actual allocation leases belong to Bind.
    peak_destination_bytes: int | None = None
    retained_source_bytes: int | None = None


@dataclass(frozen=True)
class Schedules:
    variants: tuple[Variant, ...]
    uploads: tuple[UploadWindow, ...]
    rejection: str | None = None
    transfers: tuple[Candidate, ...] = ()
    regions: tuple[GraphModule, ...] = ()


def _region(nodes):
    """Export live results, including intermediates consumed by the next region."""
    members = set(nodes)
    inputs = tuple(dict.fromkeys(arg for n in nodes for arg in n.all_input_nodes if arg not in members))
    outputs = tuple(n for n in nodes if any(user not in members for user in n.users))
    graph = Graph()
    env = {n: graph.placeholder(n.name) for n in inputs}
    for n in inputs:
        env[n].meta = dict(n.meta)
    for n in nodes:
        env[n] = graph.node_copy(n, env.__getitem__)
    graph.output(tuple(env[n] for n in outputs))
    return GraphModule({}, graph), inputs, outputs


def _host_graph(gm, parts, uploads, sources, last_region, *, lookahead):
    """Thread an explicit submission token through every effect up to return.

    A launch consumes the ready source and returns a ticket. Wait yields the
    value on the compute stream. Release orders reuse after the preceding
    region's completion, even if its outputs do not depend on the next copy.
    """
    graph = Graph()
    env = {n: graph.node_copy(n) for n in gm.graph.nodes if n.op == 'placeholder'}
    driver = graph.get_attr('schedule_driver')
    token = None

    def emit(method, *args):
        nonlocal token
        token = graph.call_method(method, (driver, *args, token))
        return token

    def launch(i):
        return emit('launch', uploads[i].name, env[sources[i]])

    def compute(i):
        _, inputs, outputs = parts[i]
        results = emit('compute', i, tuple(env[n] for n in inputs))
        for j, n in enumerate(outputs):
            env[n] = graph.call_function(operator.getitem, (results, j))

    # Guard every producer before the first submission. A side-stream
    # launch needs producer readiness even when the source is shared.
    emit('ready', tuple(env[n] for n in dict.fromkeys(sources)))
    ticket = launch(0)
    for i, upload in enumerate(uploads):
        if i and not lookahead:
            ticket = launch(i)
        env[upload] = emit('wait', upload.name, ticket)
        if lookahead and i + 1 < len(uploads):
            ticket = launch(i + 1)
        compute(i)
        for slot, last in zip(uploads, last_region, strict=True):
            if i == last:
                emit('release', slot.name, env[slot])
    output = next(n for n in gm.graph.nodes if n.op == 'output')
    graph.output(emit('finish', map_arg(output.args[0], env.__getitem__)))
    graph.lint()
    return graph


def lower(gm, examples, importer):
    """Enumerate guarded candidates without compiling or registering handles."""
    intact = Variant('upload.v1/intact', gm.graph)
    rows = analyze_uploads(gm, examples).uploads

    def reject(reason):
        return Schedules((intact,), rows, reason)

    if len(rows) != 2:
        return reject('upload_count')
    first, second = rows
    if first.reason != 'no_independent_compute':
        return reject(first.reason or 'unexpected_prefix')
    if second.reason:
        return reject(second.reason)

    # A movement window alone does not confer the importer's region proof.
    candidates = importer(gm, examples).candidates
    if len(candidates) != 2 or any(
            not isinstance(c.recipe, AsyncH2DRecipe) or c.source != row.source
            or c.tail != row.upload or c.members != (row.upload,)
            for c, row in zip(candidates, rows)):
        return reject('import_rejected')
    if candidates[0].device != candidates[1].device:
        return reject('mixed_devices')

    nodes = tuple(gm.graph.nodes)
    names = {n.name: n for n in nodes}
    a, b = (names[row.upload] for row in rows)
    # Restrict this first cut to direct sources and two contiguous compute
    # regions. No implicit captures, unrelated effects or original host reads.
    if (set(nodes[:nodes.index(a)]) != {names[r.source] for r in rows}
            or any(set(names[r.source].users) != {names[r.upload]} for r in rows)):
        return reject('unsupported_inputs')
    left = nodes[nodes.index(a) + 1:nodes.index(b)]
    right = nodes[nodes.index(b) + 1:-1]
    if (not left or not right or left[0].name != second.earliest_before
            or left[0].name != first.first_consumer or right[0].name != second.first_consumer
            or any(n.op not in ('call_method', 'call_function') or not n.users for n in (*left, *right))):
        return reject('unsupported_cut')

    parts = _region(left), _region(right)
    keep_first = names[first.last_use] in right
    sources = tuple(names[row.source] for row in rows)
    last = (int(keep_first), 1)
    sizes = [prod(c.recipe.shape) * ELEMENT_BYTES[c.recipe.dtype] for c in candidates]
    serial = Variant('upload.v1/serial', _host_graph(gm, parts, (a, b), sources, last, lookahead=False),
                     ('current', 'current'), sum(sizes) if keep_first else max(sizes), sum(sizes))
    ahead = Variant('upload.v1/lookahead', _host_graph(gm, parts, (a, b), sources, last, lookahead=True),
                    ('current', 'copy'), sum(sizes), sum(sizes))
    return Schedules((intact, serial, ahead), rows, transfers=candidates,
                     regions=tuple(part[0] for part in parts))
