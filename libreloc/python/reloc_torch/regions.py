"""Inference-only transfer plans implemented with Torch storage primitives.

Keep every operand explicit in FX. A plan describes one fresh output. The
metadata function also runs under FakeTensor and must never read storage.
"""
import copy
from dataclasses import dataclass

import torch

from . import compat
from .cache import lookup_handle


@dataclass(frozen=True)
class Plan:
    name: str
    members: tuple
    inputs: tuple
    metadata: object
    execute: object
    sizes: tuple = ()
    output: object = None
    recipe: object = None


class Entry:
    handle = None
    closed = False

    def __init__(self, plan, diagnostics):
        self.metadata = plan.metadata
        self.execute = plan.execute
        self.diagnostics = diagnostics

    def close(self):
        self.closed = True


@torch.library.custom_op("reloc_torch::region", mutates_args=(),
                         schema="(Tensor[] inputs, SymInt[] sizes, str handle) -> Tensor")
def region(inputs, sizes, handle):
    entry = lookup_handle(handle)
    result, implementation, transferred = entry.execute(*inputs, *sizes)
    if transferred is None:
        entry.diagnostics.record_fallback(implementation)
    else:
        entry.diagnostics.record_region(implementation, transferred)
    return result


@region.register_fake
def fake(inputs, sizes, handle):
    return lookup_handle(handle).metadata(*inputs, *sizes)


def value(node):
    return compat.graph_value(node) if isinstance(node, torch.fx.Node) else None


def transfer(node, *, nonblocking=False, direction=("cpu", "cuda")):
    if not isinstance(node, torch.fx.Node) or compat.fx_kind(node) != "transfer" or not node.args:
        return None
    src = node.args[0]
    before, after = value(src), value(node)
    if not (isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor)
            and before.layout == after.layout == torch.strided
            and (before.device.type, after.device.type) == direction
            and before.dtype == after.dtype and not before.is_quantized):
        return None
    try:
        target, args, kwargs = compat.fx_canonical_call(node, before)
        opts = {k: v for k, v, _ in compat.bound_schema_arguments(target, args, kwargs)}
    except (ValueError, TypeError, RuntimeError):
        return None
    if (opts.get("non_blocking", False) is nonblocking
            and opts.get("memory_format") in (None, torch.preserve_format)
            and opts.get("pin_memory") in (False, None) and "other" not in opts):
        return src
    return None


def upload(node):
    src = transfer(node, nonblocking=True)
    if src is None or src.op != "placeholder" or not value(src).is_contiguous():
        return None
    device = value(node).device

    def meta(x):
        return torch.empty_like(x, device=device)

    def execute(x):
        if not x.is_pinned() or not x.is_contiguous():
            return x.to(device, non_blocking=True), "requires_pinned_contiguous", None
        # The current stream orders the copy before its consumers. Torch's
        # pinned allocator records the DMA event before the last ref can drop.
        result = meta(x).copy_(x, non_blocking=True)
        return result, "pinned_copy_async", x.nbytes

    return Plan("pinned_h2d", (node,), (src,), meta, execute)


RULES = (upload,)


def lower(gm, backend):
    graph = copy.deepcopy(gm.graph)
    registrations = []
    removed = set()
    from .byte_placement import byte_rule
    from .batch_stack import stack
    from .batch_cat import concatenate
    from .fresh_copy import write_slice
    from .dynamic_pad import pad
    from .slice_window import slice_read
    from .narrow_window import narrow_window_read
    from .select_plane import select_plane_read
    from .broadcast_read import broadcast
    from .split_views import split_views_read
    from .chunk_views import chunk_views_read
    from .unbind_views import unbind_views_read
    from .tile_repeat import tile
    from .interleave import interleave
    from .gather_rows import gather
    from .take_along import take_along
    from .embedding_rows import embedding
    from .mask_upload import mask
    from .exact_payload import payload
    rules = (
        byte_rule(backend.download_policy),
        payload,
        mask,
        embedding,
        take_along,
        gather,
        interleave,
        tile,
        unbind_views_read,
        chunk_views_read,
        split_views_read,
        broadcast,
        select_plane_read,
        narrow_window_read,
        slice_read,
        pad,
        write_slice,
        concatenate,
        stack,
        *RULES,
    )
    for tail in reversed(list(graph.nodes)):
        if tail in removed or tail.op not in ("call_method", "call_function"):
            continue
        for match in rules:
            plan = match(tail)
            if plan is None:
                continue
            members = set(plan.members)
            output = tail if plan.output is None else plan.output
            if any(set(n.users) - members for n in members - {output}):
                backend.diagnostics.record_exclusion("escaping_intermediate")
                break
            # Do not move a read across unrelated operations. Even seemingly
            # independent placeholders may alias at execution time.
            ordered = sorted(members)
            cursor = ordered[0]
            while cursor is not tail and cursor in members:
                cursor = cursor.next
            if cursor is not tail:
                backend.diagnostics.record_exclusion("intervening_operation")
                break
            entry = Entry(plan, backend.diagnostics)
            if plan.recipe is not None:
                from functools import partial
                from .artifact import UnsupportedRecipe
                try:
                    compiled = backend.compile_recipe(plan.recipe)
                except UnsupportedRecipe as error:
                    backend.diagnostics.record_exclusion(error.reason)
                    continue
                entry.execute = partial(plan.execute, backend.runtime, compiled, backend.diagnostics)
            with backend._lock:
                backend._require_open()
                registration = backend._registry.register(entry)
                backend._live[registration] = entry
                backend._replaced += 1
                backend._plans.append(plan.name)
            registrations.append(registration)
            with graph.inserting_before(tail):
                result = graph.call_function(torch.ops.reloc_torch.region.default,
                                             (list(plan.inputs), list(plan.sizes), registration.handle))
                result.meta = dict(output.meta)
            output.replace_all_uses_with(result, delete_user_cb=lambda user: user not in members)
            for node in reversed(ordered):
                graph.erase_node(node)
                removed.add(node)
            break
    if not registrations:
        return gm, ()
    graph.lint()
    return torch.fx.GraphModule(gm, graph), tuple(registrations)
