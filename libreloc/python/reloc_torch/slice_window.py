"""Consume live view descriptors, including offsets, without redoing indexing.

Keep the metadata operation in FX so Dynamo/ATen own symbolic clipping,
bounds errors and other consumers' view identity. Move only logical values.
"""
import operator
import torch
from .regions import Plan, transfer, value


def view_plan(node, view, name):
    x = value(view)
    if x.ndim == 0 or x.layout != torch.strided or x.is_conj() or x.is_neg():
        return None
    device = value(node).device

    def meta(t):
        return torch.empty_like(t, device=device)

    def execute(t):
        out = meta(t)
        # A gapped leading stride still admits direct contiguous slab copies.
        # Avoid a full-sized CPU pack for that common case.
        if t.ndim > 1 and t.size(0) and not t.is_contiguous() and t[0].is_contiguous():
            for i in range(t.size(0)):
                out[i].copy_(t[i])
        else:
            out.copy_(t)
        return out, name, t.nbytes

    return Plan(name, (node,), (view,), meta, execute)


def slice_read(node):
    view = transfer(node)
    if view is None:
        return None
    if view.target == operator.getitem:
        key = view.args[1]
        keys = key if isinstance(key, tuple) else (key,)
        if not all(isinstance(k, slice) and (k.step is None or type(k.step) is int and k.step > 0)
                   for k in keys):
            return None
    elif view.target != torch.ops.aten.slice.Tensor:
        return None
    return view_plan(node, view, "slice_window")
