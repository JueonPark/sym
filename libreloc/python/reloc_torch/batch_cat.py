"""Concatenation into prefix intervals along one static axis."""
import torch
from .batch_stack import sequence
from .regions import Plan, transfer, value


def concatenate(node):
    spec = sequence(node, (torch.cat, torch.concat, torch.concatenate, torch.ops.aten.cat.default))
    if not spec:
        return None
    parts, axis, shape, device, dtype = spec
    inputs = tuple(transfer(p) for p in parts)
    if any(x is None or value(x).dtype != dtype or value(x).ndim != len(shape)
           or value(p).device != device for p, x in zip(parts, inputs)):
        return None

    def meta(*xs):
        return torch.empty(shape, device=device, dtype=dtype)

    def execute(*xs):
        out = meta(*xs)
        start = 0
        for x in xs:
            length = x.shape[axis]
            out.narrow(axis, start, length).copy_(x)
            start += length
        return out, "batch_cat", sum(x.nbytes for x in xs)

    return Plan("batch_cat", (*parts, node), inputs, meta, execute)
