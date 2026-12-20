"""Explicit-axis take_along_dim with singleton broadcasting."""
import torch

from .indexed_lookup import indexed, linear, lookup


def take_along(node):
    op, tail = lookup(node)
    if (op is None or op.target not in ("take_along_dim", torch.take_along_dim,
                                        torch.ops.aten.take_along_dim.default)
            or len(op.args) < 2 or op.kwargs.keys() - {"dim"}):
        return None
    src, idx = op.args[:2]
    dim = op.args[2] if len(op.args) > 2 else op.kwargs.get("dim")
    if type(dim) is not int or not -2 <= dim < 2:
        return None
    from .fx_transfer import value
    if not isinstance(value(idx), torch.Tensor) or value(idx).ndim != 2:
        return None
    # The fake result has already validated and broadcast non-index axes.
    # Broadcast the offsets, never the data table.
    return indexed("take_along", op, tail, src, idx, linear(dim % 2, broadcast=True),
                   lambda x, i: torch.take_along_dim(x, i, dim))
