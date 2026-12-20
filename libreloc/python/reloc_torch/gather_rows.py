"""Gather along either axis with bounded 2D coordinates."""
import torch

from .fx_transfer import value
from .indexed_lookup import indexed, linear, lookup


def gather(node):
    op, tail = lookup(node)
    if (op is None or op.target not in (torch.gather, "gather", torch.ops.aten.gather.default)
            or len(op.args) != 3 or op.kwargs.keys() - {"sparse_grad"}
            or op.kwargs.get("sparse_grad", False) is not False):
        return None
    src, dim, idx = op.args
    if type(dim) is not int or not -2 <= dim < 2 or not isinstance(value(idx), torch.Tensor) or value(idx).ndim != 2:
        return None
    return indexed("gather_rows", op, tail, src, idx, linear(dim % 2),
                   lambda x, i: torch.gather(x, dim, i))
