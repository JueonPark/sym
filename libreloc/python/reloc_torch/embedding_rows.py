"""Read-only embedding lookup using a flattened ID vector and whole rows."""
import torch

from .indexed_lookup import indexed, lookup


def embedding(node):
    op, tail = lookup(node)
    if op is None or op.target != torch.nn.functional.embedding or len(op.args) < 2:
        return None
    ids, table = op.args[:2]
    names = ("padding_idx", "max_norm", "norm_type", "scale_grad_by_freq", "sparse")
    options = dict(zip(names, op.args[2:]))
    options.update(op.kwargs)
    if (options.keys() - set(names) or options.get("max_norm") is not None
            or options.get("scale_grad_by_freq", False) is not False
            or options.get("sparse", False) is not False):
        return None
    padding = options.get("padding_idx")
    if padding is not None and type(padding) is not int:
        return None

    def coordinates(weight, index, shape):
        if padding is not None and not -weight.size(0) <= padding < weight.size(0):
            return None
        return index.reshape(-1)

    def original(weight, index):
        return torch.nn.functional.embedding(index, weight, padding_idx=padding)

    return indexed("embedding_rows", op, tail, table, ids, coordinates, original, rows=True)
