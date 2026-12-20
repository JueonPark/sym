"""One extra output dimension realizes floor(i / count) indexing."""
import torch
from .regions import Plan, transfer, value


def interleave(node):
    op = transfer(node)
    if op is None or op.target not in ("repeat_interleave", torch.repeat_interleave,
                                       torch.ops.aten.repeat_interleave.self_int):
        return None
    if not op.args or op.kwargs.keys() - {"dim", "repeats", "output_size"}:
        return None
    src = op.args[0]
    count = op.args[1] if len(op.args) > 1 else op.kwargs.get("repeats")
    axis = op.args[2] if len(op.args) > 2 else op.kwargs.get("dim")
    size = op.kwargs.get("output_size")
    x = value(src)
    if (not isinstance(x, torch.Tensor) or type(count) is not int or count <= 0
            or axis is not None and (type(axis) is not int or not -x.ndim <= axis < x.ndim)):
        return None
    dim = 0 if axis is None else axis % x.ndim
    if size is not None:
        extent = x.numel() if axis is None else x.size(dim)
        if type(size) is not int or type(extent) is not int or extent * count != size:
            return None
    device = value(node).device

    def meta(t):
        shape = [t.numel()] if axis is None else list(t.shape)
        shape[dim] *= count
        return torch.empty(shape, device=device, dtype=t.dtype)

    def execute(t):
        out = meta(t)
        compact = t.to(device)
        if axis is None:
            compact = compact.flatten()
        out.unflatten(dim, (compact.size(dim), count)).copy_(compact.unsqueeze(dim + 1))
        return out, "interleave", t.nbytes

    return Plan("interleave", (op, node), (src,), meta, execute)
