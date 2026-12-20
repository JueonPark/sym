"""Tile in final storage using alternating tile and source dimensions."""
import torch
from .regions import Plan, transfer, value


def tile(node):
    repeat = transfer(node)
    if repeat is None or repeat.target not in ("repeat", torch.ops.aten.repeat.default):
        return None
    src, *factors = repeat.args
    if len(factors) == 1 and isinstance(factors[0], (tuple, list)):
        factors = list(factors[0])
    x = value(src)
    if (not isinstance(x, torch.Tensor) or not factors or len(factors) < x.ndim
            or any(type(f) is not int or f < 0 for f in factors)):
        return None
    device = value(node).device

    def dimensions(t):
        return (1,) * (len(factors) - t.ndim) + tuple(t.shape)

    def meta(t):
        # empty performs checked extent and storage multiplication.
        return torch.empty([n * f for n, f in zip(dimensions(t), factors)],
                           device=device, dtype=t.dtype)

    def execute(t):
        out = meta(t)
        if not out.numel():
            return out, "empty_repeat", 0
        dims = dimensions(t)
        tiled = tuple(v for pair in zip(factors, dims) for v in pair)
        compact = t.to(device)
        out.view(tiled).copy_(compact.reshape(tuple(v for n in dims for v in (1, n))))
        return out, "tile_repeat", t.nbytes

    return Plan("tile_repeat", (repeat, node), (src,), meta, execute)
