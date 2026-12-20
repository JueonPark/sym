"""Bind scalar FX width expressions at the transfer boundary."""
import torch
from .regions import Plan, transfer, value


def pad(node):
    if node.target not in (torch.nn.functional.pad, torch._C._nn.pad) or not node.args:
        return None
    move = node.args[0]
    src = transfer(move)
    if src is None or not value(src).is_contiguous():
        return None
    args = node.args
    widths = args[1] if len(args) > 1 else node.kwargs.get("pad")
    mode = args[2] if len(args) > 2 else node.kwargs.get("mode", "constant")
    fill = args[3] if len(args) > 3 else node.kwargs.get("value")
    fill = 0 if fill is None else fill
    if (mode != "constant" or type(fill) not in (int, float)
            or not isinstance(widths, (tuple, list)) or len(widths) % 2
            or len(widths) > 2 * value(src).ndim
            or not any(isinstance(w, torch.fx.Node) for w in widths)
            or any(type(w) is not int and not isinstance(value(w), torch.SymInt) for w in widths)):
        return None
    device = value(move).device

    def meta(x, *pad):
        return torch.nn.functional.pad(torch.empty_like(x, device=device), pad, value=fill)

    def execute(x, *pad):
        if min(pad) < 0:
            return torch.nn.functional.pad(x.to(device), pad, value=fill), "negative_pad", None
        shape = list(x.shape)
        for i, (lo, hi) in enumerate(zip(pad[::2], pad[1::2])):
            shape[-1-i] += lo + hi
        # torch.full checks size and storage overflow before the first write.
        out = torch.full(shape, fill, dtype=x.dtype, device=device)
        window = out
        for i, lo in enumerate(pad[::2]):
            window = window.narrow(-1-i, lo, x.size(-1-i))
        window.copy_(x)
        return out, "dynamic_pad", x.nbytes

    return Plan("dynamic_pad", (move, node), (src,), meta, execute, tuple(widths))
