"""Functionalize a single unobserved write to a fresh dense CUDA allocation."""
import operator
import torch
from .regions import Plan, value


def write_slice(node):
    if node.target != "copy_" or len(node.args) != 2 or node.kwargs or node.users:
        return None
    view, src = node.args
    if (not isinstance(view, torch.fx.Node) or view.target != operator.getitem
            or not isinstance(value(src), torch.Tensor) or src.op != "placeholder"
            or value(src).device.type != "cpu"):
        return None
    base, key = view.args
    dst = value(base)
    if (not isinstance(dst, torch.Tensor) or not dst.is_cuda or not dst.is_contiguous()
            or base.target not in (torch.zeros, torch.ones, torch.full)
            or any(type(d) is not int for d in dst.shape)
            or any(user is not view and user < node for user in base.users)
            or value(src).dtype != dst.dtype or len(view.users) != 1):
        return None
    keys = key if isinstance(key, tuple) else (key,)
    for k in keys:
        if type(k) is int:
            continue
        if not (isinstance(k, slice) and k.step in (None, 1)
                and all(v is None or type(v) is int for v in (k.start, k.stop))):
            return None
    fill = 0 if base.target == torch.zeros else 1
    if base.target == torch.full:
        fill = base.args[1] if len(base.args) == 2 else base.kwargs.get("fill_value")
    if type(fill) not in (float, int):
        return None
    shape, device, dtype = tuple(dst.shape), dst.device, dst.dtype

    def meta(x):
        return torch.empty(shape, dtype=dtype, device=device)

    def execute(x):
        out = meta(x).fill_(fill)
        out[key].copy_(x)
        return out, "fresh_copy", out[key].nbytes

    return Plan("fresh_copy", (base, view, node), (src,), meta, execute, output=base)
